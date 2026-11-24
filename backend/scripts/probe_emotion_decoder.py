"""Compare fixed emotion maps and learned probes on archived TRIBE responses."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.emotion_decoder import EmotionDecoder
from app.prescience.emotion_readout import N_VERTICES, score_response
from app.prescience.state_engine import EMOTIONS
from scripts.evaluate_clip_readout_validation import load_validation_pairs
from scripts.evaluate_neural_memory import _ordinary_av, _text_features
from scripts.evaluate_readout_validation import load_pairs, word_count
from scripts.prepare_kalshi_exploratory import MODEL_FIELDS
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.score_tribe_clips import load_clip_responses, load_emotion_maps


@dataclass(frozen=True)
class Stimuli:
    pairs: list[tuple[str, str, str, str]]
    text: dict[str, str]
    duration: dict[str, np.ndarray]
    responses: dict[str, dict[str, np.ndarray]]
    media: dict[str, Path]
    receipt: dict

    def labels(self) -> tuple[list[str], list[str]]:
        ids, labels = [], []
        for _, emotion, target, neutral in self.pairs:
            ids.extend((target, neutral))
            labels.extend((emotion, "neutral"))
        return ids, labels


def _text_stimuli(directory: Path, split: str, manifest: Path) -> Stimuli:
    raw = json.loads((directory / "inference.json").read_bytes())
    if raw["manifest_sha256"] != sha256_file(manifest):
        raise ValueError("Narrated-text manifests differ from the archived inference")
    pairs, text, duration = [], {}, {}
    for row in load_pairs(manifest):
        pair_id = row["id"]
        pairs.append((pair_id, row["emotion"], f"{pair_id}-target", f"{pair_id}-neutral"))
        for role in ("target", "neutral"):
            key = f"{pair_id}-{role}"
            text[key] = row[role]
            duration[key] = np.array([raw["samples"][key]["audio_seconds"], word_count(row[role])])
    predictions = directory / "predictions.npz"
    with np.load(predictions, allow_pickle=False) as bundle:
        ids, means = bundle["source_ids"], bundle["means"]
        timelines, segments = bundle["timelines"], bundle["predictions"]
        if (len(ids) != len(text) or set(ids) != text.keys() or means.shape != (len(ids), N_VERTICES)
                or segments.shape != (len(timelines), N_VERTICES) or set(timelines) != text.keys()
                or not np.isfinite(means).all() or not np.isfinite(segments).all()):
            raise ValueError("Invalid narrated-text response archive")
        for key, mean in zip(ids, means, strict=True):
            trace = segments[timelines == key]
            if (len(trace) != len(raw["samples"][key]["segments"])
                    or not np.allclose(mean, trace.mean(axis=0, dtype=np.float64), rtol=0, atol=1e-12)):
                raise ValueError(f"Archived segment pooling disagrees with the mean for {key}")
    return Stimuli(pairs, text, duration, {"text": dict(zip(ids.tolist(), means, strict=True))}, {},
                   {"split": split, "source_commit": raw["source_commit"], "manifest_sha256": sha256_file(manifest),
                    "predictions_sha256": sha256_file(predictions), "inference_sha256": sha256_file(directory / "inference.json")})


def _clip_stimuli(directory: Path, split: str) -> Stimuli:
    output = directory / "output"
    manifest = output / "input-manifest.json"
    actual, pairs = load_validation_pairs(manifest.read_bytes())
    if (actual != split or sha256_file(manifest) != (directory / "FROZEN-SHA256.txt").read_text().strip()):
        raise ValueError("Multimodal validation manifest differs from the frozen split")
    clips, responses, _, inference = load_clip_responses(output)
    text, duration, media = {}, {}, {}
    for clip in clips:
        key = clip["source_id"]
        video = directory / "input" / clip["video"]
        if sha256_file(video) != clip["sha256"]:
            raise ValueError(f"Clip hash differs for {key}")
        media[key] = video
        transcript, sep, _ = clip["content"].partition(" Visuals:")
        if not sep or not transcript.startswith("Transcript:"):
            raise ValueError(f"Missing separate narration and visual descriptions for {key}")
        text[key] = transcript.removeprefix("Transcript:").strip()
        words = inference["samples"][key]["timed_words"]
        duration[key] = np.array([max(row["start"] + row["duration"] for row in words)
                                  - min(row["start"] for row in words), word_count(text[key])])
    return Stimuli([(row["id"], row["emotion"], row["target_source_id"], row["neutral_source_id"]) for row in pairs],
                   text, duration, {name: {key: row[name] for key, row in responses.items()} for name in ("full", "audio_language")},
                   media, {"split": actual, **{key: inference[key] for key in MODEL_FIELDS},
                           "manifest_sha256": sha256_file(manifest), "predictions_sha256": inference["predictions_sha256"],
                           "inference_sha256": sha256_file(output / "inference.json")})


def _check_split(development: Stimuli, test: Stimuli) -> None:
    if (development.text.keys() & test.text.keys()
            or {row[0] for row in development.pairs} & {row[0] for row in test.pairs}
            or {" ".join(text.lower().split()) for text in development.text.values()}
            & {" ".join(text.lower().split()) for text in test.text.values()}):
        raise ValueError("Development and evaluation clip or text identities overlap")


def _features(stimuli: Stimuli, variant: str, maps: np.ndarray, mask: np.ndarray, text_vectors: dict,
              av: dict | None = None) -> dict:
    ids, _ = stimuli.labels()
    raw = np.stack([stimuli.responses[variant][key][mask] for key in ids]).astype(np.float64)
    raw -= raw.mean(axis=1, keepdims=True)
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    result = {
        "raw": raw,
        "maps": np.array([score_response(stimuli.responses[variant][key], maps, mask).correlations for key in ids]),
        "text": np.stack([text_vectors[key] for key in ids]),
        "duration": np.stack([stimuli.duration[key] for key in ids]),
    }
    if av is not None:
        result["audio"] = np.stack([av[key][0] for key in ids])
        result["video"] = np.stack([av[key][1] for key in ids])
    return result


def metrics(stimuli: Stimuli, scores: np.ndarray) -> dict:
    ids, labels = stimuli.labels()
    index = {key: i for i, key in enumerate(ids)}
    if scores.shape != (len(labels), len(EMOTIONS)):
        raise ValueError("Prediction scores do not cover every stimulus and label")
    row_scores = []
    for pair, emotion, target, neutral in stimuli.pairs:
        a, b = scores[index[target]], scores[index[neutral]]
        x = float(a[EMOTIONS.index(emotion)] - b[EMOTIONS.index(emotion)])
        y = float(b[EMOTIONS.index("neutral")] - a[EMOTIONS.index("neutral")])
        row_scores.append({"pair": pair, "emotion": emotion, "target_margin": x, "neutral_margin": y,
                           "target_correct": x > 0, "neutral_correct": y > 0})
    predicted = [EMOTIONS[i] for i in scores.argmax(axis=1)]
    recall = {label: fmean(guess == truth for guess, truth in zip(predicted, labels, strict=True) if truth == label)
              for label in EMOTIONS}
    means = {emotion: fmean(r["target_margin"] for r in row_scores if r["emotion"] == emotion)
             for emotion in EMOTIONS if emotion != "neutral"}
    target = sum(r["target_correct"] for r in row_scores)
    neutral = sum(r["neutral_correct"] for r in row_scores)
    return {"pairs": len(row_scores), "target_direction_correct": target, "neutral_direction_correct": neutral,
            "both_directions_correct": sum(r["target_correct"] and r["neutral_correct"] for r in row_scores),
            "balanced_accuracy": fmean(recall.values()), "mean_target_margin_by_emotion": means,
            "proposal_gate": target >= 12 and neutral >= 12 and min(means.values()) > 0,
            "per_pair": row_scores, "per_clip_labels": dict(zip(ids, predicted, strict=True))}


def comparison(train: Stimuli, test: Stimuli, train_features: dict, test_features: dict, penalty: float) -> dict:
    _check_split(train, test)
    _, labels = train.labels()
    models = {"ridge-map-scores": ("maps",), "ridge-raw-tribe": ("raw",), "ridge-transcript": ("text",),
              "ridge-duration-and-length": ("duration",), "ridge-transcript-plus-tribe": ("text", "raw")}
    if "audio" in train_features:
        models["ridge-source-audio-visual"] = ("text", "audio", "video")
        models["ridge-source-av-plus-tribe"] = ("text", "audio", "video", "raw")
    result = {"fixed-kragel-maps": metrics(test, test_features["maps"])}
    for name, columns in models.items():
        decoder = EmotionDecoder.fit(tuple(train_features[col] for col in columns), labels, penalty=penalty)
        result[name] = metrics(test, decoder.scores(tuple(test_features[col] for col in columns)))
    return result


def run(uploads: Path, maps_path: Path, protocol: dict) -> dict:
    root = Path(__file__).resolve().parents[1] / "fixtures" / "readout_validation"
    dev, test = [_text_stimuli(uploads / "readout-validation-36" / split, split, root / f"{split}.jsonl")
                 for split in ("development", "held-out")]
    clip_dev = _clip_stimuli(uploads / "clip-validation-dev.PhekY9", "development")
    clip_test = _clip_stimuli(uploads / "clip-validation-held-out", "held-out")
    if (dev.receipt["source_commit"] != test.receipt["source_commit"]
            or any(clip_dev.receipt[key] != clip_test.receipt[key] for key in MODEL_FIELDS)):
        raise ValueError("Incompatible checkpoints or source revisions within a modality")
    maps, mask = load_emotion_maps(maps_path)
    penalty = protocol["penalty"]
    # The encoder is fixed. No centering, scaling, or decoding weights are fitted to test samples.
    transcripts = {}
    for dataset in (dev, test, clip_dev, clip_test):
        for key, text in dataset.text.items():
            if key in transcripts:
                raise ValueError(f"Duplicate archived stimulus ID {key}")
            transcripts[key] = text
    vectors = _text_features(transcripts)
    base_features = _features(dev, "text", maps, mask, vectors)
    primary = comparison(dev, test, base_features, _features(test, "text", maps, mask, vectors), penalty)
    transfer = {variant: comparison(dev, clip_test, base_features, _features(clip_test, variant, maps, mask, vectors), penalty)
                for variant in ("full", "audio_language")}
    av = {key: _ordinary_av(path) for dataset in (clip_dev, clip_test) for key, path in dataset.media.items()}
    exploratory = comparison(clip_dev, clip_test, _features(clip_dev, "full", maps, mask, vectors, av),
                             _features(clip_test, "full", maps, mask, vectors, av), penalty)
    return {"protocol": protocol, "label_scope": "intended stimulus emotion, with generated text and clip labels",
            "maps_sha256": sha256_file(maps_path), "inputs": {name: dataset.receipt for name, dataset in
                (("text_dev", dev), ("text_test", test), ("clip_dev", clip_dev), ("clip_test", clip_test))},
            "primary_narrated_text": primary, "transfer_text_to_clip": transfer, "exploratory_clip_dev_n6": exploratory}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uploads", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {"penalty": 1.0, "primary": "18 development and 18 held-out narrated-text pairs, fixed archived splits",
            "primary_contrast": "held-out target-direction accuracy of raw TRIBE ridge versus seven-map ridge",
            "other_metrics": "neutral direction, balanced seven-class accuracy and original directional gate",
            "transfer": "text-trained probe scored on held-out clips, full and vision-ablated predictions",
            "exploratory": "one development clip pair per emotion, same clip test split, with ordinary audiovisual controls",
            "status": "archived diagnostic; actor deployment requires fresh human-labeled validation"}
    write_json(args.output / "protocol.json", plan)
    write_json(args.output / "report.json", run(args.uploads, args.maps, plan))
    print(args.output / "report.json")
