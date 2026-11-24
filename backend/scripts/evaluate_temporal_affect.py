"""Compare static and time-varying TRIBE readouts on the frozen post pilot."""

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_post_affect import AXES, paired_delta, predict, read_features, read_study
from scripts.run_tribe_clips import N_VERTICES, sha256_file, write_json
from scripts.score_tribe_clips import load_emotion_maps

SOURCE = ("bert", "words", "narration")
DIRECT = (*SOURCE, "speech")
MODELS = {
    "transcript": ("bert", "words"),
    "source": SOURCE,
    "source-plus-pooled-tribe": (*SOURCE, "cortex"),
    "direct": DIRECT,
    "direct-plus-pooled-tribe": (*DIRECT, "cortex"),
    "direct-plus-regional-mean": (*DIRECT, "region"),
    "direct-plus-temporal-tribe": (*DIRECT, "region", "temporal"),
    "direct-plus-shuffled-time": (*DIRECT, "region", "shuffled-time"),
}


def summarize_regions(series: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if series.ndim != 2 or len(series) < 3 or not np.isfinite(series).all():
        raise ValueError("A regional time series needs at least three finite consecutive segments")
    mean = series.mean(axis=0)
    edge_count = len(series) // 3
    change = series[-edge_count:].mean(axis=0) - series[:edge_count].mean(axis=0)
    return mean, series.max(axis=0) - mean, change


def read_regions(atlas_path, maps):
    _, mask = load_emotion_maps(maps)
    with np.load(atlas_path, allow_pickle=False) as atlas:
        if atlas["space"].item() != "fsaverage5":
            raise ValueError("Expected an fsaverage5 cortical parcellation")
        labels = atlas["labels"].tolist()
        left, right = atlas["left"], atlas["right"]
        count = len(labels)
    if (left.shape != (N_VERTICES // 2,) or right.shape != left.shape
            or not all(np.issubdtype(x.dtype, np.integer) and np.all((-1 <= x) & (x < count)) for x in (left, right))):
        raise ValueError("The regional atlas is incompatible with the TRIBE cortical surface")
    valid = [i for i, name in enumerate(labels) if name.casefold() not in ("unknown", "medial_wall")]
    selector = np.concatenate((np.isin(left, valid), np.isin(right, valid))) & mask
    _, regions = np.unique(np.concatenate((left, right + count))[selector], return_inverse=True)
    if not len(regions):
        raise ValueError("Atlas and cortical mask have no overlapping regions")
    return selector, regions, np.bincount(regions)


def temporal_features(ids, inference, atlas, maps):
    selector, regions, sizes = read_regions(atlas, maps)
    receipt = json.loads((inference / "inference.json").read_bytes())
    with np.load(inference / "predictions.npz", allow_pickle=False) as bundle:
        times = bundle["timelines"]
        predictions = bundle["predictions"]
        pooled = dict(zip(bundle["source_ids"].tolist(), bundle["means"], strict=True))
    if (times.ndim != 1 or set(times) != set(ids) or predictions.shape != (len(times), N_VERTICES)
            or not np.isfinite(predictions).all()):
        raise ValueError("The saved timeline array needs one finite cortical response per segment")
    result = {"region": [], "temporal": [], "shuffled-time": []}
    for key in ids:
        raw = predictions[times == key]
        timing = np.array(receipt["samples"][key]["segments"])
        if (timing.shape != (len(raw), 2) or not np.isfinite(timing).all()
                or not np.all(timing[:, 1] > 0) or len(np.unique(timing[:, 0])) != len(raw)
                or not np.allclose(raw.mean(axis=0, dtype=np.float64), pooled[key], rtol=0, atol=1e-12)):
            raise ValueError(f"Segments for {key} disagree with their receipt or pooled response")
        # Use the static readout's spatial convention and one scale per post.
        order = np.argsort(timing[:, 0])
        segments = raw[order].astype(np.float64)[:, selector]
        centered = segments - segments.mean(axis=1, keepdims=True)
        scale = max(float(np.linalg.norm(centered.mean(axis=0))), 1e-12)
        series = np.stack([np.bincount(regions, weights=row) / sizes for row in centered]) / scale
        mean, peak, change = summarize_regions(series)
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], byteorder="big")
        shuffled = np.random.default_rng(seed).permutation(series, axis=0)
        _, _, shuffled_change = summarize_regions(shuffled)
        result["region"].append(mean)
        result["temporal"].append(np.concatenate((peak, change)))
        result["shuffled-time"].append(np.concatenate((peak, shuffled_change)))
    return {key: np.stack(values) for key, values in result.items()}


def feature_set(posts, audio, inference, maps, atlas, speech):
    ids = [post["id"] for post in posts]
    scores = json.loads(speech.read_bytes())
    if (scores["manifest_sha256"] != sha256_file(audio / "manifest.json") or set(ids) != scores["scores"].keys()):
        raise ValueError("The speech control must cover the same frozen waveforms")
    direct_speech = np.array([
        [scores["scores"][key][feature] for feature in ("arousal", "dominance", "valence")] for key in ids
    ])
    if not np.isfinite(direct_speech).all():
        raise ValueError("Speech-control features must be finite")
    blocks = read_features(posts, audio, inference, maps)
    blocks.update(temporal_features(ids, inference, atlas, maps))
    blocks["speech"] = direct_speech
    return blocks


def run(frozen, audio, inference, maps, atlas, speech, protocol, media_bundle=None):
    original, posts, labels = read_study(frozen, audio)
    ids = [post["id"] for post in posts]
    dates = np.array([post["published_on"] for post in posts])
    train = np.array([i for i, key in enumerate(ids) if labels.get(key, {}).get("split") == "development"])
    test = np.array([i for i, key in enumerate(ids) if labels.get(key, {}).get("split") == "held-out"])
    transfer = np.array([i for i, key in enumerate(ids) if key not in labels])
    if not len(train) or not len(test) or not len(transfer):
        raise ValueError("Expected development, held-out and unlabeled market posts")
    targets = np.array([[labels.get(key, {}).get(axis, np.nan) for axis in AXES] for key in ids])
    weeks = np.array([date.fromisoformat(day).strftime("%G-W%V") for day in dates[test]])
    blocks = feature_set(posts, audio, inference, maps, atlas, speech)
    media_posts = []
    media_inputs = {}
    if media_bundle is not None:
        media_path = media_bundle / "posts.json"
        media_audio = media_bundle / "audio"
        manifest = json.loads((media_audio / "manifest.json").read_bytes())
        if manifest["posts_sha256"] != sha256_file(media_path):
            raise ValueError("Media transcripts differ from the frozen audio manifest")
        media_posts = json.loads(media_path.read_bytes())
        media_ids = [post["id"] for post in media_posts]
        if not media_ids or len(set(media_ids)) != len(media_ids) or set(media_ids) & set(ids):
            raise ValueError("Original-media transfers need distinct IDs")
        media_blocks = feature_set(
            media_posts, media_audio, media_bundle / "inference", maps, atlas, media_bundle / "speech-scores.json",
        )
        blocks = {key: np.concatenate((values, media_blocks[key])) for key, values in blocks.items()}
        media_inputs = {
            "media_posts": sha256_file(media_path),
            "media_inference": sha256_file(media_bundle / "inference" / "inference.json"),
            "media_speech": sha256_file(media_bundle / "speech-scores.json"),
        }
    evaluate = np.concatenate((test, transfer, np.arange(len(ids), len(ids) + len(media_posts))))
    estimates, errors, penalties = {}, {}, {}
    for name, features in MODELS.items():
        estimates[name], penalties[name] = predict(
            [blocks[feature] for feature in features], targets, dates, train, evaluate, original["ridge_penalties"],
        )
        errors[name] = np.abs(estimates[name][:len(test)] - targets[test])
    contrasts = [
        ("direct", "source"),
        ("direct-plus-pooled-tribe", "direct"),
        ("direct-plus-temporal-tribe", "direct"),
        ("direct-plus-temporal-tribe", "direct-plus-pooled-tribe"),
        ("direct-plus-temporal-tribe", "direct-plus-regional-mean"),
        ("direct-plus-temporal-tribe", "direct-plus-shuffled-time"),
    ]
    return {
        "protocol": protocol,
        "inputs": {
            "original_protocol": sha256_file(frozen / "protocol.json"),
            "atlas": sha256_file(atlas), "inference": sha256_file(inference / "inference.json"),
            "speech": sha256_file(speech), "maps": sha256_file(maps),
            **media_inputs,
        },
        "development_posts": len(train),
        "held_out_posts": len(test),
        "held_out_weeks": len(set(weeks)),
        "development_arousal_median": float(np.median(targets[train, AXES.index("arousal")])),
        "mae": {name: dict(zip(AXES, values.mean(axis=0).tolist(), strict=True)) for name, values in errors.items()},
        "selected_penalties": penalties,
        "paired_comparisons": {
            f"{name} minus {reference}": paired_delta(errors[name], errors[reference], weeks)
            for name, reference in contrasts
        },
        "unlabeled_kalshi_transfer": {
            ids[i]: {"content_sha256": hashlib.sha256(posts[i]["text"].encode()).hexdigest(),
                     "estimated_arousal": {name: float(values[j, AXES.index("arousal")])
                                           for name, values in estimates.items()}}
            for j, i in enumerate(transfer, start=len(test))
        },
        "unlabeled_media_transfer": {
            post["id"]: {
                "source_url": post["source_url"], "source_span_seconds": post["source_span_seconds"],
                "speech_arousal": float(blocks["speech"][evaluate[j], 0]),
                "estimated_arousal": {name: float(values[j, AXES.index("arousal")])
                                      for name, values in estimates.items()},
            }
            for j, post in enumerate(media_posts, start=len(test) + len(transfer))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "audio", "inference", "maps", "atlas", "speech", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--media-bundle", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    protocol = {
        "status": "Exploratory reuse of the previously evaluated iNews split and fixed-voice renderings.",
        "primary_axis": "arousal",
        "primary_comparison": "direct plus temporal TRIBE vs direct alone; temporal vs regional means tests dynamics",
        "source_features": "OASIS BERT, hashed word features, narration length and spectrum",
        "direct_speech": "audEERING speaker-affect estimates calibrated to viewer ratings by the same ridge model",
        "regional_atlas": "Destrieux fsaverage5",
        "temporal_features": "regional peak minus mean and final-third minus first-third",
        "time_control": "permute each post's segments with a deterministic ID seed, preserving its average and peak",
        "models": MODELS,
        "inference_scope": "Kalshi transfer posts have no viewer ratings.",
        "media_scope": "Optional original-media rows are prediction-only and do not enter model fitting or validation.",
    }
    write_json(args.output / "protocol.json", protocol)
    write_json(args.output / "report.json", run(
        args.frozen, args.audio, args.inference, args.maps, args.atlas, args.speech, protocol, args.media_bundle,
    ))
