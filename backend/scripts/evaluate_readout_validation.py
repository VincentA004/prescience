"""Evaluate a frozen text split against the proposal's directional checks."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.emotion_readout import HEMISPHERE_ORDER, N_VERTICES, score_response
from app.prescience.state_engine import EMOTIONS

TARGETS = tuple(emotion for emotion in EMOTIONS if emotion != "neutral")


def load_pairs(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if Counter(row["emotion"] for row in rows) != dict.fromkeys(TARGETS, 3):
        raise ValueError("Each split needs three pairs for each of the six target emotions")
    if len({row["id"] for row in rows}) != 18:
        raise ValueError("Pair IDs must be unique")
    return rows


def word_count(text: str) -> int:
    return len(re.findall(r"\w+(?:['-]\w+)*", text))


def evaluate(pairs, responses, samples, maps, mask, split):
    expected = {f"{pair['id']}-{kind}" for pair in pairs for kind in ("target", "neutral")}
    if set(responses) != expected or set(samples) != expected:
        raise ValueError("Inference must contain every stimulus in this split exactly once")
    readouts = {key: score_response(response, maps, mask) for key, response in responses.items()}
    neutral_index = EMOTIONS.index("neutral")
    comparisons = []
    for pair in pairs:
        pair_id, emotion = pair["id"], pair["emotion"]
        index = EMOTIONS.index(emotion)
        target_key, neutral_key = f"{pair_id}-target", f"{pair_id}-neutral"
        target, neutral = readouts[target_key], readouts[neutral_key]
        target_delta = target.correlations[index] - neutral.correlations[index]
        neutral_delta = neutral.correlations[neutral_index] - target.correlations[neutral_index]
        comparisons.append({
            "id": pair_id, "emotion": emotion,
            "target_words": word_count(pair["target"]), "neutral_words": word_count(pair["neutral"]),
            "target_audio_seconds": samples[target_key]["audio_seconds"],
            "neutral_audio_seconds": samples[neutral_key]["audio_seconds"],
            "target_map_delta_r": target_delta, "neutral_map_delta_r": neutral_delta,
            "target_expected_sign": target_delta > 0, "neutral_expected_sign": neutral_delta > 0,
            "target_r": dict(zip(EMOTIONS, target.correlations, strict=True)),
            "neutral_r": dict(zip(EMOTIONS, neutral.correlations, strict=True)),
            "target_scores": dict(zip(EMOTIONS, target.scores, strict=True)),
            "neutral_scores": dict(zip(EMOTIONS, neutral.scores, strict=True)),
        })

    target_count = sum(row["target_expected_sign"] for row in comparisons)
    neutral_count = sum(row["neutral_expected_sign"] for row in comparisons)
    means = {
        emotion: float(np.mean([row["target_map_delta_r"] for row in comparisons if row["emotion"] == emotion]))
        for emotion in TARGETS
    }
    report = {
        "split": split, "pairs": len(comparisons), "emotion_order": EMOTIONS,
        "target_expected_sign_count": target_count, "neutral_expected_sign_count": neutral_count,
        "both_expected_sign_count": sum(row["target_expected_sign"] and row["neutral_expected_sign"]
                                        for row in comparisons),
        "mean_target_delta_r_by_emotion": means, "pair_results": comparisons,
    }
    if split == "development":
        report["baseline"] = np.mean([readouts[f"{pair['id']}-neutral"].scores for pair in pairs], axis=0).tolist()
    elif split == "held-out":
        report["passes_proposal_criterion"] = target_count >= 12 and neutral_count >= 12 and min(means.values()) > 0
    else:
        raise ValueError(f"Unknown validation split: {split}")
    return report


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "held-out"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    metadata = json.loads((args.run_dir / "inference.json").read_text(encoding="utf-8"))
    if manifest_hash != metadata["manifest_sha256"] or manifest_hash != lock["manifests"][args.split]:
        raise ValueError("Inference was not generated from the frozen manifest for this split")
    if metadata["source_commit"] != lock["tribe_source_commit"]:
        raise ValueError("Inference uses a different TRIBE source revision")
    if hashlib.sha256(args.maps.read_bytes()).hexdigest() != lock["map_bundle_sha256"]:
        raise ValueError("Aligned maps differ from the frozen reference bundle")
    for source, expected in lock["scoring_sha256"].items():
        path = Path(__file__).resolve().parents[2] / source
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Scoring code differs from the frozen copy of {source}")

    pairs = load_pairs(args.manifest)
    with np.load(args.maps, allow_pickle=False) as bundle:
        if (bundle["space"].item() != "fsaverage5" or tuple(bundle["emotions"]) != EMOTIONS
                or tuple(bundle["hemispheres"]) != HEMISPHERE_ORDER):
            raise ValueError("Aligned map metadata must match the TRIBE cortex and state engine")
        maps, mask = bundle["maps"], bundle["cortex_mask"]
    with np.load(args.run_dir / "predictions.npz", allow_pickle=False) as bundle:
        ids, means = bundle["source_ids"], bundle["means"]
        timelines, predictions = bundle["timelines"], bundle["predictions"]
        if (len(set(ids)) != len(ids) or means.shape != (len(ids), N_VERTICES)
                or predictions.shape != (len(timelines), N_VERTICES) or set(timelines) != set(ids)):
            raise ValueError("Missing or duplicate inference output")
        for key, mean in zip(ids, means, strict=True):
            values = predictions[timelines == key]
            if len(values) != len(metadata["samples"][key]["segments"]):
                raise ValueError(f"Missing aligned timestamps for {key}")
            np.testing.assert_allclose(mean, values.mean(axis=0, dtype=np.float64), rtol=0, atol=1e-12)
        responses = dict(zip(ids, means, strict=True))

    report = evaluate(pairs, responses, metadata["samples"], maps, mask, args.split)
    report["manifest_sha256"] = manifest_hash
    _write_json(args.run_dir / "evaluation.json", report)
    if args.split == "development":
        _write_json(args.run_dir / "neutral-baseline.json", {
            "emotion_order": EMOTIONS, "baseline": report["baseline"], "neutral_texts": len(pairs),
            "development_manifest_sha256": manifest_hash,
        })
    print(json.dumps({key: value for key, value in report.items() if key != "pair_results"}, indent=2))
