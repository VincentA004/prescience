"""Evaluate target and neutral directions on frozen clip pairs with and without vision."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.multimodal import VARIANTS
from app.prescience.state_engine import EMOTIONS
from scripts.run_tribe_clips import load_manifest, write_json
from scripts.score_tribe_clips import score_clips

TARGETS = tuple(emotion for emotion in EMOTIONS if emotion != "neutral")
NEUTRAL_ROLES = {"development": "neutral_baseline", "held-out": "neutral_reference"}


def load_validation_pairs(raw: bytes) -> tuple[str, list[dict]]:
    clips = {clip["source_id"]: clip["role"] for clip in load_manifest(raw)}
    manifest = json.loads(raw)
    split, pairs = manifest.get("split"), manifest.get("pairs")
    if split not in ("development", "held-out") or not isinstance(pairs, list):
        raise ValueError("A clip validation manifest needs a development or held-out split and a pairs array")

    used_ids = set()
    used_clips = set()
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("Each pair must be an object")
        pair_id, emotion = pair.get("id"), pair.get("emotion")
        if not isinstance(pair_id, str) or not pair_id.strip() or pair_id in used_ids or emotion not in TARGETS:
            raise ValueError("Each pair needs a unique ID and a nonneutral target emotion")
        for kind, role in (("target", "source"), ("neutral", NEUTRAL_ROLES[split])):
            source_id = pair.get(f"{kind}_source_id")
            if not isinstance(source_id, str) or source_id in used_clips or clips.get(source_id) != role:
                raise ValueError(f"Pair {pair_id} needs a distinct {kind} clip with role {role}")
            used_clips.add(source_id)
        used_ids.add(pair_id)

    counts = Counter(pair["emotion"] for pair in pairs)
    per_emotion = counts[TARGETS[0]]
    if not 1 <= per_emotion <= 3 or counts != dict.fromkeys(TARGETS, per_emotion):
        raise ValueError("Use the same number of pairs for each of the six target emotions (one to three)")
    if split == "held-out" and per_emotion != 3:
        raise ValueError("The held-out gate requires three pairs for each of the six target emotions")
    if used_clips != clips.keys():
        raise ValueError("Every frozen clip must be used once in a validation pair")
    return split, pairs


def evaluate_pairs(split: str, pairs: list[dict], readouts: dict) -> dict:
    rows = []
    neutral_index = EMOTIONS.index("neutral")
    for pair in pairs:
        emotion_index = EMOTIONS.index(pair["emotion"])
        target = pair["target_source_id"]
        neutral = pair["neutral_source_id"]
        comparisons = {}
        for variant in VARIANTS:
            correlations = readouts["variants"][variant]["correlations"]
            target_r, neutral_r = correlations[target], correlations[neutral]
            target_delta = target_r[emotion_index] - neutral_r[emotion_index]
            neutral_delta = neutral_r[neutral_index] - target_r[neutral_index]
            comparisons[variant] = {
                "target_r": dict(zip(EMOTIONS, target_r, strict=True)),
                "neutral_r": dict(zip(EMOTIONS, neutral_r, strict=True)),
                "target_map_delta_r": target_delta,
                "neutral_map_delta_r": neutral_delta,
                "target_expected_sign": target_delta > 0,
                "neutral_expected_sign": neutral_delta > 0,
            }
        rows.append({
            **pair, "variants": comparisons,
            "full_minus_audio_language": {
                metric: comparisons["full"][metric] - comparisons["audio_language"][metric]
                for metric in ("target_map_delta_r", "neutral_map_delta_r")
            },
        })

    summaries = {}
    for variant in VARIANTS:
        values = [row["variants"][variant] for row in rows]
        means = {
            emotion: mean(row["variants"][variant]["target_map_delta_r"] for row in rows if row["emotion"] == emotion)
            for emotion in TARGETS
        }
        target_count = sum(row["target_expected_sign"] for row in values)
        neutral_count = sum(row["neutral_expected_sign"] for row in values)
        summary = {
            "target_expected_sign_count": target_count,
            "neutral_expected_sign_count": neutral_count,
            "both_expected_sign_count": sum(row["target_expected_sign"] and row["neutral_expected_sign"] for row in values),
            "mean_target_delta_r_by_emotion": means,
        }
        if split == "development":
            summary["baseline"] = readouts["variants"][variant]["baseline"]
        else:
            summary["passes_proposal_criterion"] = target_count >= 12 and neutral_count >= 12 and min(means.values()) > 0
        summaries[variant] = summary

    return {
        "split": split, "pairs": len(rows), "emotion_order": EMOTIONS,
        "provenance": readouts["provenance"],
        "variants": summaries, "pair_results": rows,
    }


def evaluate_run(run_dir: Path, maps_path: Path) -> dict:
    raw = (run_dir / "input-manifest.json").read_bytes()
    split, pairs = load_validation_pairs(raw)
    readouts = score_clips(run_dir, maps_path)
    if hashlib.sha256(raw).hexdigest() != readouts["provenance"]["input_manifest_sha256"]:
        raise ValueError("Validation pairs and scored clips came from different manifests")
    return evaluate_pairs(split, pairs, readouts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate_run(args.run_dir, args.maps)
    output = args.output or args.run_dir / "paired-evaluation.json"
    write_json(output, report)
    for variant, summary in report["variants"].items():
        print(f"{variant}: {summary['target_expected_sign_count']}/{report['pairs']} target, "
              f"{summary['neutral_expected_sign_count']}/{report['pairs']} neutral expected signs")
    print(output)
