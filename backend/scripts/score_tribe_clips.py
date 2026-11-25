"""Score corresponding TRIBE clip segments and export a simulation readout cache."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.emotion_readout import HEMISPHERE_ORDER, N_VERTICES, score_response
from app.prescience.multimodal import CACHE_FILE, VARIANTS
from app.prescience.state_engine import EMOTIONS
from scripts.run_tribe_clips import load_manifest, sha256_file, timeline_name, write_json


def _timed_predictions(sample: dict, variant: str, source_id: str, timelines, predictions) -> dict:
    item = sample["variants"][variant]
    name = timeline_name(variant, source_id)
    data = predictions[timelines == name]
    times = [tuple(segment) for segment in item["segments"]]
    if (
        item["timeline"] != name or not times or len(data) != len(times)
        or any(len(time) != 2 or not np.isfinite(time).all() or time[1] <= 0 for time in times)
        or len({time[0] for time in times}) != len(times)
    ):
        raise ValueError(f"Invalid timestamps for {name}")
    return dict(zip(times, data, strict=True))


def load_emotion_maps(maps_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(maps_path, allow_pickle=False) as bundle:
        if (
            bundle["space"].item() != "fsaverage5" or tuple(bundle["emotions"]) != EMOTIONS
            or tuple(bundle["hemispheres"]) != HEMISPHERE_ORDER
        ):
            raise ValueError("Expected fsaverage5 maps in state-engine emotion and hemisphere order")
        return bundle["maps"], bundle["cortex_mask"]


def load_clip_responses(run_dir: Path, *, leading_seconds: int | None = None) -> tuple[list[dict], dict, dict, dict]:
    """Average full and ablated predictions over the same validated segments."""
    if leading_seconds is not None and leading_seconds <= 0:
        raise ValueError("The aligned opening window must include at least one second")
    window = None if leading_seconds is None else [(float(second), 1.0) for second in range(leading_seconds)]
    raw = (run_dir / "input-manifest.json").read_bytes()
    clips = load_manifest(raw)
    inference = json.loads((run_dir / "inference.json").read_text(encoding="utf-8"))
    predictions_path = run_dir / "predictions.npz"
    if (
        hashlib.sha256(raw).hexdigest() != inference["manifest_sha256"]
        or sha256_file(predictions_path) != inference["predictions_sha256"]
    ):
        raise ValueError("Clip manifest or predictions disagree with the inference record")

    with np.load(predictions_path, allow_pickle=False) as bundle:
        timelines, predictions = bundle["timelines"], bundle["predictions"]
    expected = {timeline_name(variant, clip["source_id"]) for variant in VARIANTS for clip in clips}
    if (
        timelines.ndim != 1 or set(timelines) != expected
        or predictions.shape != (len(timelines), N_VERTICES) or not np.isfinite(predictions).all()
    ):
        raise ValueError("Unexpected clip prediction timelines or cortical response shape")
    if set(inference["samples"]) != {clip["source_id"] for clip in clips}:
        raise ValueError("Inference record differs from the frozen clips")

    responses = {}
    alignment = {}
    for clip in clips:
        source_id = clip["source_id"]
        sample = inference["samples"][source_id]
        if sample["video_sha256"] != clip["sha256"]:
            raise ValueError(f"Inference used a different video for {source_id}")
        series = {
            variant: _timed_predictions(sample, variant, source_id, timelines, predictions)
            for variant in VARIANTS
        }
        common = sorted(series["full"].keys() & series["audio_language"].keys())
        if window is not None:
            if common[:len(window)] != window:
                raise ValueError(f"{source_id} lacks the requested aligned opening window")
            common = window
        if not common:
            raise ValueError(f"No corresponding full and audio/language segments for {source_id}")
        alignment[source_id] = {
            "scored_segments": len(common),
            "excluded_segments": {variant: len(series[variant]) - len(common) for variant in VARIANTS},
        }
        responses[source_id] = {
            variant: np.mean([series[variant][segment] for segment in common], axis=0, dtype=np.float64)
            for variant in VARIANTS
        }
    return clips, responses, alignment, inference


def score_clips(run_dir: Path, maps_path: Path) -> dict:
    clips, responses, alignment, inference = load_clip_responses(run_dir)
    maps, mask = load_emotion_maps(maps_path)
    sources = {}
    neutral = {}
    variants = {variant: {"source_readouts": {}, "correlations": {}} for variant in VARIANTS}
    estimates = {variant: [] for variant in VARIANTS}
    for clip in clips:
        source_id = clip["source_id"]
        if clip["role"] == "source":
            sources[source_id] = {"content": clip["content"], "video_sha256": clip["sha256"]}
        else:
            neutral[source_id] = clip["sha256"]
        for variant in VARIANTS:
            result = score_response(responses[source_id][variant], maps, mask)
            variants[variant]["correlations"][source_id] = result.correlations
            if clip["role"] == "source":
                variants[variant]["source_readouts"][source_id] = result.scores
            elif clip["role"] == "neutral_baseline":
                estimates[variant].append(result.scores)
    for variant in VARIANTS:
        if estimates[variant]:
            variants[variant]["baseline"] = np.mean(estimates[variant], axis=0).tolist()
    return {
        "schema_version": 1, "emotion_order": EMOTIONS,
        "sources": sources, "neutral_clips": neutral,
        "provenance": {
            "input_manifest_sha256": inference["manifest_sha256"],
            "inference_sha256": sha256_file(run_dir / "inference.json"),
            "predictions_sha256": inference["predictions_sha256"],
            "maps_sha256": sha256_file(maps_path),
            "alignment": alignment,
        },
        "variants": variants,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    args = parser.parse_args()
    report = score_clips(args.run_dir, args.maps)
    if not all("baseline" in data for data in report["variants"].values()):
        parser.error("A simulation cache requires neutral_baseline clips. Use the paired evaluator for held-out comparisons.")
    write_json(args.run_dir / CACHE_FILE, report)
    print(args.run_dir / CACHE_FILE)
