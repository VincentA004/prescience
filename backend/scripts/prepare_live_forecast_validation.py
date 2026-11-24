"""Apply a frozen ranker to fresh archived events without loading their outcomes."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ollama import MODEL
from app.prescience.emotion_readout import score_response
from app.prescience.forecast_ranker import ForecastRanker, ResponseProjection
from app.prescience.multimodal import CACHE_FILE, load_clip_readouts
from app.prescience.state_engine import EMOTIONS
from app.prescience.twitter_config import PrescienceTwitterConfig
from scripts.collect_semantic_relevance import read_grades
from scripts.evaluate_source_ranking import read_features
from scripts.prepare_kalshi_exploratory import MODEL_FIELDS
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.score_tribe_clips import load_clip_responses, load_emotion_maps


def ranked_responses(archive: Path, trial: Path, maps: Path, design: dict, posts: dict) -> tuple[dict, dict, dict]:
    archived = {source: post for source, post in posts.items() if source not in design["new_sources"]}
    emotion, responses, provenance = read_features(archive, maps, archived)
    if provenance != design["tribe_provenance"]:
        raise ValueError("The archived TRIBE prediction bundles changed since freezing the ranker")
    fresh = posts.keys() - archived.keys()
    if fresh:
        batch = trial / "new-clips"
        clips, raw_responses, _, inference = load_clip_responses(batch / "output")
        if (provenance["model"] != {key: inference[key] for key in MODEL_FIELDS}
                or inference["manifest_sha256"] != (batch / "FROZEN-SHA256.txt").read_text().strip()):
            raise ValueError("Fresh clips used a different TRIBE checkpoint or manifest")
        aligned_maps, mask = load_emotion_maps(maps)
        for clip in clips:
            key = clip["source_id"]
            if key in fresh and clip["role"] == "source" and clip["content"] == posts[key]:
                raw = raw_responses[key]["full"]
                emotion[key] = np.array(score_response(raw, aligned_maps, mask).scores)
                responses[key] = raw[mask]
        if posts.keys() != responses.keys():
            raise ValueError("Missing validated TRIBE responses for the fresh sources")
        provenance["fresh_predictions_sha256"] = inference["predictions_sha256"]

    return emotion, responses, provenance


def prepare(archive: Path, trial: Path, maps: Path, event_id: str) -> Path:
    design = json.loads((trial / "design.json").read_bytes())
    if (design["frozen_ranker_sha256"] != sha256_file(trial / "frozen-ranker.npz")
            or design["test_manifest_sha256"] != sha256_file(trial / "held-out.json")
            or design["tribe_provenance"]["maps_sha256"] != sha256_file(maps)):
        raise ValueError("The frozen ranker, held-out events, or maps changed")
    if event_id not in design["test_events"]:
        raise ValueError("Choose an event in the frozen live validation design")
    [event] = [event for event in json.loads((trial / "held-out.json").read_bytes())["events"]
               if event["event_id"] == event_id]
    grader = json.loads((trial / "semantic-grades" / "grader.json").read_bytes())
    if (grader["model"] != MODEL or grader["model_digest"] != design["model_digest"]
            or grader["cohorts"]["held-out"] != design["test_manifest_sha256"]):
        raise ValueError("Fresh semantic grades disagree with the frozen model or test events")
    grades = read_grades(trial / "semantic-grades" / f"{event_id}.json", event)
    with np.load(trial / "frozen-ranker.npz", allow_pickle=False) as bundle:
        ranker = ForecastRanker(ResponseProjection(bundle["mean"], bundle["basis"], bundle["variance"].item()),
                                bundle["grade_weight"].item(), bundle["tribe_weights"])
    posts = {source["source_id"]: source["post"] for source in event["sources"]}
    emotion, responses, provenance = ranked_responses(archive, trial, maps, design, posts)
    ranking = ranker.rank({key: grades[key]["relevance"] for key in posts}, responses, use_tribe=True)
    scores = {
        "question": event["question"], "settlement_rule": event["settlement_rule"],
        "source_sha256": {source["source_id"]: source["sha256"] for source in event["sources"]},
        "scores": {row.source_id: {"grade": row.grade, "semantic_score": row.semantic_score,
                                   "tribe_adjustment": row.tribe_adjustment} for row in ranking},
    }
    source_dir = trial / "frozen-inputs" / event_id
    config = json.loads((source_dir / "simulation_config.json").read_bytes())
    config["prescience"] = {"seed": design["seed"], "beta": 0.0, "noise_scale": 0.0, "evidence_ranking": {
        "variant": "tribe", "reposts_per_actor": design["reposts_per_actor"], "forecast_scores": scores,
    }}
    development = json.loads((trial / "development.json").read_bytes())["events"]
    template_cache = archive / "exploratory" / "inputs" / development[0]["event_id"] / CACHE_FILE
    cache = json.loads(template_cache.read_bytes())
    output = trial / "ready" / event_id
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / CACHE_FILE, {"schema_version": 1, "emotion_order": EMOTIONS, "provenance": provenance,
                                   "sources": {key: {"content": content} for key, content in posts.items()},
                                   "variants": {"full": {"baseline": cache["variants"]["full"]["baseline"],
                                                         "source_readouts": {key: vector.tolist() for key, vector in emotion.items()}}}})
    config["multimodal_readouts"] = {"file": CACHE_FILE, "variant": "full", "sha256": sha256_file(output / CACHE_FILE)}
    clip = load_clip_readouts(config, output)
    PrescienceTwitterConfig.from_simulation_config(clip.controller_config(config))
    target = output / "simulation_config.json"
    write_json(target, config)
    shutil.copyfile(source_dir / "twitter_profiles.csv", output / "twitter_profiles.csv")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--event", required=True)
    args = parser.parse_args()
    print(prepare(args.archive, args.trial, args.maps, args.event))
