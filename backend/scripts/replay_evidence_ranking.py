"""Replay candidate rankings on audited feeds and prepare a matched pilot."""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.evidence_ranking import DEFAULT_NEURAL_WEIGHT, RANKING_ARMS, root_mean_square_distance
from app.prescience.multimodal import CACHE_FILE, load_clip_readouts
from app.prescience.state_engine import EMOTIONS, validate_emotion_vector
from app.prescience.twitter_audit import audit_run
from app.prescience.twitter_config import PrescienceTwitterConfig
from scripts.run_matched_twitter import _write_json
from scripts.run_tribe_clips import sha256_file


def neutral_calibration(path: Path, variant: str) -> tuple[tuple[float, ...], float, str]:
    cache = json.loads(path.read_bytes())
    if tuple(cache["emotion_order"]) != EMOTIONS:
        raise ValueError("Calibration does not use the controller's emotion order")
    data = cache["variants"][variant]
    baseline = validate_emotion_vector(data["baseline"], "development neutral baseline")
    controls = [
        validate_emotion_vector(((value + 1) / 2 for value in data["correlations"][source_id]), source_id)
        for source_id in sorted(cache["neutral_clips"])
    ]
    if len(controls) < 2:
        raise ValueError("Calibration needs at least two development neutral clips")
    scale = median(root_mean_square_distance(control, baseline) for control in controls)
    if scale <= 0:
        raise ValueError("Development neutral clips have zero variation")
    return baseline, scale, cache["provenance"]["maps_sha256"]


def _run_inputs(run_dir: Path) -> tuple[dict, object]:
    config = json.loads((run_dir / "simulation_config.json").read_bytes())
    cache = load_clip_readouts(config, run_dir)
    if cache is None:
        raise ValueError("Evidence ranking replay needs archived TRIBE predictions")
    return config, cache


def replay_run(run_dir: Path, rank_settings: dict, calibration_path: Path) -> dict:
    config, cache = _run_inputs(run_dir)
    baseline, scale, maps_sha = neutral_calibration(calibration_path, cache.variant)
    if tuple(cache.baseline) != baseline or json.loads(cache.raw)["provenance"]["maps_sha256"] != maps_sha:
        raise ValueError("The archived readouts differ from the frozen development calibration")
    rank_settings = {**rank_settings, "neutral_scale": scale}
    audit = audit_run(run_dir, config, include_replay=True)
    activations = audit.pop("replay")
    controller_config = cache.controller_config(config)
    settings = {
        arm: PrescienceTwitterConfig.from_simulation_config({
            **controller_config, "prescience": {
                **controller_config["prescience"], "evidence_ranking": {**rank_settings, "variant": variant},
            }
        })
        for arm, variant in RANKING_ARMS.items()
    }
    states = {arm: {} for arm in settings}
    records = []
    for activation in activations:
        actor_id = activation.repost.actor_id
        round_number = activation.state.round_number
        decisions = {}
        for arm, policy in settings.items():
            if actor_id not in states[arm]:
                states[arm][actor_id] = policy.create_actor_state(actor_id)
            state = states[arm][actor_id].activate(round_number, (
                (source_id, policy.source_readouts[source_id]) for source_id in activation.state.observed_source_ids
            ))
            _, decisions[arm] = policy.ranking.decide(
                actor_id, round_number, state.decayed_state, activation.evidence_candidates,
            )
        if decisions["text-only"].opportunity:
            if any(not decision.opportunity for decision in decisions.values()):
                raise ValueError("Replay policies used different repost opportunities")
            records.append({
                "round_number": round_number, "actor_id": actor_id,
                "eligible_source_ids": [candidate.source_id for candidate in activation.evidence_candidates],
                "targets": {arm: decision.selected_source_id for arm, decision in decisions.items()},
            })
    comparisons = [("tribe-ranked", "text-only"), ("tribe-shuffled", "text-only"), ("tribe-ranked", "tribe-shuffled")]
    return {
        "run_dir": str(run_dir), "simulation_id": config.get("simulation_id"), "verified_activations": len(activations),
        "neutral_scale": scale, "opportunities": len(records),
        "opportunities_with_candidates": sum(bool(row["eligible_source_ids"]) for row in records),
        "opportunities_with_choice": sum(len(row["eligible_source_ids"]) > 1 for row in records),
        "source_repost_counts": {
            arm: dict(sorted(Counter(row["targets"][arm] for row in records if row["targets"][arm]).items()))
            for arm in settings
        },
        "target_changes": {
            f"{left}_vs_{right}": sum(row["targets"][left] != row["targets"][right] for row in records)
            for left, right in comparisons
        },
        "shuffled_readouts_from_source": settings["tribe-shuffled"].ranking.readout_sources, "decisions": records,
    }


def prepare_pilot(run_dir: Path, target: Path, rank_settings: dict) -> None:
    config, cache = _run_inputs(run_dir)
    target.mkdir(parents=True, exist_ok=False)
    (target / CACHE_FILE).write_bytes(cache.raw)
    shutil.copyfile(run_dir / "twitter_profiles.csv", target / "twitter_profiles.csv")
    config["multimodal_readouts"] = {"file": CACHE_FILE, "sha256": cache.sha256, "variant": cache.variant}
    config["prescience"]["evidence_ranking"] = {**rank_settings, "variant": "tribe"}
    _write_json(target / "simulation_config.json", config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--calibration-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pilot-inputs", type=Path, help="Write a runnable pilot using the first archived run")
    parser.add_argument("--reposts-per-actor", type=int, default=1)
    parser.add_argument("--neural-weight", type=float, default=DEFAULT_NEURAL_WEIGHT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    run_dirs = [path.resolve() for path in args.run_dirs]
    if len(run_dirs) != len(set(run_dirs)):
        parser.error("Choose distinct archived runs")
    rank_settings = {"reposts_per_actor": args.reposts_per_actor, "neural_weight": args.neural_weight}
    runs = [replay_run(path, rank_settings, args.calibration_cache) for path in run_dirs]
    changes = Counter()
    for row in runs:
        changes.update(row["target_changes"])
    report = {
        "interpretation": "Fixed-history replay using audited candidates. Feed and forecast effects require a live run.",
        "neutral_calibration_sha256": sha256_file(args.calibration_cache),
        **rank_settings,
        "opportunities": sum(row["opportunities"] for row in runs),
        "opportunities_with_candidates": sum(row["opportunities_with_candidates"] for row in runs),
        "opportunities_with_choice": sum(row["opportunities_with_choice"] for row in runs),
        "target_changes": dict(changes), "runs": runs,
    }
    _write_json(args.output, report)
    if args.pilot_inputs is not None:
        prepare_pilot(run_dirs[0], args.pilot_inputs, {**rank_settings, "neutral_scale": runs[0]["neutral_scale"]})
    print(f"{report['opportunities_with_choice']} opportunities with multiple candidates. Target changes: {dict(changes)}")


if __name__ == "__main__":
    main()
