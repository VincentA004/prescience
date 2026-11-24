"""Replay calibrated arousal through saved OASIS repost opportunities."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.action_controller import repost_probability
from app.prescience.state_engine import HALF_LIFE_ROUNDS, UPDATE_GAIN
from app.prescience.twitter_audit import audit_run
from scripts.run_tribe_clips import sha256_file, write_json

ARMS = ("direct", "direct-plus-pooled-tribe", "direct-plus-temporal-tribe")


def affect_activation(previous, elapsed_rounds, estimate, median):
    decayed = previous * 2.0 ** (-elapsed_rounds / HALF_LIFE_ROUNDS)
    if estimate is None:
        return decayed
    drive = min(1.0, max(-1.0, (estimate - median) / 3.0))
    return decayed + UPDATE_GAIN * (drive - decayed)


def find_estimates(config, transfer):
    posts = config.get("event_config", {}).get("initial_posts", [])
    if not posts or not all("source_id" in post for post in posts):
        return {}
    source_ids = [post["source_id"] for post in posts]
    if len(source_ids) != len(set(source_ids)) or any(f"kalshi-{key}" not in transfer for key in source_ids):
        return {}
    estimates = {}
    for post in posts:
        key = post["source_id"]
        entry = transfer[f"kalshi-{key}"]
        if hashlib.sha256(post["content"].encode()).hexdigest() != entry["content_sha256"]:
            return {}
        estimates[key] = {arm: entry["estimated_arousal"][arm] for arm in ARMS}
        if not all(1 <= value <= 7 for value in estimates[key].values()):
            raise ValueError(f"Arousal estimate outside the rating scale for {key}")
    return estimates


def replay(rows, estimates, baseline, beta):
    states = {}
    result = []
    for row in rows:
        actor = row.repost.actor_id
        last = states.get(actor, dict.fromkeys(ARMS, 0.0))
        source = row.state.applied_source_id
        drives = estimates[source] if source is not None else {}
        current = {
            name: affect_activation(last[name], row.state.elapsed_rounds, drives.get(name), baseline)
            for name in ARMS
        }
        states[actor] = current
        target, draw = row.repost.target, row.repost.draw
        if target is None:
            continue
        probabilities = {"beta-zero": repost_probability(0.0, 0.0)}
        probabilities.update({arm: repost_probability(current[arm], beta) for arm in ARMS})
        result.append({
            "step": row.step, "actor_id": actor, "applied_source_id": source,
            "target_post_id": target.post_id, "draw": draw, "activation": current,
            "probabilities": probabilities,
            "would_repost": {arm: draw < probability for arm, probability in probabilities.items()},
        })
    return result


def run(root, affect_report, beta):
    calibration = json.loads(affect_report.read_bytes())
    baseline = calibration["development_arousal_median"]
    if not 1 <= baseline <= 7:
        raise ValueError("Expected a finite development arousal median on the 1–7 scale")
    runs = []
    for path in sorted(root.glob("*/*/beta-zero/simulation_config.json")):
        config = json.loads(path.read_bytes())
        estimates = find_estimates(config, calibration["unlabeled_kalshi_transfer"])
        if not estimates:
            continue
        if config["prescience"].get("beta") != 0 or "evidence_ranking" in config["prescience"]:
            raise ValueError("Arousal shadow replay needs the ordinary audited beta-zero controller")
        audit = audit_run(path.parent, config, include_replay=True)
        rows = audit["replay"]
        runs.append({
            "run": str(path.parent),
            "activations": len(rows),
            "scored_source_ids": sorted(estimates),
            "opportunities": replay(rows, estimates, baseline, beta),
        })
    if not runs:
        raise ValueError("No archived runs share all frozen post texts with this affect report")
    outcomes = [item for row in runs for item in row["opportunities"]]
    if not outcomes:
        raise ValueError("The matched traces contain no eligible repost opportunities")
    output = {
        "scope": "Mechanics only. The feeds, targets, successful repost history, and draws stay fixed.",
        "beta": beta,
        "arousal_baseline": baseline,
        "affect_report_sha256": sha256_file(affect_report),
        "runs": runs,
        "eligible_opportunities": len(outcomes),
        "summary": {},
    }
    for arm in ("beta-zero", *ARMS):
        values = [(row["probabilities"][arm], row["would_repost"][arm]) for row in outcomes]
        output["summary"][arm] = {
            "open_gates": sum(gate for _, gate in values),
            "flips_vs_beta_zero": sum(gate != row["would_repost"]["beta-zero"]
                                      for (_, gate), row in zip(values, outcomes, strict=True)),
            "flips_vs_direct": sum(gate != row["would_repost"]["direct"]
                                   for (_, gate), row in zip(values, outcomes, strict=True)),
            "max_abs_probability_delta_vs_direct": max(
                abs(prob - row["probabilities"]["direct"]) for (prob, _), row in zip(values, outcomes, strict=True)
            ),
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--affect-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--beta", type=float, default=1.0)
    args = parser.parse_args()
    if args.output.exists() or not math.isfinite(args.beta) or args.beta < 0:
        parser.error("Choose a new report and a nonnegative finite beta")
    write_json(args.output, run(args.archive, args.affect_report, args.beta))
