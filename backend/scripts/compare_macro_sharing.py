"""Evaluate information-gain sharing on all 24 frozen macro contracts."""

import argparse
import asyncio
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from math import log, log1p
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

from app.prescience.forecast_report import binary_brier
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import DEADLINE, FORECASTER, sharing_jobs
from scripts.compare_macro_attention import FAMILY_FEATURES, MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, calibrations, compile_cohort
from scripts.world_future import execute_world_future, verified_world_frames

ARMS = {"baseline": "current", "intervention": "actor_gain"}


def summarize_future(rounds, result):
    scheduled, after_close, reposts = [], [], []
    received, ordered = {}, []
    sender_opportunities = 0
    max_candidates = 0
    for frame in rounds:
        payload = frame["payload"]
        state = payload["actors"]["simulation"]
        tick = payload["round"]
        transition = payload["events"][0]["transition"]
        # Native repost events record what shipped. Refresh receipts record who received it.
        shares = {event["id"]: event for event in transition["events"] if event["kind"] == "share"}
        readers = {message: [] for message in shares}
        for op in state["platform_operations"]:
            if op["tick"] == tick and op["method"] == "refresh":
                for message in op["seen"]:
                    if message in readers:
                        readers[message].append(op["actor_id"])
        for event_id, event in shares.items():
            reposts.append([tick, event["actor_id"], event["source_id"], sorted(readers[event_id])])
        ordered.extend(shares)
        reporter = transition["actors"][FORECASTER]
        received[str(tick)] = sorted(set(reporter["observed_source_ids"]))
        choices = {action["actor_id"]: action["offered_source"] for action in transition["actions"]
                   if action["action"] == "share"}
        signals = sorted([tick + 1, actor, source] for actor, source in choices.items())
        if tick >= DEADLINE:
            after_close.extend(signals)
            continue
        scheduled.extend(signals)
        for actor, brain in state["brains"].items():
            if not state["world"]["followers"][actor] or (state["budgets"][actor] == 0 and actor not in choices):
                continue
            considered = {row["evidence"]["id"] for row in brain["memory"] if row["attended_tick"] is not None}
            already_shared = set(brain["shared"]) - {choices.get(actor)}
            candidates = (considered & state["scenario"]["information_forecast"]["observations"].keys()) - already_shared
            max_candidates = max(max_candidates, len(candidates))
            sender_opportunities += len(candidates) > 1
    return {
        "journal_sha256": result["journal_sha256"],
        "probability_yes": result["probability_yes"],
        "scheduled_reposts": scheduled,
        "delivered_reposts": sorted(reposts),
        "repost_order": ordered,
        "scheduled_after_close": after_close,
        "reporter_received_by_tick": received,
        "forecast_sources": transition["event_forecast"]["attended_source_ids"],
        "max_candidates_before_close": max_candidates,
        "actor_ticks_with_multiple_candidates": sender_opportunities,
    }


def run_contract(scenario, family, month, pairs, platform):
    checkpoint, jobs = asyncio.run(sharing_jobs(scenario, pairs=pairs, platform=platform))
    paired = [{"pair": index + 1} for index in range(pairs)]
    for arm, index, job in jobs:
        result = execute_world_future(job)
        frames = asyncio.run(verified_world_frames(job, result))
        entry = paired[index]
        seed = str(result["seed"])
        if entry.setdefault("seed", seed) != seed:
            raise ValueError("Paired sharing runs must use the same seed")
        entry[ARMS[arm]] = summarize_future(frames, result)
    return {"event_id": scenario["forecast"]["event_id"], "family": family, "reference_month": month,
            "checkpoint_sha256": checkpoint["sha256"], "pairs": paired}


def score_contract(row, outcome):
    pairs = row["pairs"]
    variants = tuple(ARMS.values())
    metrics = {}
    for variant in variants:
        probability = fmean(pair[variant]["probability_yes"] for pair in pairs)
        metrics[variant] = {"probability_yes": probability, "brier": binary_brier(probability, outcome),
                            "log_loss": -log(probability) if outcome else -log1p(-probability)}
    changes = {
        field: sum(pair["current"][field] != pair["actor_gain"][field] for pair in pairs)
        for field in ("scheduled_reposts", "delivered_reposts", "repost_order", "scheduled_after_close",
                      "reporter_received_by_tick", "forecast_sources", "probability_yes")
    }
    return {**row, "outcome": outcome, "scores": metrics, "changed_pairs": changes}


def summarize(rows):
    scores = [row["scores"] for row in rows]
    gains = [score["current"]["brier"] - score["actor_gain"]["brier"] for score in scores]
    pairs = [pair for row in rows for pair in row["pairs"]]
    return {
        "contracts": len(rows),
        "matched_pairs": sum(len(row["pairs"]) for row in rows),
        "verified_futures": 2 * sum(len(row["pairs"]) for row in rows),
        "brier_wins": sum(gain > 0 for gain in gains),
        "brier_losses": sum(gain < 0 for gain in gains),
        "brier_ties": sum(gain == 0 for gain in gains),
        "mean_brier_gain": fmean(gains),
        "mean_brier": {arm: fmean(score[arm]["brier"] for score in scores) for arm in ARMS.values()},
        "mean_log_loss": {arm: fmean(score[arm]["log_loss"] for score in scores) for arm in ARMS.values()},
        "changed_contracts": {key: sum(row["changed_pairs"][key] > 0 for row in rows)
                              for key in rows[0]["changed_pairs"]},
        "changed_pairs": {key: sum(row["changed_pairs"][key] for row in rows)
                          for key in rows[0]["changed_pairs"]},
        "reposts_scheduled_after_close": {arm: sum(len(pair[arm]["scheduled_after_close"]) for pair in pairs)
                                          for arm in ARMS.values()},
        "max_candidates_before_close": max(pair["actor_gain"]["max_candidates_before_close"] for pair in pairs),
        "actor_ticks_with_multiple_candidates": sum(pair["actor_gain"]["actor_ticks_with_multiple_candidates"]
                                                    for pair in pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--platform", choices=("oasis", "memory"), default="oasis")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        events_path, settlements_path = MACRO / "events.json", MACRO / "comparisons.json"
        events = json.loads(events_path.read_bytes())["events"]
        if len({event["event_id"] for event in events}) != 24 or len(events) != 24:
            raise ValueError("Expected the exact frozen 24-contract cohort")
        models = calibrations(TRAINING, PCE_HISTORY)
        cohort = list(compile_cohort(events, MEASUREMENTS, models))
        args.output.mkdir(parents=True, exist_ok=False)
        futures = {}
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as worker:
            jobs = [worker.submit(run_contract, *entry, args.pairs, args.platform) for entry in cohort]
            for job in as_completed(jobs):
                result = job.result()
                event_id = result["event_id"]
                futures[event_id] = result
                print(f"{event_id} verified {2 * len(result['pairs'])} futures", file=sys.stderr, flush=True)
        design = {
            "timing": "retrospective replay", "platform": args.platform, "pairs_per_contract": args.pairs,
            "held_fixed": ["T0 checkpoint", "seed per pair", "release schedule", "network", "reading and repost budgets",
                           "joint release model", "reporter information-gain attention"],
            "forecast_cutoff_tick": DEADLINE,
            "events_sha256": sha256_file(events_path), "candidate_measurements_sha256": sha256_file(MEASUREMENTS),
            "calibrations": {family: training for family, (_, training) in models.items()},
        }
        forecasts = [futures[event["event_id"]] for event in events]
        write_json(args.output / "forecasts.json", {"design": design, "events": forecasts})
        settlements = {row["event_id"]: row["outcome"] for row in json.loads(settlements_path.read_bytes())["events"]}
        if settlements.keys() != futures.keys():
            raise ValueError("Settlements must match the frozen forecasts")
        rows = [score_contract(forecast, settlements[forecast["event_id"]]) for forecast in forecasts]
        metrics = {"all": summarize(rows),
                   **{family: summarize([row for row in rows if row["family"] == family]) for family in FAMILY_FEATURES}}
        write_json(args.output / "comparison.json",
                   {"design": {**design, "settlements_sha256": sha256_file(settlements_path)}, "metrics": metrics, "events": rows})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
