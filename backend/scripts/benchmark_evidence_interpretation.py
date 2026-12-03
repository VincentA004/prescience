"""Compare cached LLM interpretation with the original coordinated search runs."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from statistics import fmean

from app.prescience.forecast_report import binary_brier
from app.prescience.persona_interpretation import PROTOCOL, attach_readings, valid_readings
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import DEADLINE, checked_prefix
from scripts.compare_macro_attention import MACRO, _cluster_interval
from scripts.demo_investigation import FIXTURE, POLICY, archive
from scripts.world_future import execute_world_future, verified_world_frames

ARMS = ("original", "interpretation")


async def run(entry, scenario, *, original):
    checkpoint, = await checked_prefix(scenario, through=0, platform="memory")
    if original and checkpoint["sha256"] != entry["checkpoint"]:
        raise ValueError("Baseline checkpoint changed")
    job = {"kind": "world_future", "protocol": 1, "checkpoint": checkpoint, "seed": int(entry["seed"]),
           "through": DEADLINE, "platform": "memory", "intervention": {"search_policy": POLICY}}
    result = await asyncio.to_thread(execute_world_future, job)
    if original and result["journal_sha256"] != entry["journal"]:
        raise ValueError("Baseline replay changed")
    frames = await verified_world_frames(job, result)
    rounds = [frame["payload"]["events"][0]["transition"] for frame in frames]
    return {"journal": result["journal_sha256"], "rounds": rounds}


def signature(rows, key):
    return sorted((row["actor_id"], row[key]) for row in rows)


def compare_tick(before, after):
    states = [row["mental_state"] for row in after["actors"].values()]
    return {
        "tick": after["tick"],
        "probabilities": [before["probability_yes"], after["probability_yes"]],
        "forecaster_evidence": [row["event_forecast"]["attended_source_ids"] for row in (before, after)],
        "mental_state_updates": sum(bool(state["new_readings"]) for state in states),
        "report_interpretations_applied": sum(len(state["new_readings"]) for state in states),
        "actors_with_directional_reaction": sum(state["direction"] != 0 for state in states),
        "requests_changed": signature(before["archive_requests"], "source_id") !=
        signature(after["archive_requests"], "source_id"),
        "shares_changed": signature([row for row in before["actions"] if row["action"] == "share"], "offered_source")
        != signature([row for row in after["actions"] if row["action"] == "share"], "offered_source"),
        "follow_up_requests": sum(row["qualitative_topic_match"] for row in after["archive_requests"]),
    }


def summarize(events):
    results = []
    for tick in range(DEADLINE):
        rows = [event["ticks"][tick] for event in events]
        runs = [run["ticks"][tick] for event in events for run in event["futures"]]
        brier = {arm: fmean(row["brier"][arm] for row in rows) for arm in ARMS}
        results.append({
            "tick": tick + 1,
            "brier": brier,
            "brier_gain": brier["original"] - brier["interpretation"],
            "events_changed": sum(abs(row["probabilities"]["original"] - row["probabilities"]["interpretation"]) > 1e-12
                                  for row in rows),
            "futures_changed": sum(abs(row["probabilities"][1] - row["probabilities"][0]) > 1e-12 for row in runs),
            "futures_with_changed_requests": sum(row["requests_changed"] for row in runs),
            "futures_with_changed_shares": sum(row["shares_changed"] for row in runs),
            **{key: sum(row[key] for row in runs) for key in ("mental_state_updates", "report_interpretations_applied",
                                                            "actors_with_directional_reaction", "follow_up_requests")},
        })
    if len(events) == 24:
        results[-1]["month_bootstrap_95_interval"] = _cluster_interval([
            {"reference_month": event["reference_month"],
             "brier_gain": event["ticks"][-1]["brier"]["original"] - event["ticks"][-1]["brier"]["interpretation"]}
            for event in events
        ])
    return results


async def benchmark(args):
    fixture = archive()
    cache_bytes = args.readings.read_bytes()
    cache = json.loads(cache_bytes)
    if cache["design"]["protocol"] != PROTOCOL or any(not valid_readings(row) for row in cache["readings"].values()):
        raise ValueError("Invalid interpretation cache")
    outcomes_path = MACRO / "comparisons.json"
    outcomes = {row["event_id"]: row["outcome"] for row in json.loads(outcomes_path.read_bytes())["events"]}
    events = []
    june_example = []
    for key, contract in fixture["contracts"].items():
        if args.event and key != args.event:
            continue
        outcome = outcomes[key]
        runs = []
        for index, entry in enumerate(contract["futures"]):
            scenario = entry["scenario"]
            intervention = attach_readings(scenario, contract["family"], cache["readings"])
            before, after = await asyncio.gather(
                run(entry, scenario, original=True), run(entry, intervention, original=False),
            )
            ticks = [compare_tick(a, b) for a, b in zip(before["rounds"], after["rounds"], strict=True)]
            if not index and key == "KXPCECORE-26JUN-T0.2":
                june_example = [
                    {"tick": row["tick"], "mental_states": {actor: state["mental_state"]
                     for actor, state in row["actors"].items()}, "requests": row["archive_requests"], "actions": row["actions"]}
                    for row in after["rounds"]
                ]
            runs.append({"seed": entry["seed"], "journals": [before["journal"], after["journal"]], "ticks": ticks})
        ticks = []
        for index in range(DEADLINE):
            probabilities = {arm: fmean(run["ticks"][index]["probabilities"][i] for run in runs)
                             for i, arm in enumerate(ARMS)}
            ticks.append({"tick": index + 1, "probabilities": probabilities,
                          "brier": {arm: binary_brier(value, outcome) for arm, value in probabilities.items()}})
        print(f"{key}: {ticks[-1]['brier']}", flush=True)
        events.append({"event_id": key, "reference_month": contract["month"], "family": contract["family"],
                       "outcome": outcome, "futures": runs, "ticks": ticks})
    metrics = summarize(events)
    design = {"events": len(events), "paired_futures": sum(len(event["futures"]) for event in events),
              "agents": 16, "sources_per_future": 8, "master_seed": fixture["master"], "through_tick": DEADLINE,
              "policy": POLICY, "model": cache["design"], "forecast": "unchanged joint release model",
              "fixture_sha256": sha256_file(FIXTURE), "readings_sha256": hashlib.sha256(cache_bytes).hexdigest(),
              "outcomes_sha256": sha256_file(outcomes_path)}
    write_json(args.output, {"design": design, "metrics": metrics, "events": events, "june_pce_example": june_example})
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event", choices=archive()["contracts"])
    print(json.dumps(asyncio.run(benchmark(parser.parse_args())), indent=2))
