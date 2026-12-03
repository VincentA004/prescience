"""Separate protected forecast routing from persona interpretation on matched worlds."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import fmean

from app.prescience.forecast_report import binary_brier
from app.prescience.persona_interpretation import PROTOCOL, attach_readings, valid_readings
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import DEADLINE
from scripts.benchmark_evidence_interpretation import run
from scripts.compare_macro_attention import MACRO, _cluster_interval
from scripts.demo_investigation import FIXTURE, archive

ARMS = ("original", "interpretation", "protected", "protected_interpretation")


def trace(transition, actor, calibrated):
    row = transition["actors"][actor]
    observed = row["observed_source_ids"]
    return {
        "forecast": transition["probability_yes"],
        "requests": [{key: request[key] for key in ("source_id", "delivery_tick", "expected_gain_bits")}
                     for request in transition["archive_requests"] if request["actor_id"] == actor],
        "peer_requests": len(transition["archive_requests"]) -
        sum(request["actor_id"] == actor for request in transition["archive_requests"]),
        "received": sorted(set(observed)),
        "duplicate_deliveries": len(observed) - len(set(observed)),
        "read": row["attended_source_ids"],
        "deferred": row["deferred_source_ids"],
        "calibrated_read": transition["event_forecast"]["attended_source_ids"],
        "received_calibrated": sorted(set(observed) & calibrated),
    }


async def benchmark(args):
    cache = json.loads(args.readings.read_bytes())
    if cache["design"]["protocol"] != PROTOCOL or any(not valid_readings(row) for row in cache["readings"].values()):
        raise ValueError("Invalid interpretation cache")
    outcomes = {row["event_id"]: row["outcome"] for row in
                json.loads((MACRO / "comparisons.json").read_bytes())["events"]}
    events = []
    for event_id, contract in archive()["contracts"].items():
        if args.event and event_id != args.event:
            continue
        futures = []
        for entry in contract["futures"]:
            original = entry["scenario"]
            interpreted = attach_readings(original, contract["family"], cache["readings"])
            protected = original | {"investigation": original["investigation"] | {"protect_forecast_route": True}}
            both = protected | {"evidence_interpretations": interpreted["evidence_interpretations"]}
            results = await asyncio.gather(*(run(entry, scenario, original=index == 0)
                                             for index, scenario in enumerate((original, interpreted, protected, both))))
            actor = original["information_forecast"]["actor"]
            calibrated = original["information_forecast"]["observations"].keys()
            futures.append({"seed": entry["seed"], "arms": {
                arm: {"journal": result["journal"],
                      "ticks": [trace(tick, actor, calibrated) for tick in result["rounds"]]}
                for arm, result in zip(ARMS, results, strict=True)}})
        ticks = []
        for index in range(DEADLINE):
            probabilities = {arm: fmean(future["arms"][arm]["ticks"][index]["forecast"] for future in futures)
                             for arm in ARMS}
            ticks.append({"probabilities": probabilities, "brier": {
                arm: binary_brier(probability, outcomes[event_id]) for arm, probability in probabilities.items()}})
        events.append({"event_id": event_id, "reference_month": contract["month"], "futures": futures, "ticks": ticks})
        print(event_id, ticks[-1]["brier"], flush=True)
    futures = [future for event in events for future in event["futures"]]
    metrics = []
    for index in range(DEADLINE):
        rows = {arm: [future["arms"][arm]["ticks"][index] for future in futures] for arm in ARMS}
        comparisons = {}
        for baseline, variant in (("original", "protected"), ("interpretation", "protected_interpretation"),
                                  ("protected", "protected_interpretation")):
            lost_requests = sum(bool(before["requests"]) and not after["requests"]
                                for before, after in zip(rows[baseline], rows[variant], strict=True))
            comparisons[f"{variant}_vs_{baseline}"] = {
                "forecaster_request_disappeared": lost_requests,
                "forecast_changed": sum(abs(before["forecast"] - after["forecast"]) > 1e-12
                                        for before, after in zip(rows[baseline], rows[variant], strict=True)),
            }
            if len(events) == 24 and index == DEADLINE - 1:
                comparisons[f"{variant}_vs_{baseline}"]["paired_brier_gain_interval"] = _cluster_interval([
                    {"reference_month": event["reference_month"],
                     "brier_gain": event["ticks"][index]["brier"][baseline] - event["ticks"][index]["brier"][variant]}
                    for event in events])
        metrics.append({"tick": index + 1,
                        "brier": {arm: fmean(event["ticks"][index]["brier"][arm] for event in events) for arm in ARMS},
                        "comparisons": comparisons,
                        "forecast_requests": {arm: sum(len(row["requests"]) for row in rows[arm]) for arm in ARMS},
                        "mean_distinct_calibrated_read": {arm: fmean(len(row["calibrated_read"]) for row in rows[arm])
                                                          for arm in ARMS}})
    write_json(args.output, {"fixture_sha256": sha256_file(FIXTURE), "readings_sha256": sha256_file(args.readings),
                             "paired_futures": len(futures), "metrics": metrics, "events": events})
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event", choices=archive()["contracts"])
    print(json.dumps(asyncio.run(benchmark(parser.parse_args())), indent=2))
