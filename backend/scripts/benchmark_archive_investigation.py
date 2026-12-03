"""Compare active archive search policies on the frozen Prescience macro cohort."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from app.prescience.forecast_report import binary_brier
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import DEADLINE, checked_prefix
from scripts.benchmark_persona_layer import (
    FUTURES, SOURCES, SOURCE_ROOT, apply_judgments, configure_world, draw_sources, run_future,
)
from scripts.compare_macro_attention import MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, _cluster_interval, calibrations, compile_cohort
from scripts.experiment_location_personas import matched_seeds

POLICIES = ("push_only", "random_search", "information_gain", "coordinated_gain")
EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "persona-layer"


def with_archive(scenario):
    catalog = {row["source_id"]: row["published_at"] for row in scenario["provenance"]["persona_evidence"]}
    if len(catalog) != SOURCES or catalog.keys() != {row["id"] for row in scenario["evidence"]}:
        raise ValueError("Every future needs exactly eight dated archive sources")
    scenario["investigation"] = {"policy": "push_only", "catalog": catalog, "through_tick": DEADLINE}
    # Push ticks stay as configured. Earlier vintages are searchable once investigation starts.
    for row in scenario["evidence"]:
        row["available_tick"] = 1
    return scenario


def summarize(rows):
    futures = [future for event in rows for future in event["futures"]]
    metrics = {"events": len(rows), "paired_futures": len(futures), "policies": {}, "comparisons": {}}
    for policy in POLICIES:
        traces = [row["arms"][policy] for row in futures]
        requests = [request for trace in traces for tick in trace["archive_trace"] for request in tick["requests"]]
        calibrated_requests = [
            Counter(request["source_id"] for tick in trace["archive_trace"] for request in tick["requests"]
                    if request["source_id"] in future["calibrated_sources"])
            for trace, future in zip(traces, futures, strict=True)
        ]
        measured = sum(len(trace["forecaster_sources"]) for trace in traces)
        metrics["policies"][policy] = {
            "mean_brier": fmean(event["brier"][policy] for event in rows),
            "archive_requests": len(requests),
            "requests_for_calibrated_sources": sum(counts.total() for counts in calibrated_requests),
            "mean_distinct_calibrated_sources_requested": fmean(map(len, calibrated_requests)),
            "mean_requests_for_most_requested_calibrated_source": fmean(
                max(counts.values(), default=0) for counts in calibrated_requests),
            "mean_calibrated_sources_read": measured / len(traces),
            "futures_with_all_calibrated_sources": sum(len(trace["forecaster_sources"]) == len(future["calibrated_sources"])
                                                       for trace, future in zip(traces, futures, strict=True)),
        }
    for index, policy in enumerate(POLICIES):
        for baseline in POLICIES[:index]:
            metrics["comparisons"][f"{policy}_vs_{baseline}"] = compare_policies(rows, futures, policy, baseline)
    return metrics


def compare_policies(rows, futures, policy, baseline):
    deltas = [row["brier"][baseline] - row["brier"][policy] for row in rows]
    compare = {
        "brier_gain": fmean(deltas),
        "wins": sum(value > 1e-12 for value in deltas),
        "losses": sum(value < -1e-12 for value in deltas),
        "events_probability_changed": sum(abs(row["probabilities"][policy] - row["probabilities"][baseline])
                                          > 1e-12 for row in rows),
        "futures_with_new_forecaster_evidence": sum(bool(set(row["arms"][policy]["forecaster_sources"])
            - set(row["arms"][baseline]["forecaster_sources"])) for row in futures),
    }
    if len(rows) == 24:
        compare["month_bootstrap_95_interval"] = _cluster_interval([
            {"reference_month": row["reference_month"], "brier_gain": gain}
            for row, gain in zip(rows, deltas, strict=True)
        ])
    return compare


async def benchmark(args):
    events_path, outcomes_path = MACRO / "events.json", MACRO / "comparisons.json"
    sources_path, vintages_path = SOURCE_ROOT / "sources.json", SOURCE_ROOT / "industrial-production-vintages.json"
    events = json.loads(events_path.read_bytes())["events"]
    outcomes = {row["event_id"]: row["outcome"] for row in json.loads(outcomes_path.read_bytes())["events"]}
    supplements = json.loads(sources_path.read_bytes())
    vintages = json.loads(vintages_path.read_bytes())
    judgments = json.loads(args.judgments.read_bytes())
    design = judgments["design"]
    master_seed, roster = design["master_seed"], design["roster"]
    if len(events) != 24 or len(outcomes) != 24 or len(roster) != 16 or set(outcomes) != set(supplements):
        raise ValueError("Use the 24 frozen events, full source pack and original 16-persona roster")
    rows = []
    for original, family, month in compile_cohort(events, MEASUREMENTS, calibrations(TRAINING, PCE_HISTORY)):
        key = original["forecast"]["event_id"]
        if args.event and key != args.event:
            continue
        seeds = await matched_seeds(original, FUTURES, args.platform)
        baseline = original | {"historical_prior": design["historical_base_rates"][family]}
        futures = []
        for seed in seeds:
            drawn = draw_sources(baseline, supplements[key], vintages, seed)
            world = configure_world(baseline, roster, drawn, master_seed, seed)
            scenario = with_archive(apply_judgments(world, judgments["families"][family]["profile"]))
            checkpoint, = await checked_prefix(scenario, through=0, platform=args.platform)
            results = await asyncio.gather(*(run_future(
                scenario, seed, args.platform, checkpoint,
                intervention=None if policy == "push_only" else {"search_policy": policy},
            ) for policy in POLICIES))
            futures.append({"seed": str(seed), "checkpoint_sha256": checkpoint["sha256"],
                            "sources": scenario["provenance"]["persona_evidence"],
                            "calibrated_sources": sorted(scenario["information_forecast"]["observations"]),
                            "arms": dict(zip(POLICIES, results, strict=True))})
        probabilities = {policy: fmean(row["arms"][policy]["probability_yes"] for row in futures)
                         for policy in POLICIES}
        rows.append({"event_id": key, "family": family, "reference_month": month,
                     "source_cutoff_at": original["forecast"]["source_cutoff_at"], "outcome": outcomes[key],
                     "futures": futures, "probabilities": probabilities,
                     "brier": {policy: binary_brier(prob, outcomes[key]) for policy, prob in probabilities.items()}})
        print(f"{key}: verified {len(POLICIES) * FUTURES} runs", flush=True)
    if not rows:
        raise ValueError("No frozen event matched")
    metrics = {"all": summarize(rows), **{family: summarize([row for row in rows if row["family"] == family])
                                         for family in sorted({row["family"] for row in rows})}}
    write_json(args.output, {"design": {
        "agents": len(roster), "futures_per_event_per_policy": FUTURES, "sources_per_future": SOURCES,
        "platform": args.platform, "master_seed": master_seed, "through_tick": DEADLINE,
        "archive_requests_per_actor": 1, "request_latency_ticks": 1, "requires_spare_reading_slot": True,
        "coordinated_relay_gain_discount_per_existing_reservation": 0.5,
        "verified_runs": len(rows) * len(POLICIES) * FUTURES,
        "digests": {path.name: sha256_file(path) for path in
                    (events_path, outcomes_path, MEASUREMENTS, sources_path, vintages_path, args.judgments)},
    }, "metrics": metrics, "events": rows})
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, default=EXPERIMENT / "judgments.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event", help="Run only one frozen event")
    parser.add_argument("--platform", choices=("memory", "oasis"), default="memory")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(benchmark(args))["all"], indent=2))
