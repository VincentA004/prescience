"""Measure what the frozen joint-release model does with complete evidence."""

import argparse
import asyncio
import json
from itertools import combinations, permutations
from math import isclose
from pathlib import Path
from statistics import fmean

from app.prescience.forecast_report import binary_brier
from app.prescience.world_simulation import WorldSimulation
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import checked_prefix
from scripts.benchmark_archive_investigation import EXPERIMENT, compare_policies, with_archive
from scripts.benchmark_persona_layer import FUTURES, SOURCE_ROOT, apply_judgments, configure_world, draw_sources, run_future
from scripts.compare_macro_attention import MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, calibrations, compile_cohort

CONTROLS = ("push_only", "coordinated_gain")
ARMS = (*CONTROLS, "full_evidence")


def deliver_all(scenario):
    information = scenario["information_forecast"]
    actor = information["actor"]
    measurements = information["observations"]
    scenario["actors"][actor]["profile"]["attention_slots"] = len(measurements)
    for event in scenario["events"]:
        if event["kind"] == "release" and event["source_id"] in measurements:
            event["audience"] = sorted({*event["audience"], actor})


def evidence_checks(forecaster, sources, outcome):
    full = forecaster.estimate(sources)
    full_brier = binary_brier(full, outcome)
    diagnostics = []
    for omitted in sources:
        probability = forecaster.estimate([source for source in sources if source != omitted])
        diagnostics.append({"source_id": omitted, "feature": forecaster.observations[omitted][0],
                            "probability_without": probability,
                            "gain_from_adding": binary_brier(probability, outcome) - full_brier})
    return diagnostics


def explain_additions(forecaster, subsets, futures, outcome):
    """Split each event's ensemble Brier change over all source-addition orders."""
    sources = tuple(sorted(forecaster.observations))
    orders = tuple(permutations(sources))
    result = {}
    for arm in CONTROLS:
        received = [set(pair["arms"][arm]["forecaster_sources"]) for pair in futures]
        scores = {
            extras: binary_brier(fmean(subsets[tuple(sorted(seen | set(extras)))] for seen in received), outcome)
            for extras in subsets
        }
        changes = {source: [] for source in sources}
        for order in orders:
            known = ()
            for source in order:
                added = tuple(sorted((*known, source)))
                changes[source].append(scores[added] - scores[known])
                known = added
        result[arm] = {forecaster.observations[source][0]: fmean(values) for source, values in changes.items()}
        if not isclose(sum(result[arm].values()), scores[sources] - scores[()], abs_tol=1e-12):
            raise ValueError("Source additions must account for the whole Brier change")
    return result


def summarize(rows):
    futures = [pair for event in rows for pair in event["futures"]]
    summary = {
        "events": len(rows), "matched_futures": len(futures),
        "mean_brier": {arm: fmean(row["brier"][arm] for row in rows) for arm in ARMS},
        "comparisons": {arm: compare_policies(rows, futures, "full_evidence", arm) for arm in CONTROLS},
        "mean_brier_without_feature": {},
        "brier_attribution": {},
    }
    features = sorted({source["feature"] for row in rows for source in row["leave_one_out"]})
    for feature in features:
        omitted = [(source, row["outcome"]) for row in rows for source in row["leave_one_out"]
                   if source["feature"] == feature]
        summary["mean_brier_without_feature"][feature] = {
            "events": len(omitted),
            "mean_brier": fmean(binary_brier(source["probability_without"], outcome) for source, outcome in omitted),
            "mean_gain_from_adding": fmean(source["gain_from_adding"] for source, _ in omitted),
        }
    for arm in CONTROLS:
        summary["brier_attribution"][arm] = {
            feature: sum(row["brier_attribution"][arm].get(feature, 0.0) for row in rows) / len(rows)
            for feature in features
        }
    return summary


async def benchmark(args):
    controls = json.loads(args.controls.read_bytes())
    control_rows = {row["event_id"]: row for row in controls["events"]}
    events_path, outcomes_path = MACRO / "events.json", MACRO / "comparisons.json"
    sources_path, vintages_path = SOURCE_ROOT / "sources.json", SOURCE_ROOT / "industrial-production-vintages.json"
    events = json.loads(events_path.read_bytes())["events"]
    outcomes = {row["event_id"]: row["outcome"] for row in json.loads(outcomes_path.read_bytes())["events"]}
    supplements = json.loads(sources_path.read_bytes())
    vintages = json.loads(vintages_path.read_bytes())
    judgments = json.loads(args.judgments.read_bytes())
    design = judgments["design"]
    master_seed, roster = design["master_seed"], design["roster"]
    if len(events) != 24 or control_rows.keys() != outcomes.keys() or len(roster) != 16:
        raise ValueError("Use the completed matched controls from the same 24-event cohort")
    for path in (events_path, outcomes_path, MEASUREMENTS, sources_path, vintages_path, args.judgments):
        if sha256_file(path) != controls["design"]["digests"][path.name]:
            raise ValueError(f"Control input changed: {path.name}")

    rows = []
    for original, family, month in compile_cohort(events, MEASUREMENTS, calibrations(TRAINING, PCE_HISTORY)):
        key = original["forecast"]["event_id"]
        if args.event and key != args.event:
            continue
        baseline = original | {"historical_prior": design["historical_base_rates"][family]}
        control = control_rows[key]
        outcome = outcomes[key]
        if control["outcome"] != outcome or len(control["futures"]) != FUTURES:
            raise ValueError(f"Control outcome or future count changed for {key}")
        forecaster = WorldSimulation.from_scenario(original).forecaster
        sources = sorted(forecaster.observations)
        expected = forecaster.estimate(sources)
        subsets = {subset: forecaster.estimate(subset)
                   for size in range(len(sources) + 1) for subset in combinations(sources, size)}
        futures = []
        for previous in control["futures"]:
            seed = int(previous["seed"])
            drawn = draw_sources(baseline, supplements[key], vintages, seed)
            world = configure_world(baseline, roster, drawn, master_seed, seed)
            scenario = with_archive(apply_judgments(world, judgments["families"][family]["profile"]))
            checkpoint, = await checked_prefix(scenario, through=0, platform="memory")
            if (checkpoint["sha256"] != previous["checkpoint_sha256"]
                    or previous["sources"] != scenario["provenance"]["persona_evidence"]
                    or previous["calibrated_sources"] != sources):
                raise ValueError(f"Control checkpoint or evidence changed for {key}/{seed}")
            deliver_all(scenario)
            full = await run_future(scenario, seed, args.platform)
            if (full["forecaster_sources"] != sources or full["probability_yes"] != expected
                    or full["probability_path"][1] != expected):
                raise ValueError(f"Full-evidence forecast failed for {key}/{seed}")
            arms = {"full_evidence": {field: full[field] for field in
                    ("seed", "probability_yes", "probability_path", "forecaster_sources", "journal_sha256")}}
            for arm in CONTROLS:
                trace = previous["arms"][arm]
                received = tuple(trace["forecaster_sources"])
                if trace["seed"] != previous["seed"] or not isclose(trace["probability_yes"], subsets[received], abs_tol=1e-12):
                    raise ValueError(f"Control forecast disagrees with its evidence subset for {key}/{seed}")
                arms[arm] = {field: trace[field] for field in ("seed", "probability_yes", "forecaster_sources")}
            futures.append({"seed": previous["seed"], "arms": arms})
        probabilities = {arm: fmean(pair["arms"][arm]["probability_yes"] for pair in futures) for arm in ARMS}
        if any(probabilities[arm] != control["probabilities"][arm] for arm in CONTROLS):
            raise ValueError(f"Archived aggregate differs for {key}")
        rows.append({"event_id": key, "family": family, "reference_month": month, "outcome": outcome,
                     "probabilities": probabilities, "brier": {arm: binary_brier(p, outcome)
                                                               for arm, p in probabilities.items()},
                     "leave_one_out": evidence_checks(forecaster, sources, outcome),
                     "brier_attribution": explain_additions(forecaster, subsets, futures, outcome),
                     "futures": futures})
        print(f"{key}: verified {len(futures)} full-evidence runs and matched both controls", flush=True)
    if not rows:
        raise ValueError("No frozen event matched")
    metrics = {"all": summarize(rows), **{family: summarize([row for row in rows if row["family"] == family])
                                          for family in sorted({row["family"] for row in rows})}}
    write_json(args.output, {"design": {"agents": len(roster), "futures_per_event": FUTURES,
                                        "calibrated_reports": 3, "total_reports": 8, "platform": args.platform,
                                        "verified_full_evidence_runs": len(rows) * FUTURES,
                                        "controls_sha256": sha256_file(args.controls)},
                             "metrics": metrics, "events": rows})
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, default=EXPERIMENT / "judgments.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--platform", choices=("memory", "oasis"), default="memory")
    parser.add_argument("--event", help="Run one frozen event")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(benchmark(args))["all"], indent=2))
