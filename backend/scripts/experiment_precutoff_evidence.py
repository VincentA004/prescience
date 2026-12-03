"""Matched 24-contract replay with extra pre-cutoff Federal Reserve evidence."""

import argparse
import asyncio
import csv
import json
import sys
from bisect import bisect_left
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from statistics import fmean

from app.prescience.forecast_report import binary_brier
from app.prescience.information_forecast import JointReleaseModel
from app.prescience.kalshi_benchmark import utc_time
from scripts.artifact_io import sha256_file, write_json
from scripts.compare_macro_attention import (FAMILY_FEATURES, MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING,
                                             _cluster_interval, calibrations, compile_cohort)
from scripts.experiment_location_personas import add_context, generate_personas, matched_seeds, run_arm

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "precutoff-sources"
FEATURE = "latest_industrial_production_change"
ARMS = ("original", "added_context", "added_predictor")


def fit_added_feature(path):
    releases = json.loads(path.read_bytes())
    dates = [utc_time(row["published_at"]) for row in releases]
    if dates != sorted(set(dates)):
        raise ValueError("Expected one strictly ordered record per industrial production release")
    frozen_training_cutoff = utc_time("2026-01-01T00:00:00Z")

    def value_at(released_on):
        cutoff = utc_time(f"{released_on}T00:00:00Z")
        index = bisect_left(dates, cutoff)
        if not index or cutoff >= frozen_training_cutoff:
            raise ValueError(f"Missing strictly earlier industrial production vintage for {cutoff}")
        return releases[index - 1]["value"]

    groups = {family: [] for family in FAMILY_FEATURES}
    with TRAINING.open(newline="") as source:
        for row in csv.DictReader(source):
            groups[row["family"]].append([float(row[key]) for key in ("target", "anchor", "first", "second")]
                                         + [value_at(row["target_released_on"])])
    with PCE_HISTORY.open(newline="") as source:
        for row in csv.DictReader(source):
            groups["core_pce"].append([float(row[key]) for key in ("core_pce", *FAMILY_FEATURES["core_pce"])]
                                      + [value_at(row["pce_released_on"])])
    return {family: JointReleaseModel.fit((*FAMILY_FEATURES[family], FEATURE), data)
            for family, data in groups.items()}, {family: len(data) for family, data in groups.items()}, releases


def configure_arm(scenario, additions, model=None):
    scenario = deepcopy(scenario)
    provenance = add_context(scenario, additions)
    if additions:
        scenario["provenance"]["supplemental_sources"] = provenance
    if model is not None:
        observation, = [row for row in additions if row.get("numeric_feature") == FEATURE]
        forecast = scenario["information_forecast"]
        # The expanded fit uses the same rows as the frozen three-feature fit.
        frozen = forecast["model"]
        expanded = model.snapshot()
        if (len(expanded["mean"]) != len(frozen["mean"]) + 1
                or any(abs(x-y) > 1e-12 for x, y in zip(frozen["mean"], expanded["mean"]))
                or any(abs(x-y) > 1e-12 for row, extra in zip(frozen["covariance"], expanded["covariance"])
                       for x, y in zip(row, extra))):
            raise ValueError("Historical training rows disagreed with the frozen model")
        forecast["model"] = expanded
        forecast["observations"][observation["source_id"]] = {
            "feature": FEATURE, "value": observation["value"], "published_at": observation["published_at"],
        }
    return scenario


def evidence_usage(run, ids):
    frames = run["frames"]
    result = {}
    for key in ids:
        result[key] = {
            actor: {"observed": item["observed"], "attended": item["attended"]}
            for actor, state in frames[-1]["actors"].items() for item in state["memory"] if item["source"] == key
        }
    return result


def summarize(rows, pairs):
    return {
        "events": len(rows), "verified_runs": len(rows) * len(ARMS) * pairs,
        "mean_brier": {arm: fmean(row["brier"][arm] for row in rows) for arm in ARMS},
        "paired_vs_original": {
            arm: {
                "mean_brier_gain": fmean(row["brier"]["original"] - row["brier"][arm] for row in rows),
                "wins": sum(row["brier"][arm] < row["brier"]["original"] - 1e-12 for row in rows),
                "losses": sum(row["brier"][arm] > row["brier"]["original"] + 1e-12 for row in rows),
                "forecast_changes": sum(abs(row["probability_yes"][arm] - row["probability_yes"]["original"]) > 1e-12
                                        for row in rows),
                "events_reporter_read_new_sources": sum(any(row["arms"][arm]["first_seed_usage"][source]
                    .get("reporter", {}).get("attended") is not None
                    for source in row["added_sources"]) for row in rows),
            } for arm in ARMS[1:]
        },
    }


async def benchmark(args):
    events_path = MACRO / "events.json"
    outcomes_path = MACRO / "comparisons.json"
    events = json.loads(events_path.read_bytes())["events"]
    outcomes = {row["event_id"]: row["outcome"] for row in json.loads(outcomes_path.read_bytes())["events"]}
    additions = json.loads(args.sources.read_bytes())
    expanded, training_rows, vintages = fit_added_feature(args.vintages)
    if len(events) != 24 or {event["event_id"] for event in events} != additions.keys() or outcomes.keys() != additions.keys():
        raise ValueError("Require added sources for all frozen events")
    if any(len(rows) != 2 for rows in additions.values()):
        raise ValueError("Expected exactly two supplemental sources per event")
    rows = []
    for frozen, family, month in compile_cohort(events, MEASUREMENTS, calibrations(TRAINING, PCE_HISTORY)):
        key = frozen["forecast"]["event_id"]
        sources = additions[key]
        source_ids = [source["source_id"] for source in sources]
        cutoff = utc_time(frozen["forecast"]["source_cutoff_at"])
        latest = next(row for row in reversed(vintages) if utc_time(row["published_at"]) < cutoff)
        observation, = [source for source in sources if source.get("numeric_feature") == FEATURE]
        if any(observation[field] != latest[field] for field in ("published_at", "value", "url")):
            raise ValueError(f"Industrial production does not match the latest eligible archived vintage for {key}")
        seeds = await matched_seeds(frozen, args.pairs, args.platform)
        settings = (configure_arm(frozen, []), configure_arm(frozen, sources),
                    configure_arm(frozen, sources, expanded[family]))
        scores, arms = {}, {}
        for arm, scenario in zip(ARMS, settings, strict=True):
            generate_personas(scenario, args.seed)
            checkpoint, runs = await run_arm(scenario, seeds, args.platform, export=True)
            scores[arm] = fmean(run["probability_yes"] for run in runs)
            arms[arm] = {
                "checkpoint_sha256": checkpoint,
                "first_seed_usage": evidence_usage(runs[0], source_ids),
                "runs": [{key: value for key, value in run.items() if key != "frames"} for run in runs],
            }
        rows.append({"event_id": key, "family": family, "reference_month": month, "outcome": outcomes[key],
                     "cutoff": frozen["forecast"]["source_cutoff_at"], "added_sources": source_ids,
                     "probability_yes": scores,
                     "brier": {arm: binary_brier(value, outcomes[key]) for arm, value in scores.items()},
                     "arms": arms})
        print(f"{key}: verified {len(ARMS) * len(seeds)} matched runs", file=sys.stderr, flush=True)

    metrics = {"all": summarize(rows, args.pairs),
               **{family: summarize([row for row in rows if row["family"] == family], args.pairs)
                  for family in FAMILY_FEATURES}}
    metrics["all"]["paired_month_bootstrap_95_interval"] = {
        arm: _cluster_interval([{"reference_month": row["reference_month"],
                                 "brier_gain": row["brier"]["original"] - row["brier"][arm]} for row in rows])
        for arm in ARMS[1:]
    }
    write_json(args.output, {
        "design": {"platform": args.platform, "pairs_per_event": args.pairs, "persona_seed": args.seed,
                   "scored_predictor": FEATURE, "training_rows": training_rows,
                   "supplemental_sources_sha256": sha256_file(args.sources),
                   "vintage_series_sha256": sha256_file(args.vintages),
                   "frozen_events_sha256": sha256_file(events_path), "settlements_sha256": sha256_file(outcomes_path),
                   "timing": "strictly before original event cutoff; training uses latest release before target release day"},
        "metrics": metrics, "events": rows,
    })
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "sources.json")
    parser.add_argument("--vintages", type=Path, default=ROOT / "industrial-production-vintages.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--platform", choices=("memory", "oasis"), default="memory")
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1306)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = asyncio.run(benchmark(args))
    print(json.dumps(result, indent=2))
