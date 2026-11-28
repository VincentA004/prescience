"""Compare information-gain attention on one or all frozen Kalshi macro contracts."""

import argparse
import asyncio
import csv
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from random import Random
from statistics import fmean

from app.prescience.forecast_report import binary_brier
from app.prescience.information_forecast import JointReleaseModel
from app.prescience.macro_forecast import market_evidence, previous_month
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import compile_attention_scenario, run_attention, score_attention

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
MACRO = FIXTURES / "macro_ensemble_validation"
WORLD = FIXTURES / "world_simulation"
JUNE_EVENT_ID = "KXPCECORE-26JUN-T0.2"
TRAINING_END = date(2025, 12, 31)
FAMILY_FEATURES = {
    "core_pce": ("core_cpi", "core_ppi", "prior_core_pce"),
    "headline_cpi": ("prior_headline_cpi", "prior_core_ppi", "prior_unemployment"),
    "unemployment": ("prior_unemployment", "prior_headline_cpi", "prior_core_ppi"),
}
SERIES = {
    "core_pce": ("PCEPILFE", "bea-core-pce", "BEA", "core PCE monthly change"),
    "headline_cpi": ("CPIAUCSL", "bls-headline_cpi", "BLS", "headline CPI monthly change"),
    "core_cpi": ("CPILFESL", "bls-core_cpi", "BLS", "core CPI monthly change"),
    "core_ppi": ("WPSFD49116", "bls-ppi", "BLS", "PPI monthly change excluding food, energy and trade services"),
    "unemployment": ("UNRATE", "bls-unemployment", "BLS", "unemployment rate"),
}
TRAINING = MACRO / "attention-training.csv"
MEASUREMENTS = MACRO / "attention-evidence.csv"
PCE_HISTORY = WORLD / "june-core-pce-first-releases.csv"


def _fit_core_pce(path, target_month):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    months = [date.fromisoformat(row["reference_month"]) for row in rows]
    for month, row in zip(months, rows, strict=True):
        target = date.fromisoformat(row["pce_released_on"])
        if not month < target < target_month or any(
            date.fromisoformat(row[column]) >= target
            for column in ("cpi_released_on", "ppi_released_on", "prior_pce_released_on")
        ):
            raise ValueError("Calibration must use earlier targets and predictors released before their targets")
    if months != sorted(set(months)):
        raise ValueError("Expected one ordered calibration row per reference month")
    features = FAMILY_FEATURES["core_pce"]
    model = JointReleaseModel.fit(features, [[float(row[name]) for name in ("core_pce", *features)] for row in rows])
    return model, {
        "matched_months": len(rows), "first_month": months[0].isoformat(), "last_month": months[-1].isoformat(),
        "last_target_release": max(row["pce_released_on"] for row in rows), "dataset_sha256": sha256_file(path),
        "series": {"core_pce": "PCEPILFE", "core_cpi": "CPILFESL", "core_ppi": "WPSFD49116"},
    }


def calibrations(training, pce_history, *, pce_cutoff=date(2026, 1, 1)):
    pce = _fit_core_pce(pce_history, pce_cutoff)
    by_family = defaultdict(list)
    with training.open(newline="") as stream:
        for row in csv.DictReader(stream):
            by_family[row["family"]].append(row)
    if by_family.keys() != {"headline_cpi", "unemployment"}:
        raise ValueError("Expected training data for headline CPI and unemployment")
    result = {"core_pce": pce}
    for family, rows in by_family.items():
        months = [date.fromisoformat(row["reference_month"]) for row in rows]
        for month, row in zip(months, rows, strict=True):
            released = date.fromisoformat(row["target_released_on"])
            predictors = [date.fromisoformat(row[f"{key}_released_on"]) for key in ("anchor", "first", "second")]
            if not month < released <= TRAINING_END or any(published >= released for published in predictors):
                raise ValueError("Training targets and their predictors must be available at the stated vintages")
        if months != sorted(set(months)):
            raise ValueError("Expected unique training months in order")
        features = FAMILY_FEATURES[family]
        model = JointReleaseModel.fit(features, [
            [float(row[key]) for key in ("target", "anchor", "first", "second")] for row in rows
        ])
        result[family] = model, {
            "matched_months": len(rows), "first_month": str(months[0]), "last_month": str(months[-1]),
            "last_target_release": max(row["target_released_on"] for row in rows),
            "dataset_sha256": sha256_file(training),
        }
    return result


def compile_cohort(events, measurements, models):
    grouped = defaultdict(dict)
    with measurements.open(newline="") as stream:
        for row in csv.DictReader(stream):
            event_id, feature = row["event_id"], row["feature"]
            if feature in grouped[event_id]:
                raise ValueError("Duplicate candidate measurement")
            grouped[event_id][feature] = row
    if grouped.keys() != {event["event_id"] for event in events}:
        raise ValueError("Candidate measurements must cover the exact frozen cohort")
    for event in events:
        anchor = market_evidence(event)
        if anchor is None:
            raise ValueError(f"Unrecognized frozen benchmark event {event['event_id']}")
        model, training = models[anchor.family]
        anchor_feature, *features = FAMILY_FEATURES[anchor.family]
        rows = grouped[event["event_id"]]
        if rows.keys() != set(features) or model.features != FAMILY_FEATURES[anchor.family]:
            raise ValueError("Forecast features must match the frozen selection rules")
        candidates = []
        for feature, author in zip(features, ("researcher", "analyst"), strict=True):
            row = rows[feature]
            base = feature.removeprefix("prior_")
            month = previous_month(anchor.month) if base != feature else anchor.month
            published = date.fromisoformat(row["published_on"])
            cutoff = date.fromisoformat(event["source_cutoff_at"][:10])
            if row["reference_month"] != str(month) or not month < published < cutoff:
                raise ValueError(f"Unexpected vintage for {event['event_id']}/{feature}")
            _, slug, publisher, label = SERIES[base]
            value = float(row["value"])
            candidates.append({
                "source_id": f"{slug}-{month:%Y-%m}", "author": author,
                "feature": feature, "value": value, "published_at": f"{published}T12:30:00Z",
                "publisher": publisher, "post": f"{month:%B %Y} {label} was {value:.1f}%.",
            })
        scenario = compile_attention_scenario(event, anchor, anchor_feature, model, training, candidates)
        scenario["provenance"]["candidate_series"] = {
            row["source_id"]: SERIES[row["feature"].removeprefix("prior_")][0] for row in candidates
        }
        yield scenario, anchor.family, str(anchor.month)


def _cluster_interval(rows):
    months = defaultdict(list)
    for row in rows:
        months[row["reference_month"]].append(row["brier_gain"])
    blocks = tuple(tuple(values) for values in months.values())
    rng = Random(1904)
    draws = sorted(fmean(value for _ in blocks for value in rng.choice(blocks)) for _ in range(10_000))
    return [draws[249], draws[9749]]


def summarize(rows):
    variants = ("archived_engine", "joint_anchor_only", "current_attention", "information_gain")
    quoted = [row for row in rows if "kalshi_midpoint" in row["brier"]]
    return {
        "events": len(rows), "jobs_verified": sum(row["jobs_verified"] for row in rows),
        "attention_choices_changed": sum(row["attention_changed"] for row in rows),
        "brier_wins": sum(row["brier_gain"] > 1e-12 for row in rows),
        "brier_losses": sum(row["brier_gain"] < -1e-12 for row in rows),
        "brier_ties": sum(abs(row["brier_gain"]) <= 1e-12 for row in rows),
        "mean_brier": {name: fmean(row["brier"][name] for row in rows) for name in variants},
        "mean_brier_gain_over_current_attention": fmean(row["brier_gain"] for row in rows),
        "mean_log_loss": {name: fmean(row["scores"][name]["log_loss"] for row in rows)
                          for name in ("current_attention", "information_gain")},
        "quoted_events": len(quoted),
        "quoted_mean_brier": {name: fmean(row["brier"][name] for row in quoted)
                              for name in (*variants, "kalshi_midpoint")} if quoted else {},
    }


async def benchmark(args):
    events_path, outcomes_path = MACRO / "events.json", MACRO / "comparisons.json"
    events = json.loads(events_path.read_bytes())["events"]
    if len(events) != 24 or len({event["event_id"] for event in events}) != 24:
        raise ValueError("Expected the complete frozen 24-contract macro validation set")
    selected_id = getattr(args, "event", None)
    history = getattr(args, "history", None)
    pce_cutoff = date(2026, 1, 1)
    if selected_id:
        selected = next((event for event in events if event["event_id"] == selected_id), None)
        if selected is None:
            raise ValueError(f"Unknown frozen contract {selected_id}")
        if history is not None and (anchor := market_evidence(selected)) and anchor.family == "core_pce":
            pce_cutoff = anchor.month
    models = calibrations(TRAINING, history or PCE_HISTORY, pce_cutoff=pce_cutoff)
    cohort = list(compile_cohort(events, MEASUREMENTS, models))
    if selected_id:
        scenario, = [scenario for scenario, _, _ in cohort if scenario["forecast"]["event_id"] == selected_id]
        forecast = await run_attention(scenario, args.output, platform=args.platform, pairs=args.pairs,
                                       workers=args.workers)
        settlement, = [row for row in json.loads(outcomes_path.read_bytes())["events"]
                       if row["event_id"] == selected_id]
        report = score_attention(forecast, settlement)
        write_json(args.output / "comparison.json", report)
        return report

    args.output.mkdir(parents=True, exist_ok=False)
    forecasts = []
    for scenario, family, month in cohort:
        event_id = scenario["forecast"]["event_id"]
        forecast = await run_attention(scenario, args.output / event_id,
                                       platform=args.platform, pairs=args.pairs, workers=args.workers)
        forecasts.append({**forecast, "family": family, "reference_month": month})
        print(f"{event_id} verified {forecast['jobs_verified']} futures", file=sys.stderr, flush=True)
    design = {
        "timing": "retrospective_replay", "platform": args.platform, "pairs_per_event": args.pairs,
        "events_sha256": sha256_file(events_path), "measurements_sha256": sha256_file(MEASUREMENTS),
        "calibrations": {family: training for family, (_, training) in models.items()},
        "features": FAMILY_FEATURES,
        "control": "Equal engagement scores for both candidate reports; current policy breaks ties by source ID.",
    }
    write_json(args.output / "forecasts.json", {"design": design, "events": forecasts})
    settlements = {row["event_id"]: row for row in json.loads(outcomes_path.read_bytes())["events"]}
    if settlements.keys() != {row["event_id"] for row in forecasts}:
        raise ValueError("Settlements must match the frozen forecasts")
    scored = []
    for forecast in forecasts:
        settlement = settlements[forecast["event_id"]]
        row = score_attention(forecast, settlement)
        outcome = row["outcome"]
        brier = {name: score["brier"] for name, score in row["scores"].items()}
        brier["archived_engine"] = binary_brier(row["archived_cpi_only_probability_yes"], outcome)
        brier["joint_anchor_only"] = binary_brier(row["shared_probability_yes_at_fork"], outcome)
        if quote := settlement["quote"]:
            brier["kalshi_midpoint"] = binary_brier((quote["bid"] + quote["ask"]) / 2, outcome)
        attention_changed = (row["arms"]["current_attention"]["decision"]["chosen_source_ids"]
                             != row["arms"]["information_gain"]["decision"]["chosen_source_ids"])
        scored.append({**row, "brier": brier, "attention_changed": attention_changed,
                       "brier_gain": brier["current_attention"] - brier["information_gain"]})
    metrics = {"all": summarize(scored), **{
        family: summarize([row for row in scored if row["family"] == family]) for family in FAMILY_FEATURES
    }}
    metrics["all"]["paired_month_bootstrap_95_interval"] = _cluster_interval(scored)
    report = {"design": {**design, "settlements_sha256": sha256_file(outcomes_path)}, "metrics": metrics, "events": scored}
    write_json(args.output / "comparison.json", report)
    return report


def main(default_event=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event", default=default_event, help="One frozen contract ID. The default is the full cohort.")
    parser.add_argument("--history", type=Path, help="Override the bundled core PCE first-release training data.")
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--platform", choices=("oasis", "memory"), default="oasis")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = asyncio.run(benchmark(args))
    print(json.dumps(result["metrics"] if args.event is None else result, indent=2))


if __name__ == "__main__":
    main()
