"""Backtest numerical forecasts and replay their arrival in archived OASIS worlds."""

import argparse
import asyncio
import json
import sys
from argparse import Namespace
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.forecast_report import binary_brier
from app.prescience.macro_forecast import (
    FIRST_RELEASES, MODEL_FILE, ThresholdDistribution, apply_quantitative_evidence,
    historical_cases, load_releases, market_evidence, rounded,
)
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_simulation import audit, checkpoint, load_run, run

DEVELOPMENT_START = date(2016, 1, 1)
HOLDOUT_START = date(2022, 1, 1)
INFLATION_THRESHOLDS = tuple(Decimal(i) / 10 for i in range(-1, 6))
UNEMPLOYMENT_CHANGES = tuple(Decimal(i) / 10 for i in range(-2, 3))


def thresholds(family, observed):
    if family == "unemployment":
        return tuple(rounded(observed) + step for step in UNEMPLOYMENT_CHANGES)
    return INFLATION_THRESHOLDS


def location_offset(family, observed):
    return observed if family == "unemployment" else 0.0


def backtest(family, cases):
    samples = []
    for target in cases:
        if target.month < DEVELOPMENT_START:
            continue
        past = [row for row in cases if row.published < target.published and row.month < target.month]
        decisions = thresholds(family, target.signal)
        offset = location_offset(family, target.signal)
        truth = [int(rounded(target.value + offset) > threshold) for threshold in decisions]
        scores = {}
        for name, conditioned in (("reference", False), ("conditioned", True)):
            forecast = ThresholdDistribution.fit(past, conditioned=conditioned)
            estimates = [forecast.probability(target.signal, threshold, offset=offset) for threshold in decisions]
            scores[name] = fmean(binary_brier(p, y) for p, y in zip(estimates, truth, strict=True))
        samples.append({"month": target.month.isoformat(), "released": target.published.isoformat(), "brier": scores})
    development = [row for row in samples if row["released"] < HOLDOUT_START.isoformat()]
    held_out = [row for row in samples if row["month"] >= HOLDOUT_START.isoformat()]
    training_scores = {key: fmean(row["brier"][key] for row in development) for key in samples[0]["brier"]}
    selected = min(training_scores, key=lambda key: (training_scores[key], key != "reference"))
    held_out_scores = {key: fmean(row["brier"][key] for row in held_out) for key in training_scores}
    deployment = selected if held_out_scores[selected] < held_out_scores["reference"] else "reference"
    return {"development": {"months": len(development), "brier": training_scores}, "selected": selected,
            "deployment": deployment, "held_out": {"months": len(held_out), "brier": held_out_scores}, "events": held_out}


def release_cases(releases):
    loaded = load_releases(releases)
    return {family: list(historical_cases(loaded, family)) for family in FIRST_RELEASES if family != "core_cpi"}


def release_hashes(releases):
    return {path.name: sha256_file(path) for path in sorted(releases.glob("*initial*.csv"))}


def estimate_market(event, evidence, cases, fits):
    cutoff = date.fromisoformat(event["source_cutoff_at"][:10])
    past = [row for row in cases[evidence.family] if row.published < cutoff and row.month < evidence.month]
    chosen = fits[evidence.family]["deployment"]
    distribution = ThresholdDistribution.fit(past, conditioned=chosen == "conditioned")
    return evidence.probability(distribution), evidence.receipt(model=chosen, training_releases=len(past))


def export_calibration(cases, fits, hashes):
    families = {}
    for family, rows in cases.items():
        validation = fits[family]
        model = validation["deployment"]
        families[family] = {"model": model, "held_out": validation["held_out"],
                            "last_published": max(row.published for row in rows).isoformat(),
                            "last_observation_month": max(row.month for row in rows).isoformat(),
                            "distribution": asdict(ThresholdDistribution.fit(rows, conditioned=model == "conditioned"))}
    return {"version": 1, "release_sha256": hashes, "families": families}


async def replay(archive, worlds, output, cases, fits):
    manifest = archive / "held-out.json"
    events = json.loads(manifest.read_bytes())["events"]
    comparison = json.loads((worlds / "report.json").read_bytes())
    if comparison["design"]["cohort_sha256"]["held-out"] != sha256_file(manifest):
        raise ValueError("Market events must match the archived OASIS cohort")
    existing = {row["event_id"]: row for row in comparison["events"]}
    results = []
    for event in events:
        event_id = event["event_id"]
        archived = existing[event_id]
        scores = {"stock": archived["probability_yes"]["archived_stock"],
                  "beta_zero": archived["probability_yes"]["archived_beta_zero"],
                  "previous_world": archived["probability_yes"]["adaptive"]}
        evidence = market_evidence(event)
        details = None
        if evidence is None:
            scores.update(world=scores["previous_world"], direct=archived["probability_yes"]["direct"],
                          no_relay=archived["probability_yes"]["no_relay"])
        else:
            saved = worlds / event_id / "world"
            if (await audit(saved))["journal_sha256"] != archived["verified_journal"]:
                raise ValueError(f"Archived world journal changed for {event_id}")
            estimate, details = estimate_market(event, evidence, cases, fits)
            target_dir = output / event_id
            target_dir.mkdir()
            started = load_run(saved)
            scenario = checkpoint(saved, started["through_tick"])["payload"]["actors"]["simulation"]["scenario"]
            candidate = apply_quantitative_evidence(scenario, evidence, estimate, details.copy())
            details["journals"] = {}
            for arm, current in (("world", candidate), ("no_relay", {**candidate, "followers": {}})):
                path = target_dir / f"{arm}.json"
                write_json(path, current)
                destination = target_dir / arm
                await run(Namespace(command="run", scenario=path, output=destination,
                                    through=started["through_tick"], platform="oasis", policy="state"))
                result = load_run(destination)
                details["journals"][arm] = (await audit(destination))["journal_sha256"]
                if result["event_forecast"]["direct_source_id"] != evidence.source_id:
                    raise ValueError(f"No actor attended the numerical evidence for {event_id}/{arm}")
                scores[arm] = result["probability_yes"]
            scores["direct"] = estimate
        outcome = archived["outcome"]
        results.append({"event_id": event_id, "outcome": outcome, "evidence": details, "probability_yes": scores,
                        "brier": {key: binary_brier(value, outcome) for key, value in scores.items()}})
    groups = {"all": results, "modeled": [row for row in results if row["evidence"] is not None],
              "unmodeled": [row for row in results if row["evidence"] is None]}
    return {"metrics": {key: {"events": len(rows), "mean_brier": {
        name: fmean(row["brier"][name] for row in rows) for name in rows[0]["brier"]
    }} for key, rows in groups.items() if rows}, "events": results}


async def evaluate(args):
    cases = release_cases(args.releases)
    fits = {family: backtest(family, rows) for family, rows in cases.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"design": "Train on earlier first releases only. Choose conditioning on 2016–2021 releases, then score "
                        "each 2022–2025 release at multiple thresholds as one observation. The Kalshi replay is "
                        "retrospective and uses only the frozen pre-cutoff source articles for current numbers.",
              "release_sha256": release_hashes(args.releases),
              "backtest": fits, "market": await replay(args.archive, args.worlds, args.output, cases, fits)}
    write_json(args.output / "report.json", report)
    write_json(args.output / MODEL_FILE, export_calibration(cases, fits, report["release_sha256"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("releases", "archive", "worlds", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    report = asyncio.run(evaluate(parser.parse_args()))
    print(json.dumps(report["market"]["metrics"], indent=2))
