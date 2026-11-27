"""Generate audited OASIS forecasts from a frozen set and score them against Kalshi."""

import argparse
import asyncio
import json
import sys
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.forecast_report import binary_brier
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.macro_forecast import apply_market_forecast
from scripts.benchmark_world_validation import NETWORK, PROFILES, ROLES
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_ensemble import main as ensemble
from scripts.run_world_simulation import load_run, run

SEED = 1904
FORECAST_FIELDS = ("event_id", "question", "settlement_rule", "source_cutoff_at", "forecast_deadline_at")


def compile_scenario(event, *, starting_priors=None):
    source, = event["sources"]
    key = source["source_id"]
    if starting_priors is None:
        starting_priors = dict.fromkeys(PROFILES, 0.5)
    if starting_priors.keys() != PROFILES.keys():
        raise ValueError("Starting ballots must cover all six actor names")
    actors = {}
    for name, role in PROFILES.items():
        group, _, attention, share, openness = ROLES[role]
        actors[name] = {"group": group, "role": role, "prior_yes": starting_priors[name], "share_budget": 2,
                        "profile": {"openness": openness, "attention_slots": attention, "share_threshold": share}}
    scenario = {
        "version": 1, "seed": SEED, "actors": actors, "followers": NETWORK,
        "evidence": [{"id": key, "claim": key, "origin": source["publisher"], "content": source["post"],
                      "salience": 0.9, "available_tick": 1}],
        "events": [{"kind": "release", "tick": 1, "source_id": key, "audience": ["reporter"]}],
        "forecast": {key: event[key] for key in FORECAST_FIELDS},
        "event_forecast": {"scope": "macro-statistics", "baseline_source_id": None,
                           "source_groups": {key: key}, "strategies": {name: name for name in actors},
                           "strength": 0.5},
    }
    candidate = apply_market_forecast(scenario, event)
    if "quantitative_evidence" not in candidate.get("provenance", {}):
        raise ValueError(f"Missing calibrated pre-cutoff evidence for {event['event_id']}")
    return candidate


async def forecast(event, output, *, futures, workers, starting_priors=None):
    scenario = compile_scenario(event, starting_priors=starting_priors)
    estimate = scenario["provenance"]["quantitative_evidence"]
    output.mkdir()
    scenario_path = output / "scenario.json"
    write_json(scenario_path, scenario)
    parent = output / "parent"
    initial = await run(Namespace(command="run", scenario=scenario_path, output=parent,
                                  platform="oasis", policy="state", through=0))
    if initial["event_forecast"]["direct_source_id"] is not None:
        raise ValueError("The qualifying release reached the shared parent before the branch")
    result = await ensemble(Namespace(command="run", from_run=parent, output=output / "futures",
                                      at=0, through=3, pairs=futures, seed=SEED, platform="oasis",
                                      intervene=None, audience=[], intervention_tick=None,
                                      workers=workers, lease_seconds=10, timeout=300))
    arm = result["ensemble"]["arms"]["baseline"]
    replays = [load_run(output / "futures" / relative) for relative in result["representative_replays"].values()]
    if any(replay["event_forecast"]["direct_source_id"] != estimate["source_id"] for replay in replays):
        raise ValueError(f"Representative future never attended the qualifying release for {event['event_id']}")
    return {
        **{key: event[key] for key in ("event_id", "kalshi_series_ticker", "source_cutoff_at", "forecast_deadline_at")},
        "evidence": estimate, "ensemble_sha256": result["ensemble_sha256"],
        "jobs_verified": result["execution"]["jobs_verified"], "forecast_range": arm["range"],
        "replayed_platform_operations": replays[0]["platform_operations"],
        "probability_yes": {"ensemble": arm["probability_yes"], "source_only": estimate["probability_yes"],
                            "first_future": result["ensemble"]["members"][0]["value"],
                            "starting_prior": initial["probability_yes"]},
    }


def score(forecasts, comparisons):
    indexed = {row["event_id"]: row for row in comparisons}
    if indexed.keys() != {row["event_id"] for row in forecasts} or len(indexed) != len(comparisons):
        raise ValueError("Need exactly one settlement for each forecast")
    results = []
    for row in forecasts:
        settlement = indexed[row["event_id"]]
        outcome = settlement["outcome"]
        cutoff = utc_time(row["source_cutoff_at"])
        deadline = utc_time(row["forecast_deadline_at"])
        if (type(outcome) is not int or outcome not in (0, 1)
                or not cutoff < deadline <= utc_time(settlement["settled_at"])
                or settlement["first_released_on"] != deadline.date().isoformat()
                or cutoff != deadline.replace(hour=0, minute=0, second=0, microsecond=0)):
            raise ValueError(f"Invalid or previously released settlement for {row['event_id']}")
        predictions = row["probability_yes"].copy()
        quote = settlement["quote"]
        if quote is not None:
            end = int(cutoff.timestamp())
            if not (end - 86400 <= quote["hour_ended_at"] <= end and 0 < quote["bid"] <= quote["ask"] < 1):
                raise ValueError(f"Invalid pre-cutoff market quote for {row['event_id']}")
            predictions["kalshi_midpoint"] = (quote["bid"] + quote["ask"]) / 2
        results.append({**row, "probability_yes": predictions, "settlement": settlement,
                        "brier": {key: binary_brier(probability, outcome) for key, probability in predictions.items()}})
    return results


def metrics(rows):
    quoted = [row for row in rows if "kalshi_midpoint" in row["brier"]]
    return {"events": len(rows), "yes_outcomes": sum(row["settlement"]["outcome"] for row in rows),
            "jobs_verified": sum(row["jobs_verified"] for row in rows),
            "events_with_forecast_variation": sum(row["forecast_range"]["min"] != row["forecast_range"]["max"]
                                                   for row in rows),
            "mean_brier": {key: fmean(row["brier"][key] for row in rows)
                           for key in ("ensemble", "source_only", "first_future", "starting_prior")},
            "market_comparison": {"events": len(quoted), "mean_brier": {
                key: fmean(row["brier"][key] for row in quoted) for key in ("ensemble", "kalshi_midpoint")
            }} if quoted else None}


async def benchmark(args):
    inputs = json.loads(args.events.read_bytes())
    events = inputs["events"]
    if not events or len({row["event_id"] for row in events}) != len(events):
        raise ValueError("Need a nonempty cohort of distinct contracts")
    args.output.mkdir(parents=True, exist_ok=False)
    forecasts = []
    for event in events:
        row = await forecast(event, args.output / event["event_id"], futures=args.futures, workers=args.workers)
        forecasts.append(row)
        print(f'{row["event_id"]} verified {row["jobs_verified"]} futures', flush=True, file=sys.stderr)
    design = {"events_sha256": sha256_file(args.events), "futures_per_event": args.futures, "platform": "oasis",
              "actors": len(PROFILES), "timing": "hypothetical_replay", "excluded": inputs["excluded"],
              "starting_prior": "Every actor starts at 0.5. The first-release source arrives at tick 1.",
              "market_comparison": "Last two-sided hourly quote ending within 24 hours of the cutoff. "
                                   "Compare market and ensemble on the exact same contracts."}
    write_json(args.output / "forecasts.json", {"design": design, "events": forecasts})
    outcomes = json.loads(args.comparisons.read_bytes())
    scored = score(forecasts, outcomes["events"])
    groups = {series: [row for row in scored if row["kalshi_series_ticker"] == series]
              for series in sorted({row["kalshi_series_ticker"] for row in scored})}
    report = {"design": {**design, "comparisons_sha256": sha256_file(args.comparisons)},
              "metrics": {group: metrics(rows) for group, rows in {"all": scored, **groups}.items()}, "events": scored}
    write_json(args.output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("events", "comparisons", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--futures", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    with redirect_stdout(sys.stderr):
        result = asyncio.run(benchmark(parser.parse_args()))
    print(json.dumps(result["metrics"], indent=2))
