"""Measure a disclosure across matched synthetic liquidity worlds."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.round_journal import fingerprint
from app.prescience.world_simulation import WorldSimulation
from scripts.run_tribe_clips import write_json


async def finish(simulation):
    while simulation.world.outcome is None:
        await simulation.step()
    report = simulation.report()
    bank = report["bank"]
    if bank["liquid_reserve"] + sum(row["paid"] for row in bank["withdrawals"]) != bank["initial_reserve"]:
        raise ValueError("Synthetic run did not conserve cash")
    return {"outcome": report["world_outcome"], "liquid_reserve": bank["liquid_reserve"],
            "failed_at": bank["failed_at"], "withdrawal_requests": len(bank["withdrawals"])}


async def paired(scenario, seed, appraisal):
    config = {**scenario, "seed": seed, "bank": {**scenario["bank"], "appraisal_weight": appraisal}}
    baseline = WorldSimulation.from_scenario(config)
    intervention = scenario["demo_intervention"]
    for _ in range(intervention["tick"]):
        await baseline.step()
    snapshot = baseline.snapshot()
    branch = WorldSimulation.from_snapshot(snapshot)
    branch.intervene(intervention["source_id"], tuple(intervention["audience"]), intervention["tick"])
    return {"seed": seed, "checkpoint_sha256": fingerprint(snapshot), "baseline": await finish(baseline),
            "disclosure": await finish(branch)}


async def evaluate(scenario, first_seed, count):
    if type(count) is not int or count < 1:
        raise ValueError("The sweep needs at least one seed")
    seeds = range(first_seed, first_seed + count)
    results = {}
    for key, weight in (("appraisal", scenario["bank"]["appraisal_weight"]), ("zero_appraisal", 0.0)):
        rows = [await paired(scenario, seed, weight) for seed in seeds]
        results[key] = {
            "appraisal_weight": weight,
            "failure_frequency": {arm: fmean(row[arm]["outcome"] for row in rows)
                                  for arm in ("baseline", "disclosure")},
            "failures": {arm: sum(row[arm]["outcome"] for row in rows) for arm in ("baseline", "disclosure")},
            "failures_prevented_in_paired_fork": sum(row["baseline"]["outcome"] > row["disclosure"]["outcome"]
                                                   for row in rows),
            "failures_introduced_in_paired_fork": sum(row["baseline"]["outcome"] < row["disclosure"]["outcome"]
                                                     for row in rows),
            "pairs": rows,
        }
    return {
        "scenario_sha256": fingerprint(scenario), "seeds_per_policy": count,
        "design": "Synthetic stress test. The two branches use the same beginning and actor-specific random draws. "
                  "The frequency is conditional on the configured actors, rules, network, and noise.",
        "intervention": scenario["demo_intervention"], "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=1904)
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    scenario = json.loads(args.scenario.read_bytes())
    report = asyncio.run(evaluate(scenario, args.first_seed, args.count))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps({arm: {key: value for key, value in row.items() if key != "pairs"}
                      for arm, row in report["results"].items()}, indent=2))
