"""Diagnose a forecast-guided attention policy against saved matched OASIS worlds."""

import argparse
import asyncio
import json
import sys
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.forecast_report import binary_brier
from app.prescience.world_simulation import WorldSimulation
from scripts.run_tribe_clips import write_json
from scripts.run_world_simulation import audit, checkpoint, load_run, run


def novel_attention(simulation):
    report = simulation.report()
    config = simulation.scenario["event_forecast"]
    covered = set(report["event_forecast"]["covered_groups"])
    return sum(
        row["attended_tick"] is not None and row["evidence"]["probability_yes"] is not None
        and row["evidence"]["confidence"] > 0 and config["source_groups"][row["evidence"]["id"]] not in covered
        for actor in report["actors"].values() for row in actor["memory"]
    )


async def evaluate(archive: Path, output: Path) -> dict:
    rows = json.loads((archive / "report.json").read_bytes())["events"]
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for row in rows:
        event_id = row["event_id"]
        saved = archive / event_id / "world"
        proof = await audit(saved)
        baseline = load_run(saved)
        if proof["journal_sha256"] != row["verified_journal"] or baseline["probability_yes"] != row["probability_yes"]["adaptive"]:
            raise ValueError(f"Cohort report and audited world disagree for {event_id}")
        through = baseline["through_tick"]
        original = WorldSimulation.from_snapshot(checkpoint(saved, through)["payload"]["actors"]["simulation"])
        config = deepcopy(original.scenario)
        config["event_forecast"]["prioritize_novel_evidence"] = True
        event_path = output / event_id
        event_path.mkdir()
        scenario_path = event_path / "scenario.json"
        write_json(scenario_path, config)
        candidate_path = event_path / "world"
        await run(Namespace(command="run", scenario=scenario_path, output=candidate_path, through=through,
                            platform="oasis", policy="state"))
        new_proof = await audit(candidate_path)
        candidate = WorldSimulation.from_snapshot(checkpoint(candidate_path, through)["payload"]["actors"]["simulation"])
        no_relay = WorldSimulation.from_scenario({**config, "followers": {}})
        full_access = deepcopy(original.scenario)
        full_access["followers"] = {}
        for delivery in full_access["events"]:
            if delivery["kind"] == "release":
                delivery["audience"] = []
        for actor in full_access["actors"].values():
            actor["profile"]["attention_slots"] = len(full_access["evidence"])
        broadcast = WorldSimulation.from_scenario(full_access)
        for _ in range(through + 1):
            await no_relay.step()
            await broadcast.step()
        estimates = {**row["probability_yes"], "candidate": candidate.report()["probability_yes"],
                     "candidate_no_relay": no_relay.report()["probability_yes"],
                     "full_access": broadcast.report()["probability_yes"]}
        results.append({"event_id": event_id, "series": row["series"], "outcome": row["outcome"],
                        "probability_yes": estimates,
                        "brier": {name: binary_brier(p, row["outcome"]) for name, p in estimates.items()},
                        "novel_actor_source_reads": {"baseline": novel_attention(original),
                                                      "candidate": novel_attention(candidate),
                                                      "candidate_no_relay": novel_attention(no_relay),
                                                      "full_access": novel_attention(broadcast)},
                        "candidate_journal": new_proof["journal_sha256"]})

    split = {"all": results, "claims": [row for row in results if row["series"] == "KXJOBLESSCLAIMS"],
             "other": [row for row in results if row["series"] != "KXJOBLESSCLAIMS"]}
    metrics = {name: {
        "events": len(group),
        "mean_brier": {arm: fmean(row["brier"][arm] for row in group) for arm in group[0]["brier"]},
        "novel_actor_source_reads": {arm: sum(row["novel_actor_source_reads"][arm] for row in group)
                                      for arm in group[0]["novel_actor_source_reads"]},
    } for name, group in split.items() if group}
    report = {"design": "Retrospective diagnostic. Identical archived initial state, strategy history and inputs. "
                       "The candidate gives novel scored sources priority in attention and sharing while preserving "
                       "actor capacities, thresholds and the event pooling rule. The full-access control delivers "
                       "every release to every actor and gives them capacity to read it. Prospective results are separate.",
              "metrics": metrics, "events": results}
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.archive, args.output))["metrics"], indent=2))
