"""Run, fork, and audit a Prescience world using the OASIS social platform."""

import argparse
import asyncio
import json
import sys
from collections import Counter
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import ollama
from app.prescience.forecast_report import binary_brier, read_resolution
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.round_journal import RoundJournal, fingerprint, read_journal
from app.prescience.world_oasis import WorldOasis
from app.prescience.world_policy import OllamaWorldPolicy
from app.prescience.world_simulation import WorldSimulation
from scripts.run_tribe_clips import write_json

JOURNAL = "world_rounds"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def checkpoint(path: Path, tick: int) -> dict:
    initial, rounds = read_journal(path / JOURNAL)
    if initial["payload"]["actors"]["simulation"]["world"]["tick"] == tick:
        return initial
    for wrapper in rounds:
        if wrapper["payload"]["round"] == tick:
            return wrapper
    raise ValueError(f"Run has no committed checkpoint at tick {tick}")


def decisions(rounds):
    for row in rounds:
        yield from row["payload"]["events"][0]["transition"]["actions"]


async def run(args) -> dict:
    parent = None
    intervention = None
    prior_choices = {}
    if args.command == "run":
        simulation = WorldSimulation.from_scenario(json.loads(args.scenario.read_bytes()))
        platform_name = args.platform
        policy_name = args.policy
    else:
        wrapper = checkpoint(args.from_run, args.at)
        parent_start, parent_rounds = read_journal(args.from_run / JOURNAL)
        parent_run = parent_start["payload"]["actors"]["run"]
        platform_name = parent_run["platform"]
        policy_name = parent_run["policy"]
        if policy_name == "ollama":
            prior_choices = {row["context_sha256"]: row for row in decisions(parent_rounds)}
        simulation = WorldSimulation.from_snapshot(wrapper["payload"]["actors"]["simulation"])
        parent = {"checkpoint_sha256": wrapper["sha256"], "tick": args.at}
        if args.intervene:
            tick = args.intervention_tick if args.intervention_tick is not None else args.at + 1
            if tick > args.through:
                raise ValueError("The intervention tick must be inside the run")
            event = simulation.intervene(args.intervene, tuple(args.audience), tick)
            intervention = {"event_id": event.event_id, "source_id": event.source_id,
                            "tick": tick, "audience": list(event.audience)}
        elif args.audience or args.intervention_tick is not None:
            raise ValueError("An intervention audience or tick requires a source")
    if args.through <= simulation.world.tick or simulation.world.outcome is not None:
        raise ValueError("Run through a tick after the starting checkpoint of an unsettled world")
    started_at = now_utc()
    cutoff = simulation.scenario["forecast"].get("source_cutoff_at")
    if simulation.forecaster is not None and cutoff and utc_time(cutoff) > utc_time(started_at):
        raise ValueError("The event forecast evidence cutoff is in the future")
    model_digest = await asyncio.to_thread(ollama.verify_local_model) if policy_name == "ollama" else None
    if parent is not None and model_digest != parent_run["model_digest"]:
        raise ValueError("The installed model differs from the parent run")
    settings = {
        "platform": platform_name, "policy": policy_name, "started_at": started_at, "parent": parent,
        "intervention": intervention, "model_name": ollama.MODEL if model_digest else None,
        "model_digest": model_digest,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    journal = RoundJournal(args.output / JOURNAL, {"simulation": simulation.snapshot(), "run": settings})
    async with AsyncExitStack() as stack:
        platform = None
        if platform_name == "oasis":
            platform = await stack.enter_async_context(WorldOasis(args.output / "oasis.db", simulation.platform_actors))
            await simulation.replay_platform(platform)
        choose = None
        if policy_name == "ollama":
            client = await stack.enter_async_context(ollama.ballot_client())
            choose = OllamaWorldPolicy(client, simulation.world.seed, prior_choices)
        while simulation.world.tick < args.through and simulation.world.outcome is None:
            transition = await simulation.step(platform, choose)
            journal.append(transition["tick"], [{"actor_id": "world", "transition": transition}],
                           {"simulation": simulation.snapshot(), "committed_at": now_utc()})
        if model_digest and await asyncio.to_thread(ollama.verify_local_model) != model_digest:
            raise ValueError("The installed model changed during this run")
    initial, rounds = read_journal(args.output / JOURNAL)
    report = summarize(initial, rounds)
    write_json(args.output / "report.json", report)
    return {key: value for key, value in report.items() if key != "actors"}


def summarize(initial: dict, rounds: list[dict]) -> dict:
    if not rounds:
        raise ValueError("No ticks have been committed")
    initial_data = initial["payload"]["actors"]
    final_data = rounds[-1]["payload"]["actors"]
    simulation = WorldSimulation.from_snapshot(final_data["simulation"])
    deadline = simulation.scenario["forecast"].get("forecast_deadline_at")
    committed_at = final_data["committed_at"]
    model_actions = list(decisions(rounds)) if initial_data["run"]["policy"] == "ollama" else []
    return {
        **simulation.report(), **initial_data["run"], "committed_at": committed_at,
        "committed_before_deadline": utc_time(committed_at) < utc_time(deadline) if deadline and committed_at else None,
        "journal_sha256": rounds[-1]["sha256"],
        "platform_operations": dict(Counter(op["method"] for op in simulation.platform_operations)),
        "policy_calls": sum(not row["reused"] for row in model_actions),
        "policy_reuses": sum(row["reused"] for row in model_actions),
    }


def load_run(path: Path) -> dict:
    initial, rounds = read_journal(path / JOURNAL)
    report = summarize(initial, rounds)
    saved = json.loads((path / "report.json").read_bytes())
    if report["policy_reuses"] == 0:
        # Reports created before reuse tracking omitted the empty counter.
        saved.setdefault("policy_reuses", 0)
    if fingerprint(report) != fingerprint(saved):
        raise ValueError(f"Run report disagrees with the committed world at {path}")
    return report


async def audit(path: Path) -> dict:
    report = load_run(path)
    initial, rounds = read_journal(path / JOURNAL)
    simulation = WorldSimulation.from_snapshot(initial["payload"]["actors"]["simulation"])
    actions = 0
    bank_actions = 0
    for wrapper in rounds:
        data = wrapper["payload"]
        expected = data["events"][0]["transition"]
        actions += len(expected["actions"])
        if "bank" in expected:
            bank_actions += len(expected["bank"]["decisions"])
        choices = {row["actor_id"]: row for row in expected["actions"]}

        async def recorded_choice(context):
            row = choices[context["actor_id"]]
            if (row["offered_source"] != context["offered_source"]["id"]
                    or row["context_sha256"] != fingerprint(context)):
                raise ValueError("Recorded policy saw different evidence")
            return row

        choose = recorded_choice if report["policy"] == "ollama" else None
        actual = await simulation.step(choose=choose)
        if (fingerprint(actual) != fingerprint(expected)
                or fingerprint(simulation.snapshot()) != fingerprint(data["actors"]["simulation"])):
            raise ValueError(f"Replay diverged at tick {data['round']}")
    result = {"status": "verified", "ticks_replayed": len(rounds), "decisions_replayed": actions,
              "journal_sha256": report["journal_sha256"]}
    if "bank" in report:
        result["bank_decisions_replayed"] = bank_actions
    return result


def _reach(report, source_id, attended_only=False):
    return [
        actor for actor, snapshot in sorted(report["actors"].items())
        if any(row["evidence"]["id"] == source_id and (row["attended_tick"] is not None or not attended_only)
               for row in snapshot["memory"])
    ]


def compare(baseline_path: Path, branch_path: Path) -> dict:
    baseline, branch = load_run(baseline_path), load_run(branch_path)
    parent, intervention = branch["parent"], branch["intervention"]
    if parent is None or intervention is None:
        raise ValueError("Comparison needs a branch with an intervention")
    ancestor = checkpoint(baseline_path, parent["tick"])
    if (ancestor["sha256"] != parent["checkpoint_sha256"] or
            any(baseline[key] != branch[key] for key in
                ("scenario_sha256", "through_tick", "platform", "policy", "model_digest"))):
        raise ValueError("Branches must share a checkpoint, world, horizon, and policy")
    # Check that the branch starts with the shared state plus the declared intervention.
    simulation = WorldSimulation.from_snapshot(ancestor["payload"]["actors"]["simulation"])
    event = simulation.intervene(intervention["source_id"], tuple(intervention["audience"]), intervention["tick"])
    branch_start, _ = read_journal(branch_path / JOURNAL)
    if (event.event_id != intervention["event_id"] or
            fingerprint(simulation.snapshot()) != fingerprint(branch_start["payload"]["actors"]["simulation"])):
        raise ValueError("Branch has changes outside its declared intervention")
    source_id = intervention["source_id"]
    actor_results = {}
    groups = {}
    for actor in sorted(baseline["actors"]):
        before = baseline["actors"][actor]["probability_yes"]
        after = branch["actors"][actor]["probability_yes"]
        actor_results[actor] = {"baseline": before, "intervention": after, "change": after - before}
        groups.setdefault(simulation.world.groups[actor], []).append(actor)
    results = {
        "event_id": baseline["forecast"]["event_id"], "common_checkpoint": parent,
        "through_tick": branch["through_tick"], "intervention": intervention,
        "baseline_probability_yes": baseline["probability_yes"],
        "intervention_probability_yes": branch["probability_yes"],
        "change": branch["probability_yes"] - baseline["probability_yes"],
        "reach": {label: {"observed": _reach(report, source_id), "attended": _reach(report, source_id, True)}
                  for label, report in (("baseline", baseline), ("intervention", branch))},
        "groups": {group: {key: fmean(actor_results[actor][key] for actor in members)
                           for key in ("baseline", "intervention", "change")} for group, members in groups.items()},
        "actors": actor_results,
    }
    if "event_forecast" in baseline:
        before, after = (report["population_probability_yes"] for report in (baseline, branch))
        results["population"] = {"baseline": before, "intervention": after, "change": after - before}
        results["direct_probability_yes"] = {
            "baseline": baseline["event_forecast"]["direct_probability_yes"],
            "intervention": branch["event_forecast"]["direct_probability_yes"],
        }
    if "bank" in baseline:
        results["bank"] = {name: {**report["bank"], "outcome": report["world_outcome"]}
                           for name, report in (("baseline", baseline), ("intervention", branch))}
    return results


def score(run_path: Path, outcome_path: Path) -> dict:
    report = load_run(run_path)
    forecast = report["forecast"]
    resolution = read_resolution(outcome_path, question=forecast["question"], settlement_rule=forecast["settlement_rule"])
    probability = report["probability_yes"]
    outcome = resolution["outcome"]
    scores = {"event_id": forecast["event_id"], "probability_yes": probability, "resolution": resolution,
              "committed_before_deadline": report["committed_before_deadline"],
              "brier_score": binary_brier(probability, outcome) if outcome is not None else None}
    if "event_forecast" in report:
        event = report["event_forecast"]
        probabilities = {"prior": report["starting_probability_yes"], "direct": event["direct_probability_yes"],
                         "population": report["population_probability_yes"],
                         "fixed_weights": event["fixed_weight_probability_yes"]}
        scores["comparators"] = {key: {"probability_yes": estimate,
                                      "brier_score": binary_brier(estimate, outcome) if outcome is not None else None}
                                 for key, estimate in probabilities.items()}
    return scores


def skill_record(run_path: Path, outcome_path: Path) -> dict:
    report = load_run(run_path)
    scored = score(run_path, outcome_path)
    if (scored["resolution"]["status"] != "resolved" or report["committed_before_deadline"] is not True
            or report["parent"] is not None or "event_forecast" not in report):
        raise ValueError("Skill records need a resolved, original event forecast saved before its deadline")
    record = json.loads(outcome_path.read_bytes())
    if record["event_id"] != scored["event_id"]:
        raise ValueError("The outcome refers to a different event ID")
    available_at = record["available_at"]
    if utc_time(available_at) <= utc_time(report["committed_at"]):
        raise ValueError("The outcome must have become available after the forecast was committed")
    if utc_time(available_at) > utc_time(now_utc()):
        raise ValueError("The outcome is not yet available for skill feedback")
    estimate = report["event_forecast"]
    return {"event_id": scored["event_id"], "scope": estimate["scope"], "forecast_at": report["committed_at"],
            "available_at": available_at, "outcome": scored["resolution"]["outcome"],
            "direct_probability_yes": estimate["direct_probability_yes"],
            "strategy_probabilities_yes": estimate["strategy_probabilities_yes"],
            "journal_sha256": report["journal_sha256"]}


def trace(path: Path, actor: str) -> dict:
    report = load_run(path)
    if actor not in report["actors"]:
        raise ValueError(f"No actor named {actor!r}")
    _, rounds = read_journal(path / JOURNAL)
    ticks = []
    for row in rounds:
        transition = row["payload"]["events"][0]["transition"]
        if actor in transition["actors"]:
            record = {**transition["actors"][actor],
                      "social_actions": [action for action in transition["actions"] if action["actor_id"] == actor]}
            forecast = transition.get("event_forecast", {})
            if forecast.get("forecaster_actor_id") == actor:
                record["event_forecast"] = forecast
            if "bank" in transition:
                record["bank_decisions"] = [row for row in transition["bank"]["decisions"] if row["actor_id"] == actor]
                record["withdrawals"] = [row for row in transition["bank"]["cleared"] if row["actor_id"] == actor]
            ticks.append(record)
    return {"actor_id": actor, "parent": report["parent"], "ticks": ticks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fresh = commands.add_parser("run", help="Start a world from a scenario")
    fresh.add_argument("--scenario", type=Path, required=True)
    fresh.add_argument("--platform", choices=["oasis", "memory"], default="oasis")
    fresh.add_argument("--policy", choices=["state", "ollama"], default="state")
    fork = commands.add_parser("branch", help="Restore a checkpoint, optionally adding a targeted release")
    fork.add_argument("--from-run", type=Path, required=True)
    fork.add_argument("--at", type=int, required=True)
    fork.add_argument("--intervene")
    fork.add_argument("--audience", nargs="+", default=[])
    fork.add_argument("--intervention-tick", type=int)
    for command in (fresh, fork):
        command.add_argument("--through", type=int, required=True)
        command.add_argument("--output", type=Path, required=True)
    comparison = commands.add_parser("compare", help="Measure an intervention against its baseline")
    comparison.add_argument("--baseline", type=Path, required=True)
    comparison.add_argument("--branch", type=Path, required=True)
    comparison.add_argument("--output", type=Path)
    verifier = commands.add_parser("audit", help="Replay each committed transition offline")
    verifier.add_argument("--run", type=Path, required=True)
    inspector = commands.add_parser("trace", help="Explain one actor's evidence, decisions, and belief revisions")
    inspector.add_argument("--run", type=Path, required=True)
    inspector.add_argument("--actor", required=True)
    scorer = commands.add_parser("score", help="Score a saved forecast against a separate outcome")
    record = commands.add_parser("skill-record", help="Create a skill record for a future run")
    for command in (scorer, record):
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--outcome", type=Path, required=True)
    args = parser.parse_args()
    if args.command in ("run", "branch"):
        result = asyncio.run(run(args))
    elif args.command == "compare":
        result = compare(args.baseline, args.branch)
        if args.output:
            write_json(args.output, result)
    elif args.command == "audit":
        result = asyncio.run(audit(args.run))
    elif args.command == "trace":
        result = trace(args.run, args.actor)
    elif args.command == "skill-record":
        result = skill_record(args.run, args.outcome)
    else:
        result = score(args.run, args.outcome)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
