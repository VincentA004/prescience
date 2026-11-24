"""Replay the adaptive world forecast against archived claims or human survey advice."""

import argparse
import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.forecast_report import binary_brier, read_resolution
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.world_forecast import WorldForecaster
from app.prescience.world_simulation import WorldSimulation
from scripts.evaluate_real_advice import SOURCE_HASHES, SPLIT, cases, read_questions, read_votes
from scripts.prepare_world_claims import forecast_config
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_simulation import audit, checkpoint


def prior_feedback(history, cutoff):
    return [row for row in history if utc_time(row["available_at"]) <= utc_time(cutoff)]


def feedback(event, estimate, outcome, available_at):
    return {"event_id": event["event_id"], "forecast_at": event["source_cutoff_at"], "available_at": available_at,
            "scope": estimate["scope"], "direct_probability_yes": estimate["direct_probability_yes"],
            "strategy_probabilities_yes": estimate["strategy_probabilities_yes"], "outcome": outcome}


def scored(event, estimate, population, outcome, **extra):
    forecasts = {"adaptive": estimate["probability_yes"], "fixed_weights": estimate["fixed_weight_probability_yes"],
                 "direct": estimate["direct_probability_yes"], "population": population, **extra}
    return {"event_id": event, "outcome": outcome, "probability_yes": forecasts,
            "brier": {key: binary_brier(p, outcome) for key, p in forecasts.items()},
            "evidence_groups": len(estimate["contributions"]), "strategy_skills": estimate["strategy_skills"]}


def summary(rows):
    if not rows:
        raise ValueError("No evaluation events")
    arms = rows[0]["brier"]
    means = {arm: fmean(row["brier"][arm] for row in rows) for arm in arms}
    comparisons = {}
    for arm in arms.keys() - {"adaptive"}:
        differences = [row["brier"]["adaptive"] - row["brier"][arm] for row in rows]
        wins = sum(delta < -1e-12 for delta in differences)
        losses = sum(delta > 1e-12 for delta in differences)
        comparisons[arm] = {"wins": wins, "ties": len(rows) - wins - losses, "losses": losses,
                            "delta_brier": fmean(differences)}
        if len(rows) >= 20:
            random = Random(1904)
            draws = [fmean(random.choices(differences, k=len(differences))) for _ in range(4000)]
            percentiles = quantiles(draws, n=40)
            comparisons[arm]["paired_question_bootstrap_95_interval"] = [percentiles[0], percentiles[-1]]
    return {"events": len(rows), "mean_brier": means, "adaptive_vs": dict(sorted(comparisons.items())),
            "events_with_additional_evidence": sum(row["evidence_groups"] > 0 for row in rows)}


async def claims(saved, outcomes):
    archived = json.loads((saved / "comparison.json").read_bytes())
    entries = []
    for row in archived["events"]:
        folder = saved / row["event_id"]
        receipt = json.loads((folder / "receipt.json").read_bytes())
        entries.append((receipt["event"]["source_cutoff_at"], folder, row, receipt))
    results, history = [], []
    for cutoff, folder, row, receipt in sorted(entries):
        run = folder / "baseline"
        proof = await audit(run)
        report = json.loads((run / "report.json").read_bytes())
        saved_tick = checkpoint(run, report["through_tick"])["payload"]["actors"]["simulation"]
        simulation = WorldSimulation.from_snapshot(saved_tick)
        event = simulation.scenario["forecast"]
        if event["event_id"] != row["event_id"] or cutoff != event["source_cutoff_at"]:
            raise ValueError("The archived claims receipt disagrees with its checkpoint")
        config = forecast_config(receipt["source_id"], simulation.brains, prior_feedback(history, cutoff))
        pool = WorldForecaster.from_config(config, simulation.world, event)
        estimate = pool.forecast(simulation.world, simulation.brains, starting_probability=simulation.starting_probability,
                                 forecast_tick=simulation.forecast_tick)
        if estimate["direct_probability_yes"] != receipt["probability_yes"]:
            raise ValueError("Replay disagrees with the frozen direct forecast")
        resolution = read_resolution(outcomes / f"{row['event_id']}.json",
                                     question=event["question"], settlement_rule=event["settlement_rule"])
        outcome = resolution["outcome"]
        if outcome is None or outcome != row["outcome"]:
            raise ValueError("The archived outcome disagrees with its comparison")
        result = scored(event["event_id"], estimate, simulation.probability_yes, outcome,
                        prior=simulation.starting_probability, archived_stock=row["p_yes"]["archived_stock"])
        results.append({**result, "verified_journal": proof["journal_sha256"]})
        history.append(feedback(event, estimate, outcome, receipt["event"]["settled_at"]))
    return {"design": "Chronological retrospective replay of verified OASIS journals. "
                      "Stock is an archived comparison with different priors and feeds.",
            "summary": summary(results), "events": results}


def advice_scenario(case, history):
    question, early, advisers, adviser_history = case
    baseline = fmean(vote.p_yes for vote in early)
    choices = {
        "earliest": advisers[0], "latest": advisers[-1],
        "closest-to-prior": min(advisers, key=lambda vote: abs(vote.p_yes - baseline)),
        "adviser-track-record": min(advisers, key=lambda vote: (
            (2.0 + sum(binary_brier(row["p_yes"], row["outcome"]) for row in adviser_history[vote.forecaster]))
            / (8 + len(adviser_history[vote.forecaster]))
        )),
    }
    actors = {key: {"group": "analysts", "prior_yes": baseline,
                    "profile": {"openness": 1, "default_trust": 1}} for key in choices}
    selected = {}
    for strategy, vote in choices.items():
        selected.setdefault(vote.forecaster, []).append(strategy)
    evidence, events, groups = [], [], {}
    for number, vote in enumerate(advisers):
        source = f"advice-{number}"
        if vote.forecaster not in selected:
            continue
        evidence.append({"id": source, "claim": question.key, "origin": f"survey-{number}",
                         "content": f"An archived survey forecaster submitted {vote.p_yes:.6f} Yes.",
                         "probability_yes": vote.p_yes, "available_tick": 1})
        events.append({"tick": 1, "kind": "release", "source_id": source, "audience": selected[vote.forecaster]})
        # The underlying news overlap of this advice panel is unknown.
        groups[source] = "survey-panel"
    return {"version": 1, "seed": 1904, "actors": actors, "followers": {}, "evidence": evidence, "events": events,
            "forecast": {"event_id": question.key, "question": question.text, "settlement_rule": question.settlement,
                         "source_cutoff_at": question.cutoff.isoformat() + "T00:00:00Z"},
            "event_forecast": {"scope": "gjp:day-seven", "baseline_source_id": None, "source_groups": groups,
                               "strategies": {key: key for key in choices}, "strength": 0.5, "history": history}}


async def human(source):
    if {name: sha256_file(source / name) for name in SOURCE_HASHES} != SOURCE_HASHES:
        raise ValueError("Use the pinned Good Judgment Project tables")
    questions = read_questions(source / "ifps.csv", before_days=7)
    history, test = [], []
    for case in cases(questions, *read_votes(source, questions, first_days=3)):
        question = case[0]
        cutoff = question.cutoff.isoformat() + "T00:00:00Z"
        simulation = WorldSimulation.from_scenario(advice_scenario(case, prior_feedback(history, cutoff)))
        await simulation.step()
        result = await simulation.step()
        estimate = result["event_forecast"]
        # Dates are recorded at day precision. Make the outcome eligible the following day.
        resolved = (question.closed + timedelta(days=1)).isoformat() + "T00:00:00Z"
        history.append(feedback(simulation.scenario["forecast"], estimate, question.outcome, resolved))
        if question.opened >= SPLIT:
            test.append(scored(question.key, estimate, result["population_probability_yes"], question.outcome,
                               all_advice=fmean(vote.p_yes for vote in case[2])))
    return {"design": "Exploratory chronological replay, anchored to six early human forecasts. Four predefined "
                      "proxy strategies choose later advice from the same panel. Evidence assignment is simulated. "
                      "Advice submissions were recorded independently of this simulation. Earlier closed questions "
                      "provide rolling feedback. July 2014 onward is the scoring period.",
            "summary": summary(test), "events": test}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="mode", required=True)
    archived = sub.add_parser("claims")
    archived.add_argument("--saved", type=Path, required=True)
    archived.add_argument("--outcomes", type=Path, required=True)
    advice = sub.add_parser("human")
    advice.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    result = asyncio.run(claims(args.saved, args.outcomes) if args.mode == "claims" else human(args.source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
