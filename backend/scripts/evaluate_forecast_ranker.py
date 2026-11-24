"""Evaluate semantic source ranking with matched and shuffled TRIBE features."""

import argparse
import json
import math
import sys
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.forecast_ranker import RIDGE, ForecastRanker, ScoredSource, TrainingEvent
from app.prescience.forecast_report import binary_brier
from scripts.collect_semantic_relevance import GRADE_OPTIONS, read_grades
from scripts.collect_source_forecasts import MODEL
from scripts.evaluate_source_ranking import EventCase, read_cases, read_experiment_inputs, read_features
from scripts.run_tribe_clips import sha256_file, write_json

ARMS = ("semantic", "tribe", "shuffled")


def _selection(ranked: list[ScoredSource], forecasts: dict[str, float], outcome: int) -> dict:
    winner = ranked[0].source_id
    return {"source_id": winner, "p_yes": forecasts[winner], "brier": binary_brier(forecasts[winner], outcome),
            "ranking": [asdict(row) for row in ranked]}


def score_event(ranker: ForecastRanker, case: EventCase, event: dict, grades: dict, responses: dict) -> dict:
    forecasts = {candidate.source_id: candidate.probability_yes for candidate in case.candidates}
    grade_values = {source: grades[source]["relevance"] for source in forecasts}
    source_ids = tuple(forecasts)
    if len(source_ids) != 4:
        raise ValueError("The frozen ranking comparison expects four sources per event")
    arms = {
        "semantic": _selection(ranker.rank(grade_values, responses, use_tribe=False), forecasts, case.outcome),
        "tribe": _selection(ranker.rank(grade_values, responses, use_tribe=True), forecasts, case.outcome),
    }
    shuffles = [
        _selection(ranker.rank(grade_values, responses, use_tribe=True, readout_order=order), forecasts, case.outcome)
        for order in permutations(source_ids)
        if all(a != b for a, b in zip(source_ids, order, strict=True))
    ]
    arms["shuffled"] = {"mean_brier": fmean(row["brier"] for row in shuffles), "permutations": len(shuffles),
                        "example": shuffles[0], "brier_by_permutation": [row["brier"] for row in shuffles]}
    lexical_winner = max(case.candidates, key=lambda candidate: candidate.relevance)
    runner_scores = {
        "question": event["question"], "settlement_rule": event["settlement_rule"],
        "source_sha256": {source["source_id"]: source["sha256"] for source in event["sources"]},
        "scores": {row["source_id"]: {key: row[key] for key in ("grade", "semantic_score", "tribe_adjustment")}
                   for row in arms["tribe"]["ranking"]},
    }
    return {
        "event_id": case.event_id, "question": event["question"], "settlement_rule": event["settlement_rule"],
        "cutoff": event["source_cutoff_at"], "p_yes_before": case.prior, "outcome": case.outcome,
        "prior_brier": binary_brier(case.prior, case.outcome),
        "lexical_brier": binary_brier(lexical_winner.probability_yes, case.outcome), "arms": arms,
        "runner_forecast_scores": runner_scores,
        "sources": {source["source_id"]: {
            "title": source["title"], "publisher": source["publisher"], "published_on": source["published_on"],
            "post": source["post"], "sha256": source["sha256"], "p_yes": forecasts[source["source_id"]],
            "semantic_rationale": grades[source["source_id"]]["rationale"],
        } for source in event["sources"]},
    }


def summarize(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    metrics = {}
    base = [row["arms"]["semantic"]["brier"] for row in rows]
    for arm in ARMS:
        key = "mean_brier" if arm == "shuffled" else "brier"
        losses = [row["arms"][arm][key] for row in rows]
        changes = [loss - prior for loss, prior in zip(losses, base, strict=True)]
        metrics[arm] = {"mean_brier": fmean(losses), "brier_delta_vs_semantic": fmean(changes)}
    changes = [row["arms"]["tribe"]["brier"] - row["arms"]["semantic"]["brier"] for row in rows]
    ties = sum(math.isclose(delta, 0, abs_tol=1e-12) for delta in changes)
    wins = sum(delta < -1e-12 for delta in changes)
    removal = [(fmean(changes[:index] + changes[index + 1:]), row["event_id"])
               for index, row in enumerate(rows)] if len(rows) > 1 else []
    worst_delta, removed_event = max(removal) if removal else (None, None)
    return {"event_count": len(rows), "prior_brier": fmean(row["prior_brier"] for row in rows),
            "lexical_brier": fmean(row["lexical_brier"] for row in rows), "metrics": metrics,
            "tribe_brier_delta_vs_shuffled": fmean(row["arms"]["tribe"]["brier"] - row["arms"]["shuffled"]["mean_brier"]
                                                 for row in rows),
            "tribe_worst_leave_one_out_vs_semantic": {"brier_delta": worst_delta, "omitted_event": removed_event},
            "tribe_wins_ties_losses": [wins, ties, len(rows) - ties - wins],
            "tribe_changed_selections": sum(row["arms"]["tribe"]["source_id"] != row["arms"]["semantic"]["source_id"]
                                           for row in rows)}


def run(dataset: Path, forecasts: Path, grades_path: Path, maps: Path) -> dict:
    cohorts, forecaster, posts = read_experiment_inputs(dataset, forecasts)
    grader = json.loads((grades_path / "grader.json").read_bytes())
    if (grader["cohorts"] != forecaster["cohorts"] or grader["model"] != MODEL or grader["options"] != GRADE_OPTIONS
            or grader["model_digest"] != forecaster["model_digest"]):
        raise ValueError("Use semantic grades bound to the same frozen cohort and local model")
    _, responses, provenance = read_features(dataset, maps, posts)
    protocol = forecaster.get("protocol", "brief")
    development = read_cases(dataset, forecasts, cohorts["development"], protocol)
    training = []
    for case, event in zip(development, cohorts["development"], strict=True):
        grades = read_grades(grades_path / f"{case.event_id}.json", event)
        baseline = binary_brier(case.prior, case.outcome)
        gains = {c.source_id: baseline - binary_brier(c.probability_yes, case.outcome) for c in case.candidates}
        training.append(TrainingEvent({source: row["relevance"] for source, row in grades.items()}, gains))
    ranker = ForecastRanker.fit(training, responses)
    training_sources = {source for event in training for source in event.grades}
    held_out = read_cases(dataset, forecasts, cohorts["held-out"], protocol)
    rows = []
    for case, event in zip(held_out, cohorts["held-out"], strict=True):
        grades = read_grades(grades_path / f"{case.event_id}.json", event)
        row = score_event(ranker, case, event, grades, responses)
        row["source_disjoint"] = training_sources.isdisjoint(row["sources"])
        rows.append(row)
    return {
        "design": "retrospective one-source replay with an outcome-blind semantic grade",
        "forecaster": forecaster, "semantic_grader": grader, "tribe": provenance,
        "training": {"events": len(training), "unique_sources": len(training_sources), "ridge": RIDGE,
                     "pca_components": len(ranker.projection.basis), "grade_weight": ranker.grade_weight,
                     "tribe_weights": ranker.tribe_weights.tolist()},
        "inputs": {"forecasts": {case["event_id"]: sha256_file(forecasts / f"{case['event_id']}.json")
                                 for events in cohorts.values() for case in events},
                   "semantic_grades": {case["event_id"]: sha256_file(grades_path / f"{case['event_id']}.json")
                                       for events in cohorts.values() for case in events}},
        "held_out": summarize(rows), "held_out_source_disjoint": summarize([row for row in rows if row["source_disjoint"]]),
        "events": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--semantic-grades", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    write_json(args.output, run(args.dataset, args.forecasts, args.semantic_grades, args.maps))
    print(args.output)
