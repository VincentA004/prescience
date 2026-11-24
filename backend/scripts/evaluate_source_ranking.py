"""Compare text, emotion scores, and direct TRIBE features using cached forecasts."""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.emotion_readout import score_response
from app.prescience.evidence_ranking import text_relevance
from app.prescience.forecast_report import binary_brier, read_resolution
from app.prescience.forecast_ranker import ResponseProjection
from scripts.collect_source_forecasts import MODEL, OPTIONS, SPLITS, read_cohorts, read_saved_forecast
from scripts.prepare_kalshi_exploratory import MODEL_FIELDS
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.score_tribe_clips import load_clip_responses, load_emotion_maps


ARMS = ("text-only", "text-plus-emotion", "text-plus-tribe-response")
RIDGE = 1.0


@dataclass(frozen=True)
class Candidate:
    source_id: str
    relevance: float
    probability_yes: float


@dataclass(frozen=True)
class EventCase:
    event_id: str
    prior: float
    outcome: int
    candidates: tuple[Candidate, ...]


def read_features(dataset: Path, maps_path: Path, posts: dict[str, str]) -> tuple[dict, dict, dict]:
    maps, mask = load_emotion_maps(maps_path)
    volume = dataset / "exploratory"
    validation = json.loads((volume / "readout-validation.json").read_bytes())
    maps_digest = sha256_file(maps_path)
    if validation["provenance"]["maps_sha256"] != maps_digest:
        raise ValueError("Use the same aligned maps as the archived readout validation")
    emotion, response = {}, {}
    checkpoint = None
    batches = []
    for batch in sorted((volume / "evidence").glob("batch-*")):
        clips, responses, _, inference = load_clip_responses(batch / "output")
        model = {key: inference[key] for key in MODEL_FIELDS}
        if checkpoint is not None and model != checkpoint:
            raise ValueError("All source features must come from the same frozen TRIBE model")
        checkpoint = model
        if inference["manifest_sha256"] != (batch / "FROZEN-SHA256.txt").read_text().strip():
            raise ValueError(f"Clip manifest changed for {batch.name}")
        batches.append({"batch": batch.name, "predictions_sha256": inference["predictions_sha256"],
                        "manifest_sha256": inference["manifest_sha256"]})
        for clip in clips:
            source = clip["source_id"]
            if clip["role"] != "source" or source not in posts:
                continue
            if source in emotion or clip["content"] != posts[source]:
                raise ValueError(f"TRIBE clip does not uniquely match frozen post {source}")
            mean_response = responses[source]["full"]
            emotion[source] = np.array(score_response(mean_response, maps, mask).scores)
            response[source] = mean_response[mask]
    if emotion.keys() != posts.keys():
        raise ValueError(f"Missing TRIBE predictions for {sorted(posts.keys() - emotion.keys())}")
    return emotion, response, {"model": checkpoint, "maps_sha256": maps_digest, "batches": batches}


def read_cases(dataset: Path, forecasts: Path, events: list[dict], protocol: str) -> list[EventCase]:
    cases = []
    for event in events:
        event_id = event["event_id"]
        saved = read_saved_forecast(forecasts / f"{event_id}.json", event, protocol)
        settlement = read_resolution(dataset / "outcomes" / f"{event_id}.json", question=event["question"],
                                     settlement_rule=event["settlement_rule"])
        if settlement["status"] != "resolved":
            raise ValueError(f"Expected a verified binary resolution for {event_id}")
        posts = {source["source_id"]: source["post"] for source in event["sources"]}
        relevance = text_relevance(event["question"], posts)
        candidates = tuple(Candidate(source, relevance[source], saved["sources"][source]["probability_yes"])
                           for source in posts)
        cases.append(EventCase(event_id, saved["prior"]["probability_yes"], settlement["outcome"], candidates))
    return cases


def _source_ids(cases: list[EventCase]) -> set[str]:
    return {candidate.source_id for case in cases for candidate in case.candidates}


def _features(case: EventCase, features: dict | None) -> np.ndarray:
    matrix = np.array([[c.relevance, *features[c.source_id]] if features is not None else [c.relevance]
                       for c in case.candidates])
    return matrix - matrix.mean(axis=0)


def _fit_ridge(development: list[EventCase], features: dict | None) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.concatenate([_features(case, features) for case in development])
    targets = []
    for case in development:
        losses = np.array([binary_brier(c.probability_yes, case.outcome) for c in case.candidates])
        targets.extend(losses.mean() - losses)
    gains = np.asarray(targets)
    spread = matrix.std(axis=0)
    spread[spread == 0] = 1
    matrix /= spread

    def solve(active):
        count, dimensions = active.shape
        return np.linalg.solve(active.T @ active / count + RIDGE * np.eye(dimensions), active.T @ gains / count)

    coefficients = solve(matrix)
    if coefficients[0] < 0:
        # Text relevance should be a nonnegative contribution in every arm.
        coefficients = np.r_[0.0, solve(matrix[:, 1:])]
    return spread, coefficients


def fit_rankers(development: list[EventCase], emotion: dict, responses: dict) -> tuple[dict, dict, dict]:
    training_sources = np.stack([responses[source] for source in sorted(_source_ids(development))])
    projection = ResponseProjection.fit(training_sources)
    direct = {source: projection.project(response) for source, response in responses.items()}
    features = dict(zip(ARMS, (None, emotion, direct), strict=True))
    models = {name: _fit_ridge(development, values) for name, values in features.items()}
    diagnostics = {"ridge": RIDGE, "pca_components": len(projection.basis), "pca_training_sources": len(training_sources),
                   "pca_development_variance_explained": projection.variance_explained,
                   "weights": {name: weights.tolist() for name, (_, weights) in models.items()}}
    return features, models, diagnostics


def evaluate_cases(cases: list[EventCase], features: dict, models: dict) -> dict:
    rows = []
    for case in cases:
        prior_loss = binary_brier(case.prior, case.outcome)
        arms = {}
        for name, (spread, weights) in models.items():
            scores = _features(case, features[name]) / spread @ weights
            selected = max(range(len(case.candidates)), key=lambda i: (scores[i], case.candidates[i].relevance))
            candidate = case.candidates[selected]
            loss = binary_brier(candidate.probability_yes, case.outcome)
            arms[name] = {"source_id": candidate.source_id, "probability_yes": candidate.probability_yes,
                          "brier": loss, "brier_improvement_over_prior": prior_loss - loss,
                          "candidate_scores": {c.source_id: float(s) for c, s in zip(case.candidates, scores, strict=True)}}
        rows.append({"event_id": case.event_id, "outcome": case.outcome, "prior_probability_yes": case.prior,
                     "prior_brier": prior_loss, "arms": arms,
                     "candidate_probabilities": {c.source_id: c.probability_yes for c in case.candidates}})
    metrics = {}
    for arm in ARMS:
        delta = [row["arms"][arm]["brier"] - row["arms"]["text-only"]["brier"] for row in rows]
        ties = sum(math.isclose(d, 0, abs_tol=1e-12) for d in delta)
        wins = sum(d < -1e-12 for d in delta)
        metrics[arm] = {
            "mean_brier": fmean(row["arms"][arm]["brier"] for row in rows),
            "mean_brier_delta_vs_text": fmean(delta),
            "wins_ties_losses_vs_text": [wins, ties, len(delta) - wins - ties],
            "different_sources_vs_text": sum(row["arms"][arm]["source_id"] != row["arms"]["text-only"]["source_id"]
                                             for row in rows),
        }
    return {"events": len(rows), "prior_mean_brier": fmean(row["prior_brier"] for row in rows),
            "metrics": metrics, "per_event": rows}


def read_experiment_inputs(dataset: Path, forecasts: Path) -> tuple[dict, dict, dict]:
    cohorts = read_cohorts(dataset)
    receipt = json.loads((forecasts / "forecaster.json").read_bytes())
    if (receipt["model"] != MODEL or receipt["options"] != OPTIONS
            or receipt["cohorts"] != {name: sha256_file(dataset / f"{name}.json") for name in SPLITS}):
        raise ValueError("Forecast cache differs from the frozen design")
    posts = {}
    for events in cohorts.values():
        for event in events:
            for source in event["sources"]:
                if posts.setdefault(source["source_id"], source["post"]) != source["post"]:
                    raise ValueError("A reused source ID must refer to identical evidence")
    return cohorts, receipt, posts


def run(dataset: Path, forecasts: Path, maps: Path) -> dict:
    cohorts, receipt, posts = read_experiment_inputs(dataset, forecasts)
    emotion, responses, provenance = read_features(dataset, maps, posts)
    protocol = receipt.get("protocol", "brief")
    development = read_cases(dataset, forecasts, cohorts["development"], protocol)
    features, models, diagnostics = fit_rankers(development, emotion, responses)
    held_out = read_cases(dataset, forecasts, cohorts["held-out"], protocol)
    repeated = _source_ids(development) & _source_ids(held_out)
    fresh = [case for case in held_out if not any(c.source_id in repeated for c in case.candidates)]
    return {"design": "retrospective single-source ranking", "forecaster": receipt, "tribe": provenance,
            "ranker": diagnostics, "source_ids_shared_between_splits": sorted(repeated),
            "development_in_sample": evaluate_cases(development, features, models),
            "held_out": evaluate_cases(held_out, features, models),
            "held_out_without_reused_sources": evaluate_cases(fresh, features, models) if fresh else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    report = run(args.dataset, args.forecasts, args.maps)
    write_json(args.output, report)
    print(args.output)
