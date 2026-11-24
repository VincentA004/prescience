"""Calibrate on development events, then score beliefs on recorded live exposures."""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.belief import ActorBelief, BeliefSettings, beliefs_from_ballots, pooled_beliefs
from app.prescience.evidence_ranking import permute_readouts
from app.prescience.forecast import BALLOT_FILE, SHARED_BALLOT_FILE
from app.prescience.forecast_report import binary_brier, read_resolution
from app.prescience.twitter_audit import audit_run
from scripts.collect_semantic_relevance import read_grades
from scripts.collect_source_forecasts import read_saved_forecast
from scripts.prepare_live_forecast_validation import ranked_responses
from scripts.run_tribe_clips import sha256_file, write_json

ARMS = {"text-only": "matched-control", "tribe-ranked": "matched-tribe", "tribe-shuffled": "shuffled-tribe"}
STRENGTH_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def _log_odds(probability: float) -> float:
    p = max(0.02, min(0.98, probability))
    return math.log(p / (1 - p))


def _settings(event: dict, forecasts: dict, grades: dict, strength: float, latents: dict | None = None) -> dict:
    prior = _log_odds(forecasts["prior"]["probability_yes"])
    rows = {}
    for source in event["sources"]:
        key = source["source_id"]
        rows[key] = {"claim": event["event_id"], "origin": f"{source['publisher']}|{source['published_on']}",
                     "log_odds_shift": _log_odds(forecasts["sources"][key]["probability_yes"]) - prior,
                     "confidence": grades[key]["relevance"] / 4, "latent": [0.0] if latents is None else latents[key]}
    return {"strength": strength, "max_log_odds_shift": 2.0,
            "neural_weight": 0.0 if latents is None else 1.0, "sources": rows}


def _resolution(path: Path, event: dict) -> int:
    resolution = read_resolution(path, question=event["question"], settlement_rule=event["settlement_rule"])
    if resolution["status"] != "resolved":
        raise ValueError(f"Missing resolved outcome for {event['event_id']}")
    return resolution["outcome"]


def calibrate(archive: Path, development: Path, test_manifest: Path | None = None) -> dict:
    events = json.loads((archive / "development.json").read_bytes())["events"]
    metadata = {}
    if test_manifest is not None:
        tests = json.loads(test_manifest.read_bytes())["events"]
        test_ids = {e["event_id"] for e in tests}
        test_sources = {source["source_id"] for e in tests for source in e["sources"]}
        earlier = json.loads((archive / "held-out.json").read_bytes())["events"]
        events = [e for e in [*events, *earlier] if e["event_id"] not in test_ids
                  and test_sources.isdisjoint(source["source_id"] for source in e["sources"])]
        metadata = {"additional_development_sha256": sha256_file(archive / "held-out.json"),
                    "test_manifest_sha256": sha256_file(test_manifest)}
    if not events:
        raise ValueError("No development events are available for calibration")
    rows = []
    for event in events:
        key = event["event_id"]
        saved = read_saved_forecast(development / "forecasts-reasoned" / f"{key}.json", event, "reasoned")
        grades = read_grades(development / "semantic-grades-v1" / f"{key}.json", event)
        rows.append((event, saved, grades, _resolution(archive / "outcomes" / f"{key}.json", event)))
    scores = []
    for strength in STRENGTH_GRID:
        losses = []
        for event, saved, grades, outcome in rows:
            settings = _settings(event, saved, grades, strength)
            model = BeliefSettings.from_config(settings, set(settings["sources"]))
            # Score first exposures separately so development cases share the same prior.
            event_losses = []
            for source in settings["sources"]:
                actor = ActorBelief(model, saved["prior"]["probability_yes"])
                actor.observe((source,))
                event_losses.append(binary_brier(actor.probability, outcome))
            losses.append(fmean(event_losses))
        scores.append({"strength": strength, "mean_brier": fmean(losses)})
    best = min(scores, key=lambda item: (item["mean_brier"], item["strength"]))
    return {**best, "tested": scores, "development_events": [event["event_id"] for event in events],
            "development_sha256": sha256_file(archive / "development.json"), **metadata}


def _replay(run_dir: Path, settings: dict, shared: dict, arm: str) -> dict:
    config = json.loads((run_dir / "simulation_config.json").read_bytes())
    result = audit_run(run_dir, config, include_replay=True)
    phases = json.loads((run_dir / BALLOT_FILE).read_bytes())["phases"]
    if phases["pre_discussion"] != shared:
        raise ValueError("Recorded run does not use the frozen starting ballots")
    order = (permute_readouts(settings["sources"], config["prescience"]["seed"])
             if arm == "tribe-shuffled" else None)
    if arm == "text-only":
        settings = {**settings, "neural_weight": 0.0}
    beliefs = beliefs_from_ballots(BeliefSettings.from_config(settings, set(settings["sources"]), order), shared)
    for row in result["replay"]:
        beliefs[row.repost.actor_id].observe(row.state.observed_source_ids)
    return pooled_beliefs(beliefs)


def matched_events(archive: Path, trial: Path, maps: Path, freeze_path: Path) -> tuple[dict, list[dict]]:
    calibration = json.loads(freeze_path.read_bytes())
    if sha256_file(archive / "development.json") != calibration["development_sha256"]:
        raise ValueError("The frozen calibration development manifest changed")
    if ("additional_development_sha256" in calibration and (
        sha256_file(archive / "held-out.json") != calibration["additional_development_sha256"]
        or sha256_file(trial / "held-out.json") != calibration["test_manifest_sha256"]
    )):
        raise ValueError("The expanded calibration or test manifest changed")
    design = json.loads((trial / "design.json").read_bytes())
    if (sha256_file(trial / "held-out.json") != design["test_manifest_sha256"]
            or sha256_file(trial / "frozen-ranker.npz") != design["frozen_ranker_sha256"]):
        raise ValueError("The frozen test cohort or latent projection changed")
    held_out = json.loads((trial / "held-out.json").read_bytes())["events"]
    if set(calibration["development_events"]) & {e["event_id"] for e in held_out}:
        raise ValueError("Development and test events overlap")
    receipt = json.loads((trial / "belief-source-forecasts" / "forecaster.json").read_bytes())
    if (receipt["model_digest"] != design["model_digest"] or receipt["protocol"] != "reasoned"
            or receipt["cohorts"]["held-out"] != design["test_manifest_sha256"]):
        raise ValueError("Source forecast receipts disagree with the frozen design")
    rows = []
    with np.load(trial / "frozen-ranker.npz", allow_pickle=False) as frozen:
        mean, basis = frozen["mean"], frozen["basis"]
    for event in held_out:
        key = event["event_id"]
        forecasts = read_saved_forecast(trial / "belief-source-forecasts" / f"{key}.json", event, "reasoned")
        grades = read_grades(trial / "semantic-grades" / f"{key}.json", event)
        posts = {source["source_id"]: source["post"] for source in event["sources"]}
        _, responses, _ = ranked_responses(archive, trial, maps, design, posts)
        latents = {source: ((raw - mean) @ basis.T).tolist() for source, raw in responses.items()}
        settings = _settings(event, forecasts, grades, calibration["strength"], latents)
        live = trial / "live" / key
        live_report = json.loads((live / "report.json").read_bytes())
        shared = json.loads((live / SHARED_BALLOT_FILE).read_bytes())["pre_discussion"]
        stock = trial / "stock-comparison" / key
        stock_report = json.loads((stock / "report.json").read_bytes())
        if (not stock_report["conditions"]["stock"]["passed"] or stock_report["llm"] != live_report["llm"]
                or stock_report["seed"] != live_report["seed"] or not all(live_report["conditions"][arm]["passed"] for arm in ARMS)
                or json.loads((stock / "stock" / BALLOT_FILE).read_bytes())["phases"]["pre_discussion"] != shared):
            raise ValueError(f"{key} lacks a matched stock control or complete live arms")
        stock_config = json.loads((stock / "stock" / "simulation_config.json").read_bytes())
        control_config = json.loads((live / "text-only" / "simulation_config.json").read_bytes())
        control_config.pop("prescience")
        if (control_config != stock_config or (stock / "stock" / "twitter_profiles.csv").read_bytes()
                != (live / "text-only" / "twitter_profiles.csv").read_bytes()):
            raise ValueError(f"{key} stock inputs differ from the matched controls")
        stock_audit = audit_run(stock / "stock", stock_config)
        outcome = _resolution(trial / "outcomes" / f"{key}.json", event)
        rows.append({"event": key, "outcome": outcome, "live": live, "settings": settings, "shared": shared,
                     "stock": stock_audit["forecast"]["post_discussion"]["probability_yes"]})
    return calibration, rows


def evaluate(archive: Path, trial: Path, maps: Path, freeze_path: Path) -> dict:
    calibration, matched = matched_events(archive, trial, maps, freeze_path)
    rows = []
    for row in matched:
        settings, shared, live, outcome = (row[key] for key in ("settings", "shared", "live", "outcome"))
        p_yes = {"stock": row["stock"], "no-discussion": shared["probability_yes"]}
        for arm, label in ARMS.items():
            p_yes[label] = _replay(live / arm, settings, shared, arm)["post_discussion"]
        rows.append({"event": row["event"], "outcome": outcome, "p_yes": p_yes,
                     "source_update_inputs": {source: {"log_odds_shift": row["log_odds_shift"],
                                                       "confidence": row["confidence"]}
                                              for source, row in settings["sources"].items()},
                     "brier": {name: binary_brier(p, outcome) for name, p in p_yes.items()}})
    means = {name: fmean(row["brier"][name] for row in rows) for name in rows[0]["brier"]}
    deltas = {name: means["matched-tribe"] - score for name, score in means.items() if name != "matched-tribe"}
    return {"design": "retrospective belief replay on previously evaluated live events", "calibration": calibration,
            "events": rows, "mean_brier": means, "matched_tribe_brier_delta": deltas,
            "directional_gate_passed": all(delta < -1e-12 for delta in deltas.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--calibrate", type=Path, help="Development artifact folder")
    stage.add_argument("--evaluate", type=Path, help="Frozen live trial folder")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--test-manifest", type=Path, help="Include earlier events with source sets disjoint from the new test")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    if args.evaluate and (args.freeze is None or args.maps is None):
        parser.error("--evaluate requires --freeze and --maps")
    result = (calibrate(args.archive, args.calibrate, args.test_manifest) if args.calibrate else
              evaluate(args.archive, args.evaluate, args.maps, args.freeze))
    write_json(args.output, result)
    print(args.output)
