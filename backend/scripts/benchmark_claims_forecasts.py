"""Prepare and score matched OASIS forecasts for the frozen weekly claims contracts."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from shutil import copyfile
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ollama import MODEL
from app.prescience.belief import BeliefSettings, beliefs_from_ballots, pooled_beliefs
from app.prescience.forecast import BALLOT_FILE, SHARED_BALLOT_FILE
from app.prescience.forecast_report import OUTCOME_FILE, binary_brier
from app.prescience.reference_class import WeeklyClaims, claims_evidence
from app.prescience.twitter_audit import audit_run
from scripts.collect_source_forecasts import read_cohorts
from scripts.evaluate_belief_replay import _resolution
from scripts.run_tribe_clips import sha256_file, write_json

VINTAGE = date(2025, 12, 31)
SERIES = "KXJOBLESSCLAIMS"
ARMS = ("stock", "prescience")


def configure_claims(config: dict, event: dict, reference: WeeklyClaims, rounds: int) -> dict:
    source, latest, threshold = claims_evidence(event)
    probability = reference.estimate(latest, threshold)
    if not 1 <= rounds <= len(config["activation_schedule"]):
        raise ValueError("Choose a round count in the original activation schedule")
    config["activation_schedule"] = config["activation_schedule"][:rounds]
    prescience = config["prescience"]
    prescience["evidence_ranking"] = {"reposts_per_actor": 1, "forecast_scores": {
        "question": event["question"], "settlement_rule": event["settlement_rule"],
        "source_sha256": {row["source_id"]: row["sha256"] for row in event["sources"]},
        "scores": {row["source_id"]: {"grade": 4 * (row["source_id"] == source),
                                    "semantic_score": float(row["source_id"] == source), "tribe_adjustment": 0}
                   for row in event["sources"]},
    }}
    prescience["belief"] = {
        "strength": 0, "neural_weight": 0, "max_log_odds_shift": 0,
        "sources": {row["source_id"]: {"claim": event["event_id"], "origin": row["source_id"], "confidence": 0,
                                     "log_odds_shift": 0, "latent": [0]} for row in event["sources"]},
        "forecast_update": {
            "prior_floor": 0, "update_rate": 1,
            "peer_weights": {str(actor): 0.5 for actor in config["activation_schedule"][0]},
            "sources": {row["source_id"]: {
                "probability_yes": probability, "reference_probability_yes": None, "channel": "direct",
                "confidence": int(row["source_id"] == source),
            } for row in event["sources"]},
        },
    }
    return {"source_id": source, "observed_claims": latest, "threshold": threshold, "probability_yes": probability}


def prepare(archive: Path, history: Path, output: Path, rounds: int):
    reference = WeeklyClaims.load(history, VINTAGE)
    events = [event for event in read_cohorts(archive)["held-out"] if event["kalshi_series_ticker"] == SERIES]
    if not events or any(date.fromisoformat(event["source_cutoff_at"][:10]) <= reference.vintage for event in events):
        raise ValueError("Expected a frozen claims test cohort after the calibration vintage")
    output.mkdir(parents=True, exist_ok=False)
    for event in events:
        key = event["event_id"]
        input_dir = archive / "inputs" / key / "repeat-1"
        config = json.loads((input_dir / "simulation_config.json").read_bytes())
        config["retrospective_benchmark"]["model"] = MODEL
        receipt = configure_claims(config, event, reference, rounds)
        target = output / key
        target.mkdir()
        write_json(target / "simulation_config.json", config)
        copyfile(input_dir / "twitter_profiles.csv", target / "twitter_profiles.csv")
        write_json(target / "receipt.json", receipt)
    write_json(output / "design.json", {
        "selection": "Every held-out weekly initial claims contract in the frozen Kalshi archive",
        "held_out_sha256": sha256_file(archive / "held-out.json"), "events": [event["event_id"] for event in events],
        "calibration_vintage": VINTAGE.isoformat(), "calibration_sha256": sha256_file(history),
        "calibration_weekly_changes": len(reference.changes), "rounds": rounds, "arms": ARMS,
    })


def on_observed_feeds(config, shared, finished):
    settings = config["prescience"]["belief"]
    population = beliefs_from_ballots(BeliefSettings.from_config(settings, set(settings["sources"])), shared)
    for ballot in finished["ballots"]:
        population[ballot["actor_id"]].observe(item["observation_id"] for item in ballot["observed_sources"])
    return pooled_beliefs(population)["post_discussion"]


def evaluate(archive: Path, inputs: Path, runs: Path) -> dict:
    design = json.loads((inputs / "design.json").read_bytes())
    if sha256_file(archive / "held-out.json") != design["held_out_sha256"]:
        raise ValueError("The frozen assessment cohort changed")
    events = {row["event_id"]: row for row in read_cohorts(archive)["held-out"]}
    rows = []
    missing = []
    for key in design["events"]:
        folder = runs / key
        if not (folder / "report.json").is_file():
            missing.append(key)
            continue
        report = json.loads((folder / "report.json").read_bytes())
        if (report["input_mode"] != "live" or report["llm"]["model"] != MODEL
                or not all(report["conditions"].get(arm, {}).get("passed") for arm in ARMS)):
            raise ValueError(f"{key} requires a complete live match using the pinned model")
        shared = json.loads((folder / SHARED_BALLOT_FILE).read_bytes())["pre_discussion"]
        expected = json.loads((inputs / key / "simulation_config.json").read_bytes())
        reference = json.loads((inputs / key / "receipt.json").read_bytes())
        forecasts = {"starting": shared["probability_yes"],
                     "standalone_reference_class": reference["probability_yes"]}
        source_reach = {}
        for arm in ARMS:
            run = folder / arm
            config = json.loads((run / "simulation_config.json").read_bytes())
            ballots = json.loads((run / BALLOT_FILE).read_bytes())["phases"]
            if ({k: v for k, v in config.items() if k != "prescience"} !=
                    {k: v for k, v in expected.items() if k != "prescience"}
                    or (run / "twitter_profiles.csv").read_bytes() != (inputs / key / "twitter_profiles.csv").read_bytes()
                    or ballots["pre_discussion"] != shared):
                raise ValueError(f"{key}/{arm} used different inputs or starting forecasts")
            if arm == "prescience":
                expected_settings = expected["prescience"]
                expected_ranking = {**expected_settings["evidence_ranking"], "variant": "text"}
                if config["prescience"] != {**expected_settings, "evidence_ranking": expected_ranking}:
                    raise ValueError(f"{key} used a different Prescience update policy")
            forecasts[arm] = audit_run(run, config)["forecast"]["post_discussion"]["probability_yes"]
            finished = ballots["post_discussion"]
            replayed = on_observed_feeds(expected, shared, finished)
            source_reach[arm] = sum(any(item["observation_id"] == reference["source_id"]
                                        for item in ballot["observed_sources"]) for ballot in finished["ballots"])
            if arm == "stock":
                forecasts["reference_on_stock_feeds"] = replayed
            elif replayed != forecasts[arm]:
                raise ValueError(f"{key} final observations do not reproduce the Prescience ballot")
        outcome = _resolution(archive / "outcomes" / f"{key}.json", events[key])
        rows.append({"event": key, "outcome": outcome, "p_yes": forecasts,
                     "brier": {arm: binary_brier(p, outcome) for arm, p in forecasts.items()},
                     "model_digest": report["llm"]["model_digest"], "reference_source_reach": source_reach})
    if len({row["model_digest"] for row in rows}) > 1:
        raise ValueError("Matched events must use the same model checkpoint")
    scores = {arm: fmean(row["brier"][arm] for row in rows) for arm in rows[0]["brier"]} if rows else {}
    return {"design": design, "events": rows, "missing": missing, "mean_brier": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", type=Path, help="ALFRED ICSA CSV from the fixed December 31, 2025 vintage")
    mode.add_argument("--runs", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.history:
        prepare(args.archive, args.history, args.inputs, args.rounds)
    else:
        if args.output is None or args.output.exists():
            parser.error("Choose a new scoring output path")
        report = evaluate(args.archive, args.inputs, args.runs)
        write_json(args.output, report)
        print(report["mean_brier"], "missing:", report["missing"])


if __name__ == "__main__":
    main()
