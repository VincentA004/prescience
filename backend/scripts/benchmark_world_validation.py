"""Run the branchable world on the frozen 12-question Kalshi holdout."""

import argparse
import asyncio
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.bayesian_belief import AdviceProfile
from app.prescience.forecast import BALLOT_FILE, SHARED_BALLOT_FILE
from app.prescience.kalshi_benchmark import benchmark_source_hashes, utc_time
from app.prescience.macro_forecast import apply_market_forecast
from app.prescience.reference_class import WeeklyClaims, claims_evidence
from app.prescience.twitter_audit import audit_run
from app.prescience.world_simulation import WorldSimulation
from scripts.benchmark_claims_forecasts import SERIES, VINTAGE
from scripts.collect_semantic_relevance import GRADE_OPTIONS, read_grades
from scripts.collect_source_forecasts import read_saved_forecast
from scripts.evaluate_bayesian_market import select_profiles
from scripts.evaluate_belief_replay import _resolution
from scripts.evaluate_source_ranking import read_experiment_inputs
from scripts.evaluate_world_forecast import feedback, prior_feedback, scored, summary
from scripts.prepare_world_claims import ROLES
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_simulation import audit, run

ARMS = {"stock": "archived_stock", "beta-zero": "archived_beta_zero", "prescience": "archived_prescience"}
NETWORK = {
    "reporter": ["analyst", "researcher", "observer"],
    "analyst": ["editor", "researcher"],
    "researcher": ["analyst", "editor"],
    "editor": ["reader", "observer"],
    "observer": ["reporter", "reader"],
    "reader": ["observer", "editor"],
}
PROFILES = {"reporter": "reporter", "analyst": "analyst", "editor": "editor",
            "observer": "moderator", "reader": "resident", "researcher": "organizer"}
STRENGTH = 0.5


def read(path):
    return json.loads(path.read_bytes())


def controls(archive, runs, event, model_digest, *, design="retrospective", arms=ARMS):
    key = event["event_id"]
    original = archive / "inputs" / key / "repeat-1"
    folder = runs / key
    profile_path = original / "twitter_profiles.csv"
    event_sources = {row["source_id"]: row for row in event["sources"]}
    report = read(folder / "report.json")
    if (report["input_mode"] != "live" or report["benchmark_design"] != design
            or report["llm"]["model_digest"] != model_digest):
        raise ValueError(f"Control provenance changed for {key}")
    shared = read(folder / SHARED_BALLOT_FILE)["pre_discussion"]
    ballots = {ballot["actor_id"]: ballot for ballot in shared["ballots"]}
    with profile_path.open(newline="") as stream:
        actors = list(csv.DictReader(stream))
    if (len(shared["ballots"]) != 6 or set(ballots) != set(range(6)) or len(actors) != 6
            or {actor["username"] for actor in actors} != set(NETWORK)):
        raise ValueError(f"Expected the frozen six actors for {key}")
    for ballot in ballots.values():
        if any(row["observation_id"] not in event_sources
               or row["content"] != event_sources[row["observation_id"]]["post"]
               for row in ballot["observed_sources"]):
            raise ValueError(f"Starting observation disagrees with the evidence pack for {key}")
    original_config = read(original / "simulation_config.json")
    source_hashes = {source_id: row["sha256"] for source_id, row in event_sources.items()}
    expected_schedule = original_config["activation_schedule"][:3]
    if len(expected_schedule) != 3 or any(
        len(activation) != 6 or set(activation) != set(ballots) for activation in expected_schedule
    ):
        raise ValueError(f"Invalid archived activation schedule for {key}")
    results = {}
    for arm, alias in arms.items():
        trace = folder / arm
        config = read(trace / "simulation_config.json")
        saved_forecasts = read(trace / BALLOT_FILE)
        if (not report["conditions"][arm]["passed"] or saved_forecasts["phases"]["pre_discussion"] != shared
                or benchmark_source_hashes(config) != source_hashes
                or config["activation_schedule"] != expected_schedule
                or (trace / "twitter_profiles.csv").read_bytes() != profile_path.read_bytes()
                or (saved_forecasts["question"], saved_forecasts["settlement_rule"]) !=
                (event["question"], event["settlement_rule"])):
            raise ValueError(f"Control inputs changed for {key}/{arm}")
        audited = audit_run(trace, config)
        if audited["feed_refreshes"] != 18:
            raise ValueError(f"Incomplete exposure history for {key}/{arm}")
        results[alias] = audited["forecast"]["post_discussion"]["probability_yes"]
    return actors, ballots, results


def evidence_family(source_id):
    # Multiple releases of the same series, or releases from one policy committee, share a group.
    if source_id.startswith("uk-cpi-"):
        return "uk-cpi"
    if source_id.startswith("state-jobs-"):
        return "state-jobs"
    return source_id.split("-", 1)[0]


def compile_scenario(event, roster, ballots, cached, grades, reference, history, peer_weights, seed):
    series = event["kalshi_series_ticker"]
    is_claims = series == SERIES
    anchor, direct = None, None
    if is_claims:
        anchor, latest, threshold = claims_evidence(event)
        direct = reference.estimate(latest, threshold)
    scope = "claims" if is_claims else "monetary-policy" if "DECISION" in series else "macro-statistics"
    source_groups = {row["source_id"]: evidence_family(row["source_id"]) for row in event["sources"]}
    known = {source_id for ballot in ballots.values() for source_id in ballot["supporting_observation_ids"]}
    covered = sorted({source_groups[source_id] for source_id in known})
    actors = {}
    for index, row in enumerate(roster):
        key = row["username"]
        group, _, attention, share, openness = ROLES[PROFILES[key]]
        actors[key] = {"group": group, "role": row["description"], "prior_yes": ballots[index]["probability_yes"],
                       "share_budget": 2,
                       "profile": {"openness": openness, "attention_slots": attention, "share_threshold": share,
                                   "source_trust": {name: peer_weights[key] for name in NETWORK if name != key}}}
    evidence, events = [], []
    cutoff = event["source_cutoff_at"]
    for source in event["sources"]:
        key = source["source_id"]
        if source["published_on"] >= cutoff[:10]:
            raise ValueError(f"Evidence timing is ambiguous for {event['event_id']}/{key}")
        audience = [row["username"] for i, row in enumerate(roster)
                    if any(item["observation_id"] == key for item in ballots[i]["observed_sources"])]
        if not audience:
            raise ValueError(f"No archived initial viewer for {event['event_id']}/{key}")
        relevance = grades[key]["relevance"] / 4
        estimate = direct if key == anchor else cached["sources"][key]["probability_yes"]
        evidence.append({"id": key, "claim": key, "origin": source["publisher"], "content": source["post"],
                         "probability_yes": estimate,
                         "reference_probability_yes": None if key == anchor else cached["prior"]["probability_yes"],
                         "confidence": 1.0 if key == anchor else relevance,
                         "salience": 0.9 if key == anchor else 0.4 + 0.55 * relevance})
        events.append({"kind": "release", "tick": 0, "source_id": key, "audience": audience})
    scenario = {
        "version": 1, "seed": seed, "actors": actors, "followers": NETWORK, "evidence": evidence, "events": events,
        "forecast": {key: event[key] for key in ("event_id", "question", "settlement_rule",
                                                "source_cutoff_at", "forecast_deadline_at")},
        "event_forecast": {"scope": scope, "baseline_source_id": anchor, "source_groups": source_groups,
                           "baseline_groups": covered, "strategies": {key: key for key in actors},
                           "strength": STRENGTH, "history": prior_feedback(history, cutoff)},
        "provenance": {"source_sha256": {row["source_id"]: row["sha256"] for row in event["sources"]}},
    }
    return apply_market_forecast(scenario, event)


async def no_relay(scenario):
    control = WorldSimulation.from_scenario({**scenario, "followers": {}})
    for _ in range(3):
        await control.step()
    return control.report()["probability_yes"]


async def benchmark(args):
    forecasts, grades = args.cached / "forecasts-reasoned", args.cached / "semantic-grades-v1"
    cohorts, forecaster, _ = read_experiment_inputs(args.archive, forecasts)
    grader = read(grades / "grader.json")
    existing = read(args.controls / "design.json")
    if (forecaster["protocol"] != "reasoned" or grader["options"] != GRADE_OPTIONS
            or grader["cohorts"] != forecaster["cohorts"] or grader["model_digest"] != forecaster["model_digest"]
            or forecaster["cohorts"] != existing["cohort_sha256"]
            or forecaster["model_digest"] != existing["model_digest"] or len(cohorts["held-out"]) != 12):
        raise ValueError("The archives must share the frozen 12-question holdout and source model")
    reference = WeeklyClaims.load(args.reference, VINTAGE)
    history_sha = sha256_file(args.reference)
    if history_sha != existing["claims_history_sha256"]:
        raise ValueError("The claims reference class must use the pinned vintage")
    calibration = read(args.calibration)
    if calibration["behavioral_gate_passed"] is not True:
        raise ValueError("Use the validated advice-taking calibration")
    profiles, _ = select_profiles(calibration["simulation_calibration"], NETWORK)
    peer_weights = {key: AdviceProfile(tuple(weights)).peer_weight for key, weights in profiles.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    design = {
        "cohort_sha256": forecaster["cohorts"], "source_model_digest": forecaster["model_digest"],
        "history_sha256": history_sha, "human_calibration_sha256": sha256_file(args.calibration),
        "rounds": 3, "actors": 6, "sharing": "deterministic actor state with native OASIS reposts",
        "starting_information": "Exact archived ballots and their per-actor observed-source assignments. "
                                "Cited evidence families are treated as already in the prior.",
        "comparators": "Existing stock, beta-zero and prior Prescience runs are re-audited. "
                       "The new world's follow graph and actions are scenario choices.",
        "direct": "Historical reference classes for matching economic releases. Shared ballot mean otherwise.",
        "novel_evidence": "Frozen model per-source probability shifts, graded for semantic relevance. "
                          "Source IDs are grouped by series or committee; related groups may remain correlated.",
        "learning": "Earlier holdout outcomes are eligible only after their archived settlement time. "
                    "Scores are scoped to claims, monetary policy, and macroeconomic releases.",
        "strength": STRENGTH,
        "script_sha256": sha256_file(Path(__file__)),
    }
    write_json(args.output / "design.json", design)
    results, history = [], []
    for event in sorted(cohorts["held-out"], key=lambda row: (row["source_cutoff_at"], row["event_id"])):
        key = event["event_id"]
        roster, ballots, previous = controls(args.archive, args.controls / "runs", event, forecaster["model_digest"])
        cached = read_saved_forecast(forecasts / f"{key}.json", event, "reasoned")
        marks = read_grades(grades / f"{key}.json", event)
        seed = read(args.controls / "runs" / key / SHARED_BALLOT_FILE)["seed"]
        scenario = compile_scenario(event, roster, ballots, cached, marks, reference, history, peer_weights, seed)
        target = args.output / key
        target.mkdir()
        scenario_path = target / "scenario.json"
        write_json(scenario_path, scenario)
        output = target / "world"
        live = await run(Namespace(command="run", scenario=scenario_path, output=output, through=2,
                                   platform="oasis", policy="state"))
        verified = await audit(output)
        no_relays = await no_relay(scenario)
        outcome = _resolution(args.archive / "outcomes" / f"{key}.json", event)
        forecast = live["event_forecast"]
        quantitative = scenario["provenance"].get("quantitative_evidence")
        direct = quantitative["probability_yes"] if quantitative else forecast["direct_probability_yes"]
        result = scored(key, forecast, live["population_probability_yes"], outcome,
                        prior=live["starting_probability_yes"], no_relay=no_relays, direct=direct, **previous)
        results.append({**result, "series": event["kalshi_series_ticker"], "scenario_sha256": live["scenario_sha256"],
                        "verified_journal": verified["journal_sha256"], "oasis_actions": live["platform_operations"],
                        **({"quantitative_evidence": quantitative} if quantitative else {})})
        history.append(feedback(event, forecast, outcome, event["settled_at"]))
        print(f"{key} verified", flush=True)
    groups = {"all": results, "claims": [row for row in results if row["series"] == SERIES],
              "other": [row for row in results if row["series"] != SERIES]}
    report = {"design": design, "metrics": {group: summary(rows) for group, rows in groups.items()}, "events": results}
    write_json(args.output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cached", "controls", "reference", "calibration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(asyncio.run(benchmark(parser.parse_args()))["metrics"], indent=2))
