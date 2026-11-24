"""Evaluate the Prescience forecaster against matched starting ballots and observed feeds."""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import copyfile
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.bayesian_belief import AdviceProfile
from app.prescience.belief import BeliefSettings, beliefs_from_ballots, pooled_beliefs
from app.prescience.forecast_report import OUTCOME_FILE, binary_brier
from app.prescience.twitter_audit import audit_run
from scripts.collect_semantic_relevance import GRADE_OPTIONS, read_grades
from scripts.collect_source_forecasts import read_saved_forecast
from scripts.evaluate_bayesian_market import select_profiles
from scripts.evaluate_belief_replay import _resolution, _settings, calibrate, matched_events
from scripts.evaluate_real_advice import (
    ACTORS, SOURCE_HASHES, SPLIT, advise, cases, make_settings, pick, read_questions, read_votes, write_advice_fixture,
)
from scripts.evaluate_source_ranking import read_experiment_inputs
from scripts.run_tribe_clips import sha256_file, write_json

FLOORS = (0.0, 0.02, 0.05, 0.10, 0.20)
RATES = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
PROTOCOL = {
    "fit": "Choose the anchor floor on development starting ballots. Then choose the update rate on development "
           "using the same exposures and event pooling as test. Prefer the smaller parameter in a tie.",
    "actors": "Transfer BEAST advice-uptake profiles by deterministic assignment. Compare to their mean using "
              "the same floor and rate. Peer history sensitivity uses resolved probabilities and a neutral prior.",
    "market": "The 12 controlled cases expose all six proxies to the same documents. The two archived live cases "
              "use only audited OASIS exposures. Frozen stock forecasts come from separate matched OASIS runs.",
    "human": "Replay independent survey probabilities as advice. Survey data does not record who saw the advice. "
             "The three-day holdout excludes all questions eligible for the previously scored seven-day holdout.",
}


@dataclass
class Replay:
    event: str
    outcome: int
    ballots: dict
    base: dict
    sources: dict
    exposures: list
    peer_weights: dict
    trust: dict | None = None

    def config(self, floor, rate, *, personalized=True, use_trust=False):
        shared = fmean(self.peer_weights.values())
        return {**self.base, "forecast_update": {
            "prior_floor": floor, "update_rate": rate,
            "peer_weights": self.peer_weights if personalized else dict.fromkeys(self.peer_weights, shared),
            "sources": {
                key: {**source, "confidence": source["confidence"] * self.trust[key]} if use_trust else source
                for key, source in self.sources.items()
            },
        }}

    def predict(self, config):
        settings = BeliefSettings.from_config(config, set(self.sources))
        actors = beliefs_from_ballots(settings, self.ballots)
        for actor_id, source_ids in self.exposures:
            actors[actor_id].observe(source_ids)
        return pooled_beliefs(actors)


def fit(development):
    if not development:
        raise ValueError("The calibration needs development events")

    def loss(floor, rate):
        return fmean(binary_brier(case.predict(case.config(floor, rate))["post_discussion"], case.outcome)
                     for case in development)

    floor_scores = {floor: loss(floor, 0) for floor in FLOORS}
    floor = min(FLOORS, key=lambda value: (round(floor_scores[value], 12), value))
    rate_scores = {rate: loss(floor, rate) for rate in RATES}
    rate = min(RATES, key=lambda value: (round(rate_scores[value], 12), value))
    return {"floor": floor, "rate": rate, "floor_brier": floor_scores, "rate_brier": rate_scores,
            "events": [case.event for case in development]}


def evaluate(case, fitted, **comparators):
    floor, rate = fitted["floor"], fitted["rate"]
    personal = case.predict(case.config(floor, rate))
    shared = case.predict(case.config(floor, rate, personalized=False))
    forecasts = {
        "raw_start": personal["pre_discussion"], "calibrated_start": personal["calibrated_pre_discussion"],
        "shared_profile": shared["post_discussion"], "prescience": personal["post_discussion"], **comparators,
    }
    if case.trust is not None:
        forecasts["history_weighted"] = case.predict(case.config(floor, rate, use_trust=True))["post_discussion"]
    return {"event": case.event, "outcome": case.outcome, "probability_yes": forecasts,
            "brier": {arm: binary_brier(p, case.outcome) for arm, p in forecasts.items()}}


def summarize(rows):
    if not rows:
        return {"events": 0}
    means = {arm: fmean(row["brier"][arm] for row in rows) for arm in rows[0]["brier"]}
    sampled = (np.random.default_rng(1904).integers(len(rows), size=(4000, len(rows)))
               if len(rows) >= 10 else None)
    comparisons = {}
    for arm in sorted(means.keys() - {"prescience"}):
        paired = np.array([row["brier"]["prescience"] - row["brier"][arm] for row in rows])
        wins, losses = int(sum(paired < -1e-12)), int(sum(paired > 1e-12))
        comparisons[arm] = {"delta": float(paired.mean()), "wins": wins, "losses": losses,
                            "ties": len(rows) - wins - losses}
        if sampled is not None:
            comparisons[arm]["bootstrap_95_interval"] = np.quantile(
                paired[sampled].mean(axis=1), [0.025, 0.975],
            ).tolist()
    return {"events": len(rows), "mean_brier": means, "prescience_minus": comparisons}


def market_case(event, saved, grades, outcome, base, ballots=None, exposures=None):
    prior = saved["prior"]["probability_yes"]
    sources = {key: {"probability_yes": row["probability_yes"], "reference_probability_yes": prior,
                     "confidence": grades[key]["relevance"] / 4} for key, row in saved["sources"].items()}
    if ballots is None:
        ballots = {"ballots": [{"actor_id": i, "probability_yes": prior, "observed_sources": []}
                               for i in range(ACTORS)]}
        ordered = sorted(event["sources"], key=lambda row: (row["published_on"], row["source_id"]))
        exposures = [(actor, tuple(source["source_id"] for source in ordered)) for actor in range(ACTORS)]
    return Replay(event["event_id"], outcome, ballots, base, sources, exposures,
                  {str(ballot["actor_id"]): 0.5 for ballot in ballots["ballots"]})


def archived_replays(archive, trial, maps, frozen):
    _, matched = matched_events(archive, trial, maps, frozen)
    roster = {item["event_id"]: item for item in json.loads((trial / "held-out.json").read_bytes())["events"]}
    for row in matched:
        name = row["event"]
        event = roster[name]
        saved = read_saved_forecast(trial / "belief-source-forecasts" / f"{name}.json", event, "reasoned")
        grades = read_grades(trial / "semantic-grades" / f"{name}.json", event)
        feeds = {}
        for arm in ("text-only", "tribe-ranked", "tribe-shuffled"):
            run = row["live"] / arm
            config = json.loads((run / "simulation_config.json").read_bytes())
            replay = audit_run(run, config, include_replay=True)["replay"]
            feeds[arm] = [(step.repost.actor_id, step.state.observed_source_ids) for step in replay]
        yield market_case(event, saved, grades, row["outcome"], row["settings"], row["shared"], feeds["text-only"]), (
            row["stock"], feeds,
        )


def market(archive, cached, trial, maps, frozen, live_inputs=None):
    forecasts, grades = cached / "forecasts-reasoned", cached / "semantic-grades-v1"
    roster, receipt, _ = read_experiment_inputs(archive, forecasts)
    grader = json.loads((grades / "grader.json").read_bytes())
    if (receipt["protocol"] != "reasoned" or grader["cohorts"] != receipt["cohorts"]
            or grader["model_digest"] != receipt["model_digest"] or grader["options"] != GRADE_OPTIONS):
        raise ValueError("Semantic grades and source forecasts must match the frozen cohorts and model")
    legacy = calibrate(archive, cached)
    replays = {}
    for cohort, events in roster.items():
        replays[cohort] = []
        for event in events:
            name = event["event_id"]
            saved = read_saved_forecast(forecasts / f"{name}.json", event, "reasoned")
            marks = read_grades(grades / f"{name}.json", event)
            outcome = _resolution(archive / "outcomes" / f"{name}.json", event)
            replays[cohort].append(market_case(event, saved, marks, outcome,
                                              _settings(event, saved, marks, legacy["strength"])))
    fitted = fit(replays["development"])
    rows = [evaluate(case, fitted, legacy=case.predict(case.base)["post_discussion"]) for case in replays["held-out"]]
    live_rows = []
    for case, (stock, feeds) in archived_replays(archive, trial, maps, frozen):
        if case.event in fitted["events"]:
            raise ValueError("Archived events overlap calibration")
        ranked = replace(case, exposures=feeds["tribe-ranked"])
        legacy_text = {**case.base, "neural_weight": 0.0}
        outputs = evaluate(
            case, fitted, stock=stock, legacy=case.predict(legacy_text)["post_discussion"],
            legacy_tribe=ranked.predict(ranked.base)["post_discussion"],
            prescience_tribe_feed=ranked.predict(ranked.config(fitted["floor"], fitted["rate"]))["post_discussion"],
        )
        live_rows.append({**outputs, "feed_refreshes": len(case.exposures)})
    if live_inputs is not None:
        event = min(roster["held-out"], key=lambda item: (item["source_cutoff_at"], item["event_id"]))
        case = next(case for case in replays["held-out"] if case.event == event["event_id"])
        input_dir = archive / "inputs" / case.event / "repeat-1"
        config = json.loads((input_dir / "simulation_config.json").read_bytes())
        config["retrospective_benchmark"]["model"] = receipt["model"]
        config["prescience"]["evidence_ranking"] = {"neutral_scale": 0.04, "reposts_per_actor": 1}
        config["prescience"]["belief"] = case.config(fitted["floor"], fitted["rate"])
        live_inputs.mkdir(parents=True, exist_ok=False)
        write_json(live_inputs / "simulation_config.json", config)
        copyfile(input_dir / "twitter_profiles.csv", live_inputs / "twitter_profiles.csv")
        copyfile(archive / "outcomes" / f"{case.event}.json", live_inputs / OUTCOME_FILE)
        write_json(live_inputs / "source_receipt.json", {
            "selection": "first chronological market test case",
            "test_sha256": receipt["cohorts"]["held-out"], "model_digest": receipt["model_digest"],
            "calibration": fitted,
        })
    return {"calibration": fitted, "forecaster_receipt": receipt,
            "market_controlled": {"summary": summarize(rows), "events": rows},
            "matched_oasis_replay": {"summary": summarize(live_rows), "events": live_rows}}


def human_case(case, calibration):
    question, actors, advisers, histories = case
    base, _ = make_settings(case, 0.0, {}, calibration["reference_peer_weight"])
    profiles, _ = select_profiles(calibration, range(ACTORS))
    assignment = pick(question.key, actors, ACTORS, "uptake-profile")
    actor_ids = {vote.forecaster: i for i, vote in enumerate(actors)}
    weights = {str(actor_ids[vote.forecaster]): AdviceProfile(tuple(profiles[str(i)])).peer_weight
               for i, vote in enumerate(assignment)}
    ballots = {"ballots": [{"actor_id": i, "probability_yes": vote.p_yes, "observed_sources": []}
                           for i, vote in enumerate(actors)]}
    sources, trust = {}, {}
    for i, vote in enumerate(advisers):
        key = f"advice-{i}"
        sources[key] = {"probability_yes": vote.p_yes, "confidence": 1, "reference_probability_yes": None}
        past = histories[vote.forecaster]
        loss = sum(binary_brier(row["p_yes"], row["outcome"]) for row in past)
        trust[key] = 1 - (10 * 0.25 + loss) / (10 + len(past))
    return Replay(question.key, question.outcome, ballots, base, sources,
                  [(i, tuple(sources)) for i in range(ACTORS)], weights, trust)


def human(source, calibration, demo_inputs=None):
    hashes = {path: sha256_file(source / path) for path in SOURCE_HASHES}
    if hashes != SOURCE_HASHES:
        raise ValueError("Use the pinned Good Judgment Project tables")

    def load(first_days, before_days):
        questions = read_questions(source / "ifps.csv", before_days=before_days)
        return list(cases(questions, *read_votes(source, questions, first_days=first_days)))

    result = {"source_sha256": hashes}
    prior_holdout = set()
    for label, first, cutoff in (("seven_day_retrospective", 3, 7), ("three_day_disjoint", 1, 3)):
        raw = load(first, cutoff)
        development = [case for case in raw if case[0].closed < SPLIT]
        test = [case for case in raw if case[0].opened >= SPLIT and case[0].key not in prior_holdout]
        fitted = fit([human_case(case, calibration) for case in development])
        previous_rate = min(RATES, key=lambda rate: fmean(
            binary_brier(advise(case, rate, calibration)["fixed_bayesian"], case[0].outcome)
            for case in development
        ))
        rows = [evaluate(human_case(case, calibration), fitted,
                         legacy_bayesian=advise(case, previous_rate, calibration)["fixed_bayesian"])
                for case in test]
        result[label] = {"calibration": fitted, "initial_days": first, "forecast_day": cutoff,
                         "legacy_rate": previous_rate, "summary": summarize(rows), "events": rows}
        if demo_inputs is not None and label == "seven_day_retrospective":
            example = test[0]
            question = example[0]
            belief = human_case(example, calibration).config(fitted["floor"], fitted["rate"])
            write_advice_fixture(demo_inputs, example, belief)
            write_json(demo_inputs / OUTCOME_FILE, {"question": question.text, "settlement_rule": question.settlement,
                                                   "outcome": question.outcome})
            result["demo"] = {"event": question.key, "selection": "first chronological seven-day test case",
                              "fixture_inputs": str(demo_inputs)}
        prior_holdout.update(case[0].key for case in test)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    market_args = modes.add_parser("market")
    for key in ("archive", "cached", "trial", "maps", "frozen"):
        market_args.add_argument(f"--{key}", type=Path, required=True)
    market_args.add_argument("--live-inputs", type=Path)
    human_args = modes.add_parser("human")
    human_args.add_argument("--source", type=Path, required=True)
    human_args.add_argument("--calibration", type=Path, required=True)
    human_args.add_argument("--demo-inputs", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report path")
    if args.mode == "market":
        result = market(args.archive, args.cached, args.trial, args.maps, args.frozen, args.live_inputs)
    else:
        calibration = json.loads(args.calibration.read_bytes())
        if calibration["behavioral_gate_passed"] is not True:
            raise ValueError("Use the validated human advice calibration")
        result = human(args.source, calibration["simulation_calibration"], args.demo_inputs)
    write_json(args.output, {"protocol": PROTOCOL, **result})
    for name, value in result.items():
        if "summary" in value:
            print(name, value["summary"])


if __name__ == "__main__":
    main()
