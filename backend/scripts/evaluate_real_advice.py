"""Replay independently submitted human forecasts as matched advice in Prescience."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.belief import BeliefSettings, beliefs_from_ballots, pooled_beliefs
from app.prescience.forecast_report import binary_brier
from scripts.evaluate_bayesian_market import scored_event, select_profiles
from scripts.evaluate_belief_replay import STRENGTH_GRID, _log_odds
from scripts.run_tribe_clips import sha256_file, write_json

SPLIT = date(2014, 7, 1)
FIRST_DAYS = 3
BEFORE_DAYS = 7
ACTORS = 6
ADVISERS = 4
MIN_HISTORY = 5
SOURCE_HASHES = {
    "ifps.csv": "1f64e5483741e656ddc667b310799e9aec8a8c5dbb7e12f9af5c5a60fd146286",
    "survey_fcasts.yr1.csv": "9308b234e7b673b652658e3536759e504acaed0e9fe3580e03806301e5c8c09c",
    "survey_fcasts.yr2.csv": "93b7301490b47e50465c80a730017ea95a5c9d0acdce34766abd61e09610f413",
    "survey_fcasts.yr3.csv": "75fb2a4febeb0481cc725645de1ecd87dc6e91228313e0356ba5d8d0a9ec168f",
    "survey_fcasts.yr4.csv": "7cdd19c365daa7ec47274e0c475b4d7e6fdd8d8183dc7d9a170a93a0b6db6b36",
}
PROTOCOL = {
    "source": "Good Judgment Project Dataverse release 1.0, original independent survey submissions (condition 1).",
    "design": "Simulated delivery of genuine timestamped human advice. Six distinct early voters supply "
              "initial probabilities; four other forecasters supply advice.",
    "timing": "Take active votes before day 3 and advice submitted on days 3–6. Replay the same four "
              "advisers for every arm in timestamp order. Questions must still be open on day 7.",
    "feedback": "An adviser's Yes/No direction is correct if it matches the outcome. Ignore 50% votes. "
                "Use only prior questions declared closed strictly before a replay cutoff. "
                "The frozen trust control stops learning at the holdout boundary.",
    "selection": "Use a deterministic, outcome-independent hashed order for actors and advisers. "
                 "Advisers need at least five resolved past directional calls.",
    "training": "Fit a single update strength on pre-July-2014 events resolved by July 1, 2014. "
                "Test questions opened from July 1, 2014 onward. Update dynamic histories as older events resolve.",
    "encoder_proxy": "For the experimental lab-to-forecast transfer, use an adviser's forecast extremity "
                     "as stake with high stake at 0.75/0.25; treat a correct call as positive feedback.",
}


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    settlement: str
    opened: date
    closed: date
    outcome: int
    forecast_days: int = BEFORE_DAYS

    @property
    def cutoff(self):
        return self.opened + timedelta(days=self.forecast_days)


@dataclass(frozen=True)
class Forecast:
    forecaster: str
    submitted: str
    identifier: str
    p_yes: float
    withdrawn: bool


def table(path):
    return path.open(encoding="cp1252", errors="replace", newline="")


def read_day(text):
    day = text.split()[0]
    return date.fromisoformat(day) if "-" in day else datetime.strptime(day, "%m/%d/%y").date()


def read_questions(path, *, before_days=BEFORE_DAYS):
    questions = {}
    with table(path) as stream:
        for row in csv.DictReader(stream):
            if (row["q_type"], row["n_opts"], row["q_status"]) != ("0", "2", "closed"):
                continue
            options = "".join(row["options"].casefold().replace(",", "").split())
            if row["outcome"] not in ("a", "b") or options != "(a)yes(b)no":
                continue
            question = Question(row["ifp_id"], row["q_text"].strip(), row["q_desc"].strip(),
                                read_day(row["date_start"]), read_day(row["date_closed"]), int(row["outcome"] == "a"),
                                before_days)
            suspended = row.get("date_suspend", "").strip()
            if question.cutoff < question.closed and (not suspended or question.cutoff < read_day(suspended)):
                if question.key in questions:
                    raise ValueError("Duplicate question in source archive")
                questions[question.key] = question
    return questions


def read_votes(source, questions, *, first_days=FIRST_DAYS):
    pairs = {}
    windows = {key: (q.opened.isoformat(), (q.opened + timedelta(days=first_days)).isoformat(),
                     q.cutoff.isoformat()) for key, q in questions.items()}
    for year in range(1, 5):
        with table(source / f"survey_fcasts.yr{year}.csv") as stream:
            for row in csv.DictReader(stream):
                question, learner = row["ifp_id"], row["user_id"]
                answer, stamp, kind = row["answer_option"], row["timestamp"], row["fcast_type"]
                if (question not in windows or row["cond"] != "1" or answer not in ("a", "b")
                        or not learner.isdecimal() or not row["forecast_id"] or kind not in ("0", "1", "2", "4")):
                    continue
                start, _, stop = windows[question]
                if not start <= stamp[:10] < stop:
                    continue
                value = float(row["value"])
                if not 0 <= value <= 1:
                    raise ValueError(f"Invalid survey probability for {question}")
                identifier = Decimal(row["forecast_id"])
                if not identifier.is_finite() or identifier != identifier.to_integral_value():
                    raise ValueError(f"Invalid survey forecast ID for {question}")
                key = (question, learner, stamp, year, int(identifier), kind)
                alternatives = pairs.setdefault(key, {})
                if alternatives.setdefault(answer, value) != value:
                    raise ValueError("Conflicting duplicate survey forecast value")
    early, current = defaultdict(dict), defaultdict(dict)
    for (question, learner, stamp, year, identifier, kind), options in sorted(pairs.items()):
        if len(options) != 2 or abs(options["a"] + options["b"] - 1) > 0.002:
            continue
        forecast = Forecast(learner, stamp, f"{year}:{identifier}", options["a"], kind == "4")
        if stamp[:10] < windows[question][1]:
            early[question][learner] = forecast
        current[question][learner] = forecast
    return early, current, windows


def pick(question, forecasts, size, role):
    return sorted(forecasts, key=lambda vote: sha256(f"{role}:{question}:{vote.forecaster}".encode()).digest())[:size]


def feedback_for(history, adviser, cutoff):
    return tuple(item for item in history[adviser] if item["resolved_on"] < cutoff)


def cases(questions, early, current, windows):
    chronological = sorted(questions.values(), key=lambda question: (question.cutoff, question.key))
    history = defaultdict(list)
    for question in sorted(questions.values(), key=lambda item: (item.closed, item.key)):
        for vote in current[question.key].values():
            if not vote.withdrawn and vote.p_yes != 0.5:
                history[vote.forecaster].append({
                    "question": question.key, "resolved_on": question.closed.isoformat(),
                    "p_yes": vote.p_yes, "outcome": question.outcome,
                    "correct": int((vote.p_yes > 0.5) == bool(question.outcome)),
                })
    for question in chronological:
        role = [vote for vote in early[question.key].values() if not vote.withdrawn]
        actors = pick(question.key, role, ACTORS, "initial")
        excluded = {vote.forecaster for vote in actors}
        stop = question.cutoff.isoformat()
        learned = {}
        roster = []
        for vote in current[question.key].values():
            if vote.withdrawn or vote.forecaster in excluded or vote.submitted[:10] < windows[question.key][1]:
                continue
            historic = feedback_for(history, vote.forecaster, stop)
            if len(historic) >= MIN_HISTORY:
                roster.append(vote)
                learned[vote.forecaster] = historic
        advice = sorted(pick(question.key, roster, ADVISERS, "advice"), key=lambda vote: (vote.submitted, vote.forecaster))
        if len(actors) == ACTORS and len(advice) == ADVISERS:
            yield question, actors, advice, {vote.forecaster: learned[vote.forecaster] for vote in advice}


def make_settings(case, strength, profiles, reference):
    question, actors, advice, _ = case
    prior = fmean(vote.p_yes for vote in actors)
    signals = {
        f"advice-{i}": {"claim": question.key, "origin": vote.forecaster,
                        "log_odds_shift": _log_odds(vote.p_yes) - _log_odds(prior),
                        "confidence": 1.0, "latent": [0.0]}
        for i, vote in enumerate(advice)
    }
    base = {"strength": strength, "neural_weight": 0.0, "max_log_odds_shift": 2.0, "sources": signals}
    policy = {"reference_peer_weight": reference, "actor_profiles": profiles,
              "source_channels": dict.fromkeys(signals, "peer")}
    return base, policy


def as_feedback(entries):
    return [{"high_stake": int(abs(row["p_yes"] - 0.5) >= 0.25),
             "investment": 2 * abs(row["p_yes"] - 0.5), "reciprocated": row["correct"]} for row in entries]


def advise(case, strength, calibration, models=None):
    question, actors, advice, histories = case
    ballots = {"ballots": [{"actor_id": i, "probability_yes": vote.p_yes, "observed_sources": []}
                           for i, vote in enumerate(actors)]}
    profiles, _ = select_profiles(calibration, range(ACTORS))
    baseline, fixed = make_settings(case, strength, profiles, calibration["reference_peer_weight"])

    def score(config):
        settings = BeliefSettings.from_config(config, set(baseline["sources"]))
        population = beliefs_from_ballots(settings, ballots)
        for belief in population.values():
            belief.observe(tuple(baseline["sources"]))
        return pooled_beliefs(population)["post_discussion"]

    forecasts = {"starting": fmean(vote.p_yes for vote in actors), "advice_mean": fmean(vote.p_yes for vote in advice),
                 "fixed_bayesian": score({**baseline, "bayesian": fixed})}
    if models is None:
        return forecasts
    current = {name: [row["correct"] for row in past] for name, past in histories.items()}
    frozen = {name: [row["correct"] for row in past if row["resolved_on"] < SPLIT.isoformat()]
              for name, past in histories.items()}
    order = [vote.forecaster for vote in advice]
    shuffled = {name: current[order[i - 1]] for i, name in enumerate(order)}
    for arm, trust in (("dynamic_trust", current), ("frozen_trust", frozen), ("shuffled_trust", shuffled)):
        forecasts[arm] = score({**baseline, "bayesian": {
            **fixed, "dynamic_trust": dict.fromkeys(profiles, trust),
        }})
    encoded = {key: as_feedback(rows) for key, rows in histories.items()}
    for name, model in models.items():
        forecasts[name] = score({**baseline, "bayesian": {
            **fixed, "encoder": {"checkpoint": model, "histories": dict.fromkeys(profiles, encoded)},
        }})
    forecasts["existing"] = score(baseline)
    return forecasts


def summarize(rows):
    brier = np.asarray([[row["brier"]["p_yes"][key] for key in rows[0]["p_yes"]] for row in rows])
    names = list(rows[0]["p_yes"])
    samples = np.random.default_rng(34).integers(len(rows), size=(4000, len(rows)))
    contrasts = {}
    for arm, control in (("dynamic_trust", "fixed_bayesian"), ("dynamic_trust", "frozen_trust"),
                         ("dynamic_trust", "shuffled_trust"), ("encoder_fmri", "fixed_bayesian"),
                         ("encoder_fmri", "encoder_behavior")):
        values = brier[:, names.index(arm)] - brier[:, names.index(control)]
        contrasts[f"{arm} minus {control}"] = {
            "delta": float(values.mean()), "approx_95_interval": np.quantile(
                values[samples].mean(axis=1), (0.025, 0.975),
            ).tolist(),
        }
    return {"events": len(rows), "mean_brier": dict(zip(names, brier.mean(axis=0).tolist(), strict=True)),
            "paired": contrasts}


def run(source, calibration, models):
    hashes = {name: sha256_file(source / name) for name in SOURCE_HASHES}
    if hashes != SOURCE_HASHES:
        raise ValueError("Use the pinned original Good Judgment Project tables")
    questions = read_questions(source / "ifps.csv")
    early, current, windows = read_votes(source, questions)
    eligible = list(cases(questions, early, current, windows))
    development = [row for row in eligible if row[0].closed < SPLIT]
    held_out = [row for row in eligible if row[0].opened >= SPLIT]
    if not development or not held_out:
        raise ValueError("Expected separate chronological development and held-out events")
    strengths = {value: fmean(
        binary_brier(advise(case, value, calibration)["fixed_bayesian"], case[0].outcome) for case in development
    ) for value in STRENGTH_GRID}
    best = min(strengths, key=lambda x: (strengths[x], x))
    rows = []
    for case in held_out:
        question, actors, advice, learned = case
        rows.append({
            **scored_event(question.key, question.outcome, p_yes=advise(case, best, calibration, models)),
            "question": question.text, "cutoff": question.cutoff.isoformat(),
            "initial": [vars(vote) for vote in actors], "advice": [vars(vote) for vote in advice],
            "prior_resolved_advice": {
                name: {"count": len(records), "latest_resolved_on": records[-1]["resolved_on"]}
                for name, records in learned.items()
            },
        })
    return {
        "protocol": PROTOCOL, "source_sha256": hashes, "held_out": summarize(rows), "events": rows,
        "calibration": {"split": SPLIT.isoformat(), "strength": best, "candidate_brier": strengths,
                        "development_events": len(development)},
    }, held_out[0], best


def write_demo(path, case, strength, calibration, checkpoint):
    _, _, _, histories = case
    profiles, _ = select_profiles(calibration, range(ACTORS))
    base, policy = make_settings(case, strength, profiles, calibration["reference_peer_weight"])
    responses = {name: [row["correct"] for row in past] for name, past in histories.items()}
    policy["dynamic_trust"] = dict.fromkeys(profiles, responses)
    policy["encoder"] = {
        "checkpoint": checkpoint,
        "histories": dict.fromkeys(profiles, {key: as_feedback(past) for key, past in histories.items()}),
    }
    write_advice_fixture(path, case, {**base, "bayesian": policy})


def write_advice_fixture(path, case, belief):
    question, actors, advice, _ = case
    posts = [{"poster_agent_id": i, "source_id": f"advice-{i}",
              "content": f"Independent Good Judgment Project survey forecast. Adviser {vote.forecaster} "
                         f"submitted {vote.p_yes:.6g} as the Yes probability on {vote.submitted}."}
             for i, vote in enumerate(advice)]
    config = {
        "simulation_id": f"gjp-{question.key}", "activation_schedule": [list(range(ACTORS))] * 3,
        "forecast": {"question": question.text, "settlement_rule": question.settlement, "seed": 1904},
        "fixture_starting_probabilities": [vote.p_yes for vote in actors],
        "event_config": {"initial_posts": posts},
        "prescience": {
            "seed": 1904, "baseline": [0.5] * 7, "noise_scale": 0.0, "beta": 0.0,
            "source_readouts": {post["source_id"]: [0.5] * 7 for post in posts},
            "evidence_ranking": {"neutral_scale": 0.04, "reposts_per_actor": 1},
            "belief": belief,
        },
    }
    path.mkdir(exist_ok=False, parents=True)
    write_json(path / "simulation_config.json", config)
    with (path / "twitter_profiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("username", "description", "user_char"))
        for actor in range(ACTORS):
            writer.writerow((f"forecaster_{actor}", "Archived survey forecaster", "Forecasts binary outcomes"))
    write_json(path / "source_receipt.json", {
        "question": question.key, "cutoff": question.cutoff.isoformat(),
        "advice": [vars(vote) for vote in advice], "initial": [vars(vote) for vote in actors],
        "retrospective_fixture": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "human", "fmri-encoder", "behavior-encoder", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--demo-inputs", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report path")
    human = json.loads(args.human.read_bytes())["simulation_calibration"]
    files = {"encoder_fmri": args.fmri_encoder, "encoder_behavior": args.behavior_encoder}
    models = {key: json.loads(path.read_bytes()) for key, path in files.items()}
    report, example, strength = run(args.source, human, models)
    if args.demo_inputs is not None:
        write_demo(args.demo_inputs, example, strength, human, models["encoder_fmri"])
    write_json(args.output, {**report, "human_calibration_sha256": sha256_file(args.human),
                             "encoder_sha256": {key: sha256_file(path) for key, path in files.items()}})
