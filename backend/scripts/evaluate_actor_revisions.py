"""Measure the predictive value of matched revisions over independent starting ballots."""

import argparse
import asyncio
import sys
from argparse import Namespace
from datetime import date
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.actor_revision import FLOOR, features
from app.prescience.forecast_report import binary_brier
from scripts.evaluate_real_advice import ACTORS, ADVISERS, FIRST_DAYS, SOURCE_HASHES, pick, read_questions, read_votes
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_simulation import audit, load_run, run as run_world

HOLDOUT = date(2014, 7, 1)
VALIDATION = date(2013, 7, 1)
MODELS = {"prior_only": (), "matched_revisions": ("revision",), "independent_advice": ("advice",),
          "both_channels": ("revision", "advice"), "recalibrated_latest": ("latest",)}


def log_odds(values):
    return logit(np.clip(values, FLOOR, 1 - FLOOR))


def samples(source):
    if {name: sha256_file(source / name) for name in SOURCE_HASHES} != SOURCE_HASHES:
        raise ValueError("Use the pinned Good Judgment Project tables")
    questions = read_questions(source / "ifps.csv", before_days=21)
    early, current, windows = read_votes(source, questions)
    for q in sorted(questions.values(), key=lambda row: (row.opened, row.key)):
        voters = [vote for vote in early[q.key].values() if not vote.withdrawn]
        initial = pick(q.key, voters, ACTORS, "initial")
        if len(initial) != ACTORS:
            continue
        latest = [current[q.key][vote.forecaster] for vote in initial]
        final = [old.p_yes if new.withdrawn else new.p_yes for old, new in zip(initial, latest, strict=True)]
        since = windows[q.key][1]
        early_forecasters = {vote.forecaster for vote in initial}
        others = [vote for vote in current[q.key].values() if not vote.withdrawn and vote.submitted[:10] >= since
                  and vote.forecaster not in early_forecasters]
        panel = pick(q.key, others, ADVISERS, "revision-comparison")
        if len(panel) != ADVISERS:
            continue
        raw = [vote.p_yes for vote in initial]
        peers = [vote.p_yes for vote in panel]
        starting = fmean(raw)
        ending = fmean(final)
        later_panel = fmean(peers)
        _, revision, external = features(raw, final, peers)
        yield {"key": q.key, "opened": q.opened, "closed": q.closed, "cutoff": q.cutoff, "question": q.text,
               "settlement_rule": q.settlement, "outcome": q.outcome,
               "starting": starting, "latest": ending, "later_panel": later_panel,
               "revision": revision, "advice": external, "initial": raw, "final": final, "peers": peers,
               "all_ten": fmean([*final, *peers]),
               "revised": sum(old.p_yes != new for old, new in zip(initial, final, strict=True))}


def matrix(rows, channels):
    if channels == ("latest",):
        return np.column_stack((np.ones(len(rows)), log_odds([row["all_ten"] for row in rows])))
    return np.column_stack((np.ones(len(rows)), log_odds([row["starting"] for row in rows]),
                            *([row[channel] for row in rows] for channel in channels)))


def fit(rows, channels):
    x = matrix(rows, channels)
    y = np.array([row["outcome"] for row in rows])
    center = np.zeros(x.shape[1])
    center[1] = 1.0

    def loss(params):
        z = x @ params
        delta = params - center
        return (np.mean(np.logaddexp(0, z) - y * z) + 0.01 * (delta @ delta),
                x.T @ (expit(z) - y) / len(y) + 0.02 * delta)

    result = minimize(loss, center, jac=True, method="L-BFGS-B",
                      bounds=[(None, None), *((0, None) for _ in center[1:])])
    if not result.success:
        raise ValueError(f"Pool fitting failed. {result.message}")
    return result.x


def evaluate(rows, fitted):
    y = np.array([row["outcome"] for row in rows])
    estimates = {key: np.array([row[key] for row in rows]) for key in ("starting", "latest", "later_panel", "all_ten")}
    estimates.update({key: expit(matrix(rows, MODELS[key]) @ params) for key, params in fitted.items()})
    brier = {key: (p - y) ** 2 for key, p in estimates.items()}
    rng = np.random.default_rng(1904)
    sample = rng.integers(len(rows), size=(4000, len(rows)))
    comparisons = {}
    for key in fitted:
        comparisons[key] = {}
        for control in ("prior_only", "recalibrated_latest", "starting"):
            delta = brier[key] - brier[control]
            comparisons[key][control] = {"delta": float(delta.mean()), "interval_95": np.quantile(
                delta[sample].mean(axis=1), (0.025, 0.975),
            ).tolist()}
    return {"events": len(rows), "actors_revised": sum(row["revised"] for row in rows),
            "mean_brier": {key: float(losses.mean()) for key, losses in brier.items()}, "paired": comparisons,
            "forecasts": [{"event_id": row["key"], "outcome": int(y[i]),
                           "probability_yes": {key: float(estimate[i]) for key, estimate in estimates.items()}}
                          for i, row in enumerate(rows)]}


def run(source):
    rows = list(samples(source))
    fit_rows = [row for row in rows if row["closed"] < VALIDATION]
    validation = [row for row in rows if row["opened"] >= VALIDATION and row["closed"] < HOLDOUT]
    development = [row for row in rows if row["closed"] < HOLDOUT]
    holdout = [row for row in rows if row["opened"] >= HOLDOUT]
    validation_result = evaluate(validation, {key: fit(fit_rows, channels) for key, channels in MODELS.items()})
    primary = min(("matched_revisions", "independent_advice", "both_channels"),
                  key=lambda key: validation_result["mean_brier"][key])
    fitted = {key: fit(development, channels) for key, channels in MODELS.items()}
    report = {"protocol": "Six independent ballots before day three. Same-person revisions and four later "
                        "independent forecasters through day 21. Fit on resolved development questions, "
                        "choose update channels on a chronological development split, and score the frozen fit "
                        "on a later cohort. No observed discussion or content-level evidence attribution.",
            "source_sha256": SOURCE_HASHES, "development_events": len(development),
            "chosen_update": primary, "fit": {key: values.tolist() for key, values in fitted.items()},
            "validation": validation_result, "held_out": evaluate(holdout, fitted)}
    return report, holdout


def simulation_inputs(row, coefficients):
    actors = [f"actor-{index}" for index in range(ACTORS)]
    evidence = []
    events = []
    revisions = {}
    outside = []
    for channel, probabilities in (("revision", row["final"]), ("outside", row["peers"])):
        for index, value in enumerate(probabilities):
            key = f"{channel}-{index}"
            target = actors[index]
            if channel == "revision":
                revisions[key] = target
            else:
                outside.append(key)
            evidence.append({"id": key, "claim": row["key"], "origin": key, "available_tick": 1,
                             "content": f"Archived individual forecast. Yes probability {value:.4f}.",
                             "probability_yes": value, "salience": 0.8})
            events.append({"kind": "release", "tick": 1, "source_id": key, "audience": [target]})
    return {"version": 1, "seed": 1904,
            "actors": {actor: {"group": "forecasters", "prior_yes": p,
                               "share_budget": 2, "profile": {"share_threshold": 0.35}}
                       for actor, p in zip(actors, row["initial"], strict=True)},
            "followers": {actor: [actors[(index + 1) % len(actors)]] for index, actor in enumerate(actors)},
            "evidence": evidence, "events": events,
            "forecast": {"event_id": row["key"], "question": row["question"],
                         "settlement_rule": row["settlement_rule"], "source_cutoff_at": row["cutoff"].isoformat() + "T00:00:00Z"},
            "revision_forecast": {"prior_weights": coefficients["prior_only"],
                                  "revision_weights": coefficients["matched_revisions"],
                                  "weights": coefficients["both_channels"], "revision_sources": revisions,
                                  "independent_sources": outside}}


async def replay_oasis(output, rows, report):
    output.mkdir(parents=True, exist_ok=False)
    predictions = {row["event_id"]: row["probability_yes"] for row in report["held_out"]["forecasts"]}
    events = []
    for row in rows:
        key = row["key"]
        target = output / key
        target.mkdir()
        config = simulation_inputs(row, report["fit"])
        result = {"event_id": key, "outcome": row["outcome"], "runs": {}}
        for arm, scenario in (("world", config), ("no_relay", {**config, "followers": {}})):
            path = target / f"{arm}.json"
            write_json(path, scenario)
            destination = target / arm
            await run_world(Namespace(command="run", scenario=path, output=destination, through=4,
                                      platform="oasis", policy="state"))
            proof = await audit(destination)
            saved = load_run(destination)
            forecast = saved["event_forecast"]
            if (abs(forecast["probability_yes"] - predictions[key]["both_channels"]) > 1e-12
                    or abs(forecast["direct_probability_yes"] - predictions[key]["prior_only"]) > 1e-12):
                raise ValueError(f"World did not reproduce the frozen estimator for {key}")
            result["runs"][arm] = {"probability_yes": saved["probability_yes"],
                                   "brier": binary_brier(saved["probability_yes"], row["outcome"]),
                                   "reposts": saved["platform_operations"].get("repost", 0),
                                   "journal": proof["journal_sha256"]}
        events.append(result)
    return {"design": "Genuine independent human forecasts delivered with a modeled OASIS network and timing. "
                       "The no-relay arm retains the same private deliveries. The estimator counts each underlying forecast once.",
            "events": events, "mean_brier": {arm: fmean(event["runs"][arm]["brier"] for event in events)
                                            for arm in ("world", "no_relay")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=Path, help="Verify the held-out forecasts in native OASIS worlds")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    report, holdout = run(args.source)
    if args.worlds is not None:
        report["oasis"] = asyncio.run(replay_oasis(args.worlds, holdout, report))
    write_json(args.output, report)
    print(report["chosen_update"], report["validation"]["mean_brier"], report["held_out"]["mean_brier"])
