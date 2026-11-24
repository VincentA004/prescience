"""Score the Bayesian belief policy on the frozen Kalshi validation archives."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.bayesian_belief import PEER_WEIGHTS, AdviceProfile
from app.prescience.belief import BeliefSettings, beliefs_from_ballots, pooled_beliefs
from app.prescience.forecast import BALLOT_FILE
from app.prescience.forecast_ranker import ResponseProjection
from app.prescience.forecast_report import binary_brier
from app.prescience.twitter_audit import audit_run
from scripts.collect_semantic_relevance import GRADE_OPTIONS, read_grades
from scripts.collect_source_forecasts import read_saved_forecast
from scripts.evaluate_belief_replay import _resolution, _settings, calibrate, matched_events
from scripts.evaluate_source_ranking import read_experiment_inputs, read_features
from scripts.run_tribe_clips import sha256_file, write_json

PEER_PREFIX = "relay:"
PROTOCOL = {
    "controlled": "Replay all 12 original held-out events with six actors, the frozen Qwen starting "
                  "forecast and all four original documents in oldest-first order. Documents are direct.",
    "strength": "Fit the legacy strength on development events only for the controlled replay. Also report "
                "a fixed strength 0.5 sensitivity. Reuse the previously frozen disjoint development "
                "calibration for the two archived live events.",
    "archived": "Replay both policies over identical audited tribe-ranked feeds and starting ballots. "
                "The stock comparator uses its own feed with the same model, sources, schedule and starting ballots.",
    "relay_sensitivity": "In archived feeds, a quote or repost by another actor may deliver the same "
                         "document through the peer channel. Reuse the underlying source likelihood "
                         "and provenance. Do not treat relay as additional independent evidence.",
    "profiles": "Assign evenly spaced quantiles of the human calibration pool by sorted actor ID, "
                "before scoring. The shared-profile control assigns their mean probability mass to everyone.",
    "decision": "Compare mean event-level Brier with the existing updater on the controlled set and "
                "with both the existing updater and stock on the archived set. A tie gives no benefit.",
}


def select_profiles(calibration: dict, actor_ids) -> tuple[dict, dict]:
    if calibration["peer_weight_grid"] != list(PEER_WEIGHTS):
        raise ValueError("The simulated profiles need the validated peer-weight grid")
    pool = sorted((AdviceProfile(tuple(masses)) for masses in calibration["profile_pool"]),
                  key=lambda profile: profile.peer_weight)
    actors = sorted(actor_ids)
    if not actors or len(actors) > len(pool):
        raise ValueError("Expected enough calibrated profiles for the matched actors")
    weights = [pool[(2 * i + 1) * len(pool) // (2 * len(actors))].probabilities for i in range(len(actors))]
    shared = list(map(fmean, zip(*weights, strict=True)))
    return {str(actor): list(row) for actor, row in zip(actors, weights, strict=True)}, {
        str(actor): shared for actor in actors
    }


def predictions(settings, ballots, exposures, calibration, channels, encoder=None):
    actors = [ballot["actor_id"] for ballot in ballots["ballots"]]
    personal, shared = select_profiles(calibration, actors)
    outputs = {}
    arms = [("existing", None), ("bayesian_shared", shared), ("bayesian", personal)]
    if encoder is not None:
        arms.append(("actor_encoder", personal))
    for name, profiles in arms:
        config = settings
        if profiles is not None:
            config = {**settings, "bayesian": {
                "reference_peer_weight": calibration["reference_peer_weight"],
                "source_channels": channels, "actor_profiles": profiles,
            }}
            if name == "actor_encoder":
                config["bayesian"]["encoder"] = {
                    "checkpoint": encoder, "histories": {actor: {} for actor in personal},
                }
        beliefs = beliefs_from_ballots(BeliefSettings.from_config(config, set(settings["sources"])), ballots)
        for actor, observations in exposures:
            beliefs[actor].observe(observations)
        outputs[name] = pooled_beliefs(beliefs)["post_discussion"]
    return outputs


def summary(rows, label="p_yes"):
    losses_by_event = [row["brier"][label] for row in rows]
    result = {name: fmean(scores[name] for scores in losses_by_event) for name in losses_by_event[0]}
    differences = [scores["bayesian"] - scores["existing"] for scores in losses_by_event]
    wins = sum(d < -1e-12 for d in differences)
    losses = sum(d > 1e-12 for d in differences)
    return {"events": len(rows), "mean_brier": result, "bayesian_delta_vs_existing": fmean(differences),
            "bayesian_wins_ties_losses_vs_existing": [wins, len(rows) - wins - losses, losses]}


def scored_event(event, outcome, **probabilities):
    return {
        "event": event, "outcome": outcome, **probabilities,
        "brier": {label: {name: binary_brier(value, outcome) for name, value in forecasts.items()}
                  for label, forecasts in probabilities.items()},
    }


def controlled(archive, cached, maps, calibration, encoder=None):
    forecasts = cached / "forecasts-reasoned"
    cohorts, receipt, posts = read_experiment_inputs(archive, forecasts)
    grades = cached / "semantic-grades-v1"
    grader = json.loads((grades / "grader.json").read_bytes())
    if (receipt.get("protocol") != "reasoned" or grader["cohorts"] != receipt["cohorts"]
            or grader["model_digest"] != receipt["model_digest"] or grader["model"] != receipt["model"]
            or grader["options"] != GRADE_OPTIONS):
        raise ValueError("Use the frozen reasoned forecasts and matched grades")
    _, responses, provenance = read_features(archive, maps, posts)
    training_sources = {item["source_id"] for event in cohorts["development"] for item in event["sources"]}
    projection = ResponseProjection.fit(np.stack([responses[key] for key in sorted(training_sources)]))
    fitted = calibrate(archive, cached)
    rows = []
    for event in cohorts["held-out"]:
        key = event["event_id"]
        saved = read_saved_forecast(forecasts / f"{key}.json", event, "reasoned")
        marks = read_grades(grades / f"{key}.json", event)
        order = tuple(source["source_id"] for source in sorted(
            event["sources"], key=lambda source: (source["published_on"], source["source_id"]),
        ))
        latents = {source: projection.project(responses[source]).tolist() for source in order}
        prior = saved["prior"]["probability_yes"]
        actors = range(6)
        ballots = {"ballots": [{"actor_id": actor, "probability_yes": prior, "observed_sources": []} for actor in actors]}
        exposures = [(actor, order) for actor in actors]
        channels = dict.fromkeys(order, "direct")
        scores = {}
        for label, strength in (("p_yes", fitted["strength"]), ("fixed_strength_p_yes", 0.5)):
            config = _settings(event, saved, marks, strength, latents)
            scores[label] = {"starting": prior, **predictions(config, ballots, exposures, calibration, channels, encoder)}
        outcome = _resolution(archive / "outcomes" / f"{key}.json", event)
        rows.append({**scored_event(key, outcome, **scores), "source_order": order})
    return {"source_forecaster": receipt, "tribe_provenance": provenance, "development_selection": fitted,
            "summary": summary(rows), "fixed_strength": summary(rows, "fixed_strength_p_yes"), "events": rows}


def relay_exposures(run, config, replay):
    db_uri = (run / "twitter_simulation.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as db:
        posts = {post: (actor, parent) for post, actor, parent in db.execute(
            "SELECT post_id, user_id, original_post_id FROM post",
        )}
        initial = {actor: json.loads(info)["post_id"] for actor, info in db.execute(
            "SELECT user_id, info FROM trace WHERE created_at = 0 AND action = 'create_post'",
        )}
    own = {post["poster_agent_id"]: post["source_id"] for post in config["event_config"]["initial_posts"]}
    roots = {initial[actor]: source for actor, source in own.items()}
    rows = []
    for activation in replay:
        actor = activation.repost.actor_id
        direct = [own.pop(actor)] if actor in own else []
        mediated = direct.copy()
        for post in activation.feed_post_ids:
            author, parent = posts[post]
            ancestor = posts[parent][1] if parent in posts else None
            source = roots.get(post) or roots.get(parent) or roots.get(ancestor)
            if source is not None:
                direct.append(source)
                mediated.append(PEER_PREFIX + source if post not in roots and author != actor else source)
        if tuple(direct) != activation.state.observed_source_ids:
            raise ValueError("Peer-mediated replay differs from audited source exposures")
        rows.append((actor, mediated))
    return rows


def archived(archive, trial, maps, frozen, calibration, encoder=None):
    fitted, matched = matched_events(archive, trial, maps, frozen)
    rows = []
    for event in matched:
        run = event["live"] / "tribe-ranked"
        config = json.loads((run / "simulation_config.json").read_bytes())
        text_run = event["live"] / "text-only"
        text_config = json.loads((text_run / "simulation_config.json").read_bytes())
        if ({key: value for key, value in config.items() if key != "prescience"}
                != {key: value for key, value in text_config.items() if key != "prescience"}
                or (run / "twitter_profiles.csv").read_bytes() != (text_run / "twitter_profiles.csv").read_bytes()):
            raise ValueError("Ranked replay and matched stock comparison must share the simulation inputs")
        audit = audit_run(run, config, include_replay=True)
        ballots = json.loads((run / BALLOT_FILE).read_bytes())["phases"]["pre_discussion"]
        if ballots != event["shared"]:
            raise ValueError("Ranked run did not use the frozen starting ballots")
        settings = event["settings"]
        channels = dict.fromkeys(settings["sources"], "direct")
        exposures = [(step.repost.actor_id, step.state.observed_source_ids) for step in audit["replay"]]
        mediated = relay_exposures(run, config, audit["replay"])
        aliases = {PEER_PREFIX + source: signal for source, signal in settings["sources"].items()}
        relayed_settings = {**settings, "sources": {**settings["sources"], **aliases}}
        relay_channels = {**channels, **dict.fromkeys(aliases, "peer")}
        baselines = {"starting": ballots["probability_yes"], "stock": event["stock"]}
        primary = predictions(settings, ballots, exposures, calibration, channels, encoder)
        sensitivity = predictions(relayed_settings, ballots, mediated, calibration, relay_channels, encoder)
        if abs(sensitivity["existing"] - primary["existing"]) > 1e-12:
            raise ValueError("Treating delivery as peer-mediated changed the evidence of the existing engine")
        result = scored_event(event["event"], event["outcome"], p_yes={**baselines, **primary},
                              relay_p_yes={**baselines, **sensitivity})
        rows.append({**result, "verified_feed_refreshes": len(exposures),
                     "peer_mediated_source_exposures": sum(source.startswith(PEER_PREFIX)
                                                          for _, feeds in mediated for source in feeds)})
    return {"development_selection": fitted, "summary": summary(rows),
            "relay_sensitivity": summary(rows, "relay_p_yes"), "events": rows}


def run(archive, cached, trial, maps, frozen, human, encoder_path=None):
    behavior = json.loads(human.read_bytes())
    if behavior["behavioral_gate_passed"] is not True:
        raise ValueError("Use profiles that passed the independent human benchmark")
    calibration = behavior["simulation_calibration"]
    encoder = json.loads(encoder_path.read_bytes()) if encoder_path is not None else None
    offline = controlled(archive, cached, maps, calibration, encoder)
    live = archived(archive, trial, maps, frozen, calibration, encoder)
    scores = live["summary"]["mean_brier"]
    checks = {
        "controlled_beats_existing": offline["summary"]["bayesian_delta_vs_existing"] < -1e-12,
        "archived_beats_existing": live["summary"]["bayesian_delta_vs_existing"] < -1e-12,
        "archived_beats_stock": scores["bayesian"] < scores["stock"] - 1e-12,
    }
    encoder_receipt = {} if encoder_path is None else {"encoder": {
        "sha256": sha256_file(encoder_path), "variant": encoder["variant"], "resolved_peer_histories": 0,
        "scope": "Cold-start check on the original archived evidence. Plain relays have no independently resolved advice history.",
    }}
    return {"protocol": PROTOCOL, "human_calibration_sha256": sha256_file(human), **encoder_receipt,
            "controlled_replay": offline, "archived_matched_replay": live,
            "integration_checks": checks, "integration_warranted": all(checks.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "cached", "trial", "maps", "frozen", "human", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--actor-encoder", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    write_json(args.output, run(args.archive, args.cached, args.trial, args.maps, args.frozen, args.human,
                                args.actor_encoder))
