"""Audit a matched Twitter run against its inputs and OASIS records."""

import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .action_controller import ActionController, ObservedPost, RepostDecision
from .belief import BayesianBeliefSettings, beliefs_from_ballots, pooled_beliefs
from .evidence_ranking import EvidenceCandidate, eligible_evidence
from .forecast import BALLOT_FILE, ForecastConfig, audit_ballots
from .multimodal import RUN_INPUT_FILE, load_clip_readouts
from .round_journal import JOURNAL_DIR, fingerprint, read_journal
from .state_engine import StateUpdate
from .twitter_config import PrescienceTwitterConfig


@dataclass(frozen=True, slots=True)
class ReplayedActivation:
    step: int
    feed_post_ids: tuple[int, ...]
    state: StateUpdate
    repost: RepostDecision
    successful_repost: bool
    evidence_candidates: tuple[EvidenceCandidate, ...] = ()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_run(run_dir: Path, config: dict, *, include_replay: bool = False) -> dict:
    """Verify the schedule, controller arithmetic, repost provenance, and execution."""
    run_dir = run_dir.resolve()
    clip_readouts = load_clip_readouts(config, run_dir)
    if clip_readouts is not None:
        recorded = json.loads((run_dir / RUN_INPUT_FILE).read_text(encoding="utf-8"))
        _require(recorded == clip_readouts.run_input(), "Runner multimodal inputs differ from the cached readout and variant")
        if "prescience" in config:
            config = clip_readouts.controller_config(config)
    initial_posts = config.get("event_config", {}).get("initial_posts", [])
    initial_step = step = int(bool(initial_posts))
    scheduled = {}
    expected_activations = []
    for round_number, actors in enumerate(config["activation_schedule"]):
        expected_activations.append({"round_number": round_number, "step": step, "actor_ids": actors})
        if actors:
            scheduled.update({(step, actor): round_number for actor in actors})
            step += 1
    forecast_steps = initial_step, step
    actual_activations = json.loads((run_dir / "activations.json").read_text(encoding="utf-8"))
    _require(actual_activations == expected_activations, "Actual activations differ from the matched schedule")

    db_uri = (run_dir / "twitter_simulation.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as db:
        rows = db.execute("SELECT user_id, created_at, action, info FROM trace ORDER BY rowid").fetchall()
        posts = {
            post_id: (author, parent, quote)
            for post_id, author, parent, quote in db.execute(
                "SELECT post_id, user_id, original_post_id, quote_content FROM post"
            )
        }
        follows = dict(db.execute("SELECT follow_id, followee_id FROM follow"))

    actual_initial = []
    initial_seen = defaultdict(set)
    observed = defaultdict(set)
    feeds = {}
    actions = defaultdict(list)
    action_keys = set()
    reposted = set()
    repost_post_ids = set()
    action_counts = Counter()
    for actor, step, action, raw_info in rows:
        info = json.loads(raw_info)
        if action == "sign_up":
            continue
        if initial_posts and step == 0 and action == "create_post":
            actual_initial.append((actor, info["content"]))
            initial_seen[actor].add(info["post_id"])
            observed[actor].add(info["post_id"])
            continue
        key = step, actor
        _require(key in scheduled, f"Unexpected action {action!r} by actor {actor} at step {step}")
        if action == "refresh":
            _require(key not in feeds, f"Duplicate feed refresh for actor {actor} at step {step}")
            _require(not actions[key], f"Actor {actor} acted before refreshing at step {step}")
            feed_ids = [post["post_id"] for post in info["posts"]]
            _require(all(post_id in posts for post_id in feed_ids), f"Unknown post in actor {actor}'s feed")
            feeds[key] = feed_ids
            observed[actor].update(feed_ids)
            continue

        if action == "repost":
            post_id = info["reposted_id"]
            _require(post_id in observed[actor], f"Actor {actor} reposted unseen post {post_id}")
            canonical = _native_target(posts, post_id)
            _require((actor, canonical) not in reposted, f"Duplicate native repost of {canonical} by actor {actor}")
            new_post_id = info["new_post_id"]
            _require(posts[new_post_id] == (actor, canonical, None), "OASIS repost row disagrees with trace")
            _require(new_post_id not in repost_post_ids, f"Duplicate platform trace for repost {new_post_id}")
            reposted.add((actor, canonical))
            repost_post_ids.add(new_post_id)
            arguments = (canonical,)
        elif action == "quote_post":
            arguments = (info["quoted_id"], posts[info["new_post_id"]][2])
        elif action == "create_post":
            arguments = (info["content"],)
        elif action == "like_post":
            arguments = (info["post_id"],)
        elif action == "follow":
            arguments = (follows[info["follow_id"]],)
        else:
            arguments = (json.dumps(info, sort_keys=True),)
        action_key = key, action, arguments
        _require(action_key not in action_keys, f"Duplicate {action} by actor {actor} at step {step}")
        action_keys.add(action_key)
        actions[key].append((action, info))
        action_counts[action] += 1

    expected_initial = [(post.get("poster_agent_id", 0), post.get("content", "")) for post in initial_posts]
    _require(sorted(actual_initial) == sorted(expected_initial), "OASIS initial posts differ from matched inputs")
    if any(key in config for key in ("prospective_benchmark", "retrospective_benchmark")):
        missing = sorted(scheduled.keys() - feeds.keys())
        _require(not missing, f"Missing benchmark feed receipts for (step, actor) {missing}")
    _require(repost_post_ids == {post_id for post_id, (_, parent, quote) in posts.items()
                                if parent is not None and quote is None},
             "OASIS contains a native repost missing from the execution trace")
    if "prescience" in config:
        controlled = _audit_decisions(
            run_dir, config, scheduled, initial_seen, feeds, actions, posts, include_replay=include_replay,
        )
    else:
        controlled = {}
    forecast = {}
    if "forecast" in config:
        belief_report = controlled.get("belief_forecast", {})
        snapshots = ({row["actor_id"]: row for row in belief_report["actors"]}
                     if belief_report.get("policy") == "forecast_update" else None)
        with closing(sqlite3.connect(db_uri, uri=True)) as db:
            forecast["forecast"] = audit_ballots(
                run_dir / BALLOT_FILE, ForecastConfig.from_simulation_config(config), db, forecast_steps,
                beliefs=snapshots,
            )
    return {
        "activations": len(scheduled),
        "feed_refreshes": len(feeds),
        "initial_posts": len(actual_initial),
        "observed_reposts": len(reposted),
        "platform_actions": dict(sorted(action_counts.items())),
        **controlled,
        **forecast,
    }


def _native_target(posts, post_id):
    _, parent, quote = posts[post_id]
    return parent if parent is not None and quote is None else post_id


def _agrees(recorded, recomputed) -> bool:
    if isinstance(recomputed, tuple):
        return isinstance(recorded, list) and len(recorded) == len(recomputed) and all(
            _agrees(left, right) for left, right in zip(recorded, recomputed, strict=True)
        )
    if isinstance(recomputed, dict):
        return isinstance(recorded, dict) and recorded.keys() == recomputed.keys() and all(
            _agrees(recorded[key], value) for key, value in recomputed.items()
        )
    if type(recomputed) is float:
        return type(recorded) in (int, float) and math.isclose(recorded, recomputed, rel_tol=0, abs_tol=1e-12)
    return type(recorded) is type(recomputed) and recorded == recomputed


def _audit_decisions(run_dir, config, scheduled, seen, feeds, actions, posts, *, include_replay) -> dict:
    settings = PrescienceTwitterConfig.from_simulation_config(config)
    records = defaultdict(list)
    initial_observations = set()
    lines = (run_dir / "prescience_actions.jsonl").read_text(encoding="utf-8").splitlines()
    for line in lines:
        entry = json.loads(line)
        actor, event = entry["actor_id"], entry["event"]
        if event == "initial_observation":
            observation = actor, entry["post_id"], entry["source_id"]
            _require(observation not in initial_observations, "Duplicate initial observation")
            initial_observations.add(observation)
        else:
            records[entry["round_number"], actor].append(entry)

    expected_initial = {
        (actor, post_id, source_id)
        for actor, source_id in settings.source_assignments.items()
        for post_id in seen[actor]
    }
    _require(initial_observations == expected_initial, "Initial source observations disagree with OASIS")
    _require(set(records) == {(round_number, actor) for (_, actor), round_number in scheduled.items()},
             "Controller trace does not match the activation schedule")

    source_posts = {post_id: source_id for _, post_id, source_id in expected_initial}
    initial_sources = settings.source_assignments.copy()
    seen = defaultdict(set)
    for actor, post_id, _ in expected_initial:
        seen[actor].add(post_id)
    actor_ids = {actor for _, actor in scheduled}
    states = {actor: settings.create_actor_state(actor) for actor in actor_ids}
    beliefs = None
    bayesian_beliefs = None
    encoded_beliefs = None
    trusted_beliefs = None
    checkpoints = {}
    comparison = config["prescience"].get("bayesian_comparison")
    if comparison is not None:
        _require(settings.belief is not None and settings.belief.bayesian is None and settings.belief.forecast_update is None,
                 "Bayesian comparison requires an existing belief policy as its control")
    if settings.belief is not None:
        saved = json.loads((run_dir / BALLOT_FILE).read_bytes())
        starting = saved["phases"]["pre_discussion"]
        beliefs = beliefs_from_ballots(settings.belief, starting)
        if comparison is not None:
            policy = BayesianBeliefSettings.from_config(comparison, set(settings.belief.signals))
            fixed = replace(policy, encoder=None, dynamic_trust=None)
            bayesian_beliefs = beliefs_from_ballots(replace(settings.belief, bayesian=fixed), starting)
            if policy.encoder is not None:
                encoded_beliefs = beliefs_from_ballots(
                    replace(settings.belief, bayesian=replace(policy, dynamic_trust=None)), starting,
                )
            if policy.dynamic_trust is not None:
                trusted_beliefs = beliefs_from_ballots(
                    replace(settings.belief, bayesian=replace(policy, encoder=None)), starting,
                )
        initial, journal_rounds = read_journal(run_dir / JOURNAL_DIR)
        _require(initial["payload"]["actors"] == _belief_checkpoint(beliefs), "Journal starting ballots disagree with OASIS")
        remaining_by_round = Counter(scheduled.values())
    controllers = {
        actor: ActionController(actor, settings.baseline, seed=settings.seed, beta=settings.beta)
        for actor in actor_ids
    } if settings.ranking is None else {}
    succeeded = defaultdict(set)
    quoted = defaultdict(set)
    forecast_score_ranking = settings.ranking is not None and settings.ranking.forecast_scores is not None
    replay = []
    attempts = 0
    rejected = 0
    fallbacks = 0
    opportunities = 0
    source_reposts = Counter()
    for (step, actor), round_number in scheduled.items():
        label = f"actor {actor}, round {round_number}"
        entries = records[round_number, actor]
        _require([entry["event"] for entry in entries] == ["feed_observation", "decision", "result"],
                 f"Expected one observation, decision, and outcome for {label}")
        feed, decision, outcome = entries
        feed_post_ids = feeds.get((step, actor), [])
        _require(feed["post_ids"] == feed_post_ids, f"Feed trace disagrees with OASIS for {label}")
        source_ids = []
        for post_id in feed_post_ids:
            _, original, _ = posts[post_id]
            parent = posts.get(original)
            parent_original = parent[1] if parent is not None else None
            source_id = source_posts.get(post_id) or source_posts.get(original) or source_posts.get(parent_original)
            if source_id is not None:
                source_ids.append(source_id)
        _require(feed["source_ids"] == source_ids, f"Feed sources disagree with OASIS post lineage for {label}")
        initial = initial_sources.pop(actor, None)
        if initial is not None:
            source_ids.insert(0, initial)
        state = states[actor].activate(
            round_number, ((source_id, settings.source_readouts[source_id]) for source_id in source_ids),
        )
        for field, value in asdict(state).items():
            _require(_agrees(decision["state"][field], value), f"Replay mismatch in state.{field} for {label}")

        seen[actor].update(feed_post_ids)
        observed = []
        for post_id in seen[actor]:
            author, parent, quote = posts[post_id]
            observed.append(ObservedPost(post_id, author, parent if quote is None else None))
        candidates = eligible_evidence(
            actor, observed, source_posts, settings.source_assignments.get(actor), succeeded[actor],
            quoted_targets=quoted[actor] if forecast_score_ranking else frozenset(),
        ) if include_replay or settings.ranking is not None else ()
        if settings.ranking is None:
            recomputed = controllers[actor].decide(
                state.state_after, observed_posts=observed, reposted_target_ids=succeeded[actor],
            )
        else:
            recomputed, evidence = settings.ranking.decide(actor, round_number, state.decayed_state, candidates)
            _require(_agrees(decision.get("evidence"), asdict(evidence)), f"Replay mismatch in evidence ranking for {label}")
            opportunities += evidence.opportunity
        if beliefs is not None:
            update = beliefs[actor].observe(source_ids)
            _require(decision.get("belief") == update, f"Replay mismatch in actor belief for {label}")
            _require(decision.get("fork_candidates") == [asdict(c) for c in candidates], f"Fork candidates differ for {label}")
            if bayesian_beliefs is not None:
                bayesian_beliefs[actor].observe(source_ids)
            if encoded_beliefs is not None:
                encoded_beliefs[actor].observe(source_ids)
            if trusted_beliefs is not None:
                trusted_beliefs[actor].observe(source_ids)
            remaining_by_round[round_number] -= 1
            if remaining_by_round[round_number] == 0:
                checkpoints[round_number] = _belief_checkpoint(beliefs)
        repost = decision["repost"]
        _require(_agrees(repost["actor_id"], actor), f"Decision attributed to the wrong actor for {label}")
        recorded_fields = asdict(recomputed)
        _require(_agrees(repost["target"], recorded_fields["target"]), f"Invalid observed target for {label}")
        for field in ("activation", "probability"):
            _require(_agrees(repost[field], recorded_fields[field]), f"Replay mismatch in repost.{field} for {label}")
        draw = repost["draw"]
        _require(type(draw) is type(recomputed.draw) and draw == recomputed.draw,
                 f"Replay mismatch in repost.draw for {label}")
        _require((draw is not None and draw < repost["probability"]) == recomputed.should_repost,
                 f"Recorded probability crosses the recomputed repost threshold for {label}")
        executed = actions[step, actor]
        successful_repost = False
        if recomputed.should_repost:
            attempts += 1
            target = recomputed.target
            target_id = target.post_id
            _require(outcome["action"] == "repost" and outcome["post_id"] == target_id,
                     f"Winning gate dispatched the wrong action for {label}")
            result = outcome["result"]
            expected = []
            if result["success"]:
                expected = [("repost", {"reposted_id": target_id, "new_post_id": result["post_id"]})]
                succeeded[actor].add(target.native_target_id)
                successful_repost = True
                if settings.ranking is not None:
                    source_reposts[evidence.selected_source_id] += 1
            else:
                rejected += 1
            _require(executed == expected, f"Native attempt disagrees with platform actions for {label}")
        else:
            fallbacks += 1
            _require(outcome["action"] == "llm_fallback" and all(action != "repost" for action, _ in executed),
                     f"LLM fallback executed native repost for {label}")
        if forecast_score_ranking:
            quoted[actor].update(posts[info["new_post_id"]][1] for action, info in executed if action == "quote_post")
        if include_replay:
            replay.append(ReplayedActivation(step, tuple(feed_post_ids), state, recomputed, successful_repost, candidates))
    counts = {
        "native_attempts": attempts, "rejected_native_attempts": rejected,
        "llm_fallbacks": fallbacks, "verified_state_updates": len(records),
    }
    if include_replay:
        counts["replay"] = replay
    if beliefs is not None:
        _require([item["payload"]["round"] for item in journal_rounds] == list(checkpoints), "Journal misses a scheduled round")
        events_by_round = defaultdict(list)
        for (round_number, _), entries in sorted(records.items()):
            events_by_round[round_number].extend(entries)
        for item in journal_rounds:
            row = item["payload"]
            round_number = row["round"]
            _require(row["actors"] == checkpoints[round_number] and row["events"] == events_by_round[round_number],
                     f"Journal checkpoint disagrees with execution at round {round_number}")
        head = journal_rounds[-1]["sha256"] if journal_rounds else initial["sha256"]
        counts["belief_forecast"] = {**pooled_beliefs(beliefs), "rounds": len(journal_rounds), "journal_sha256": head}
        if settings.belief.forecast_update is not None:
            counts["belief_forecast"].update(
                policy="forecast_update",
                actors=[{"actor_id": actor, **belief.snapshot()} for actor, belief in sorted(beliefs.items())],
            )
        if bayesian_beliefs is not None:
            counts["bayesian_forecast"] = {
                **pooled_beliefs(bayesian_beliefs), "rounds": len(journal_rounds), "journal_sha256": head,
                "mode": "fixed_feed_replay",
                "profile_config_sha256": fingerprint({key: item for key, item in comparison.items()
                                                       if key not in ("encoder", "dynamic_trust")}),
                "actors": [
                    {"actor_id": actor, "existing_probability_yes": beliefs[actor].probability, **belief.snapshot()}
                    for actor, belief in sorted(bayesian_beliefs.items())
                ],
            }
        if encoded_beliefs is not None:
            counts["actor_encoder_forecast"] = {
                **pooled_beliefs(encoded_beliefs), "rounds": len(journal_rounds), "journal_sha256": head,
                "mode": "fixed_feed_replay", "encoder_sha256": fingerprint(comparison["encoder"]["checkpoint"]),
                "feedback_sha256": fingerprint(comparison["encoder"]["histories"]),
                "variant": comparison["encoder"]["checkpoint"]["variant"],
                "actors": [
                    {"actor_id": actor, "fixed_probability_yes": bayesian_beliefs[actor].probability, **belief.snapshot()}
                    for actor, belief in sorted(encoded_beliefs.items())
                ],
            }
        if trusted_beliefs is not None:
            counts["dynamic_trust_forecast"] = {
                **pooled_beliefs(trusted_beliefs), "rounds": len(journal_rounds), "journal_sha256": head,
                "mode": "fixed_feed_replay", "feedback_sha256": fingerprint(comparison["dynamic_trust"]),
                "actors": [
                    {"actor_id": actor, "fixed_probability_yes": bayesian_beliefs[actor].probability, **belief.snapshot()}
                    for actor, belief in sorted(trusted_beliefs.items())
                ],
            }
    if settings.ranking is not None:
        counts["evidence_ranking"] = {
            "variant": settings.ranking.variant, "repost_opportunities": opportunities,
            "successful_source_reposts": dict(sorted(source_reposts.items())),
            "readouts_from_source": settings.ranking.readout_sources,
            "protocol": {
                "neural_weight": settings.ranking.neural_weight, "neutral_scale": settings.ranking.neutral_scale,
                "readout_sha256": config.get("multimodal_readouts", {}).get("sha256"),
                "opportunities": {str(actor): sorted(rounds) for actor, rounds in settings.ranking.opportunities.items()},
            },
        }
        if forecast_score_ranking:
            counts["evidence_ranking"]["protocol"]["forecast_scores_sha256"] = settings.ranking.forecast_scores_sha256
        if "forecast" in config:
            forecast = json.loads((run_dir / BALLOT_FILE).read_bytes())
            ballots = forecast["phases"]["post_discussion"]["ballots"]
            observed = Counter(source["observation_id"] for ballot in ballots for source in ballot["observed_sources"])
            cited = Counter(source_id for ballot in ballots for source_id in ballot["supporting_observation_ids"])
            counts["evidence_ranking"].update({
                "actors_reached_by_source": dict(sorted(observed.items())),
                "actors_citing_each_source": dict(sorted(cited.items())),
            })
    return counts


def _belief_checkpoint(beliefs) -> dict:
    return {str(actor): belief.snapshot() for actor, belief in sorted(beliefs.items())}
