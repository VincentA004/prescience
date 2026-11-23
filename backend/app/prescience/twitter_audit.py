"""Audit a matched Twitter run against its inputs and OASIS records."""

import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .forecast import BALLOT_FILE, ForecastConfig, audit_ballots


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_run(run_dir: Path, config: dict) -> dict:
    """Verify the schedule, repost provenance, and duplicate-free execution."""
    run_dir = run_dir.resolve()
    initial_posts = config.get("event_config", {}).get("initial_posts", [])
    initial_step = step = int(bool(initial_posts))
    scheduled = {}
    expected_activations = []
    for round_number, actors in enumerate(config["activation_schedule"]):
        expected_activations.append({"round_number": round_number, "step": step, "actor_ids": actors})
        if actors:
            scheduled.update({(step, actor): round_number for actor in actors})
            step += 1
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
        forecast = {}
        if "forecast" in config:
            forecast["forecast"] = audit_ballots(
                run_dir / BALLOT_FILE, ForecastConfig.from_simulation_config(config), db, (initial_step, step),
            )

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
    _require(repost_post_ids == {post_id for post_id, (_, parent, quote) in posts.items()
                                if parent is not None and quote is None},
             "OASIS contains a native repost missing from the execution trace")
    if "prescience" in config:
        controlled = _audit_decisions(run_dir, config, scheduled, initial_seen, feeds, actions, posts)
    else:
        controlled = {}
    return {
        "activations": len(scheduled),
        "initial_posts": len(actual_initial),
        "observed_reposts": len(reposted),
        "platform_actions": dict(sorted(action_counts.items())),
        **controlled,
        **forecast,
    }


def _native_target(posts, post_id):
    _, parent, quote = posts[post_id]
    return parent if parent is not None and quote is None else post_id


def _audit_decisions(run_dir, config, scheduled, seen, feeds, actions, posts) -> dict:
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
        (post.get("poster_agent_id", 0), post_id, post["source_id"])
        for post in config.get("event_config", {}).get("initial_posts", []) if "source_id" in post
        for post_id in seen[post.get("poster_agent_id", 0)]
    }
    _require(initial_observations == expected_initial, "Initial source observations disagree with OASIS")
    _require(set(records) == {(round_number, actor) for (_, actor), round_number in scheduled.items()},
             "Controller trace does not match the activation schedule")

    # The controller starts with the tagged source posts, then learns via feeds.
    seen = defaultdict(set)
    for actor, post_id, _ in expected_initial:
        seen[actor].add(post_id)
    succeeded = defaultdict(set)
    attempts = 0
    rejected = 0
    fallbacks = 0
    beta = config["prescience"].get("beta", 1.0)
    for (step, actor), round_number in scheduled.items():
        label = f"actor {actor}, round {round_number}"
        entries = records[round_number, actor]
        _require([entry["event"] for entry in entries] == ["feed_observation", "decision", "result"],
                 f"Expected one observation, decision, and outcome for {label}")
        feed, decision, outcome = entries
        _require(feed["post_ids"] == feeds.get((step, actor), []), f"Feed trace disagrees with OASIS for {label}")
        seen[actor].update(feed["post_ids"])
        repost = decision["repost"]
        _require(repost["actor_id"] == actor, f"Decision attributed to the wrong actor for {label}")
        target = repost["target"]
        candidates = [
            post_id for post_id in seen[actor]
            if posts[post_id][0] != actor and _native_target(posts, post_id) not in succeeded[actor]
        ]
        target_id = target["post_id"] if target else None
        _require(target_id == max(candidates, default=None), f"Invalid observed target for {label}")
        if target:
            author, parent, quote = posts[target_id]
            _require((target["author_id"], target["native_repost_of"]) == (author, parent if quote is None else None),
                     f"Repost target metadata disagrees with OASIS for {label}")
        probability, draw = repost["probability"], repost["draw"]
        _require(0 <= probability <= 1, f"Invalid repost probability for {label}")
        if beta == 0:
            _require(math.isclose(probability, 0.20, rel_tol=0, abs_tol=1e-12), f"β=0 threshold changed for {label}")
        _require(draw is None if target is None else draw is not None and 0 <= draw < 1,
                 f"Draw and target disagree for {label}")
        executed = actions[step, actor]
        if draw is not None and draw < probability:
            attempts += 1
            _require(outcome["action"] == "repost" and outcome["post_id"] == target_id,
                     f"Winning gate dispatched the wrong action for {label}")
            result = outcome["result"]
            expected = []
            if result["success"]:
                expected = [("repost", {"reposted_id": target_id, "new_post_id": result["post_id"]})]
                succeeded[actor].add(_native_target(posts, target_id))
            else:
                rejected += 1
            _require(executed == expected, f"Native attempt disagrees with platform actions for {label}")
        else:
            fallbacks += 1
            _require(outcome["action"] == "llm_fallback" and all(action != "repost" for action, _ in executed),
                     f"LLM fallback executed native repost for {label}")
    return {"native_attempts": attempts, "rejected_native_attempts": rejected, "llm_fallbacks": fallbacks}
