"""Compare human-rated moment selection and native reposts in matched OASIS worlds."""

import argparse
import asyncio
import json
import sys
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.round_journal import fingerprint, read_journal
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_simulation import JOURNAL, audit, run

ARMS = ("media", "tribe", "shuffled")
EARLY = ("analyst", "editor")
NETWORK = {
    "analyst": ["subscriber", "observer"], "editor": ["subscriber", "moderator"],
    "observer": ["subscriber", "moderator"], "moderator": ["resident"], "subscriber": ["resident"], "resident": [],
}
WEIGHTS = {"analyst": 0.8, "editor": 0.6, "observer": 0.7, "moderator": 0.6, "subscriber": 0.5, "resident": 0.4}


def scenario(video, duration, scores, arm, receipt):
    ids = [f"moment-{i + 1}" for i in range(len(scores))]
    sources = []
    readouts = {}
    for i, (source, score) in enumerate(zip(ids, scores, strict=True)):
        start = i * duration
        original = video["start"] + start
        content = (f"Excerpt at {original}–{original + duration} seconds in TVSum video {video['video_id']}. "
                   f"https://www.youtube.com/watch?v={video['video_id']}&t={original}s")
        # Moments have separate attention slots. They are descriptions of media, with no outcome probability.
        sources.append({"id": source, "claim": f"{video['video_id']}/{original}",
                        "origin": video["video_id"], "content": content})
        readouts[source] = {"clip_sha256": video["sha256"], "content_sha256": sha256(content.encode()).hexdigest(),
                           "start_seconds": start, "end_seconds": start + duration,
                           "score": max(0.0, min(1.0, 0.5 + score / 4))}
    return {
        "version": 1, "seed": 1904,
        "forecast": {"event_id": video["video_id"], "question": "Will the external event resolve Yes?"},
        "actors": {name: {"group": "first-viewers" if name in EARLY else "community",
                          "prior_yes": 0.5, "share_budget": 1,
                          "profile": {"attention_slots": 1, "share_threshold": 0.35}}
                   for name in NETWORK},
        "followers": NETWORK, "evidence": sources,
        "events": [{"tick": 0, "kind": "release", "source_id": key, "audience": list(EARLY)} for key in ids],
        "media_attention": {"method": arm, "artifact_sha256": receipt, "actor_weights": WEIGHTS, "sources": readouts},
    }


async def one(config, folder):
    folder.mkdir()
    scenario_path = folder / "scenario.json"
    write_json(scenario_path, config)
    target = folder / "world"
    result = await run(Namespace(command="run", scenario=scenario_path, platform="oasis",
                                 policy="state", through=2, output=target))
    proof = await audit(target)
    _, rounds = read_journal(target / JOURNAL)
    ticks = [round_["payload"]["events"][0]["transition"] for round_ in rounds]
    first = {actor: ticks[0]["actors"][actor]["attended_source_ids"][0] for actor in EARLY}
    reposts = [{"actor": event["actor_id"], "source": event["source_id"], "tick": tick["tick"]}
               for tick in ticks for event in tick["events"] if event["kind"] == "share"]
    if len(reposts) != result["platform_operations"].get("repost", 0) or {actor for actor in first} != set(EARLY):
        raise ValueError("The OASIS receipts disagree with the replay")
    if result["probability_yes"] != 0.5:
        raise ValueError("Salience-only excerpts unexpectedly changed a forecast")
    return {"first_attention": first, "reposts": reposts, "journal_sha256": proof["journal_sha256"],
            "forecast_yes": result["probability_yes"]}


def evaluate(replays, ratings):
    # Score only after running all worlds. Human ratings never enter a scenario.
    per_video = []
    for video_id, replay in replays.items():
        labels = {f"moment-{i + 1}": value for i, value in enumerate(ratings[video_id])}
        top = max(labels.values())
        results = {}
        for arm, artifact in replay.items():
            first = list(artifact["first_attention"].values())
            reposts = [row["source"] for row in artifact["reposts"]]
            if not reposts:
                raise ValueError(f"The demo needs a native repost for {video_id}/{arm}")
            results[arm] = {**artifact, "first_attention_rating": fmean(labels[source] for source in first),
                            "first_attention_top_match": fmean(labels[source] == top for source in first),
                            "repost_rating": fmean(labels[source] for source in reposts)}
        per_video.append({"video_id": video_id, "arms": results})
    n = len(per_video)
    samples = np.random.default_rng(4221).integers(n, size=(4000, n))
    metrics = ("first_attention_rating", "first_attention_top_match", "repost_rating")
    means = {arm: {key: fmean(row["arms"][arm][key] for row in per_video) for key in metrics} for arm in ARMS}
    differences = {}
    for control in ("media", "shuffled"):
        differences[control] = {}
        for key in metrics:
            delta = np.array([row["arms"]["tribe"][key] - row["arms"][control][key] for row in per_video])
            differences[control][key] = {"delta": float(delta.mean()), "paired_video_bootstrap_95_interval":
                                         np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist()}
    return {
        "videos": n, "worlds": n * len(ARMS), "means": means, "tribe_minus": differences, "per_video": per_video,
        "native_reposts": {arm: sum(len(replay[arm]["reposts"]) for replay in replays.values()) for arm in ARMS},
        "changed_first_attention_vs_media": sum(replay["tribe"]["first_attention"] != replay["media"]["first_attention"]
                                               for replay in replays.values()),
    }


async def replay(study, readouts_path, output):
    manifest_path = study / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    artifact = json.loads(readouts_path.read_bytes())
    file_hash = sha256_file(readouts_path)
    if artifact["inference"]["manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("Attention readouts do not match the excerpt manifest")
    output.mkdir(parents=True, exist_ok=False)
    replays = {}
    for video in manifest["videos"]:
        key = video["video_id"]
        folder = output / key
        folder.mkdir()
        configs = {arm: scenario(video, manifest["window_seconds"], artifact["replay_readouts"][arm][key], arm, file_hash)
                   for arm in ARMS}
        if len({fingerprint({k: v for k, v in config.items() if k != "media_attention"})
                for config in configs.values()}) != 1:
            raise ValueError("Comparison changed the world outside its media attention policy")
        replays[key] = {arm: await one(config, folder / arm) for arm, config in configs.items()}
    ratings_path = study / "ratings.json"
    if artifact["ratings_sha256"] != sha256_file(ratings_path):
        raise ValueError("Human ratings differ from the frozen copy")
    result = evaluate(replays, json.loads(ratings_path.read_bytes()))
    report = {"design": "Matched OASIS worlds with six actors and three ticks per excerpt. Only attention scores "
                        "vary. Human ratings measure summary importance. There is no scored market evidence.",
              "readout_sha256": file_hash, "fresh_transfer": artifact["training_inference"] is not None, **result}
    write_json(output / "report.json", report)
    return {key: value for key, value in report.items() if key != "per_video"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("study", "readouts", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(replay(args.study, args.readouts, args.output)), indent=2))
