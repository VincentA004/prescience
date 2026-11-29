"""Export every audited future in a saved forecast ensemble."""

import argparse
import asyncio
import json
from pathlib import Path

from app.prescience.fork_queue import ForkQueue
from app.prescience.round_journal import fingerprint
from app.prescience.state_engine import EMOTIONS
from app.prescience.world_ensemble import members
from scripts.export_liquidity_replay import replay_evidence
from scripts.run_tribe_clips import write_json
from scripts.run_world_ensemble import QUEUE, REPORT, _status, saved_manifest
from scripts.world_future import verified_world_frames


def forecast_frame(wrapper):
    payload = wrapper["payload"]
    transition = payload["events"][0]["transition"]
    frame = replay_evidence(wrapper)
    state = payload["actors"]["simulation"]
    actions = {row["actor_id"]: row for row in transition["actions"]}
    for actor, person in frame["actors"].items():
        report = transition["actors"].get(actor, {})
        person.update(
            attention=report.get("attention", []),
            effects=report.get("effects", []),
            affect=dict(zip(EMOTIONS, state["brains"][actor]["affect"], strict=True)),
            sharing=actions.get(actor),
        )
        if "local_forecast" in report:
            person["local_forecast"] = report["local_forecast"]
    return {
        **frame,
        "probability": transition["probability_yes"],
        "direct_source": (transition.get("event_forecast") or {}).get("direct_source_id"),
    }


async def export_forecast_replay(ensemble):
    record = saved_manifest(ensemble)
    manifest = record["manifest"]
    archive = json.loads((ensemble / REPORT).read_bytes())
    summary = archive["ensemble"]
    if (summary["mode"] != "forecast" or archive["manifest_sha256"] != record["sha256"]
            or archive["ensemble_sha256"] != fingerprint(summary)
            or "round" not in manifest["checkpoint"]["payload"]):
        raise ValueError("Expected a verified forecast ensemble with a committed checkpoint")

    checkpoint = manifest["checkpoint"]
    scenario = checkpoint["payload"]["actors"]["simulation"]["scenario"]
    roster = list(members(manifest))
    by_job = {row["job_id"]: row for row in summary["members"]}
    if {member["id"] for member in roster} != by_job.keys():
        raise ValueError("The report does not cover the complete forecast ensemble")
    queue = ForkQueue(ensemble / QUEUE)
    rows = _status(queue, [member["id"] for member in roster], include_results=True)
    frames, by_digest, futures = [], {}, []

    def frame_id(wrapper):
        frame = forecast_frame(wrapper)
        digest = fingerprint(frame)
        if digest not in by_digest:
            by_digest[digest] = len(frames)
            frames.append(frame)
        return by_digest[digest]

    shared = frame_id(checkpoint)
    for member, row in zip(roster, rows, strict=True):
        identifier = member["id"]
        if row is None or row["state"] != "done":
            raise ValueError(f"Future {identifier} is not committed")
        result = row["result"]
        entry = by_job[identifier]
        if result["journal_sha256"] != entry["journal_sha256"] or result["probability_yes"] != entry["value"]:
            raise ValueError(f"Future {identifier} disagrees with the archived report")
        rounds = await verified_world_frames(member["job"], result)
        futures.append({
            "number": len(futures) + 1,
            "pair": member["pair"] + 1,
            "arm": member["arm"],
            "seed": str(result["seed"]),
            "job_id": identifier,
            "journal_sha256": result["journal_sha256"],
            "probability": result["probability_yes"],
            "frames": [shared, *(frame_id(frame) for frame in rounds)],
        })
    return {
        "event_id": scenario["forecast"]["event_id"],
        "checkpoint_sha256": checkpoint["sha256"],
        "ensemble_sha256": archive["ensemble_sha256"],
        "actors": {actor: {"role": spec.get("role", ""), "prior": spec["prior_yes"]}
                   for actor, spec in scenario["actors"].items()},
        "followers": scenario["followers"],
        "frames": frames,
        "futures": futures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, asyncio.run(export_forecast_replay(args.ensemble)))
