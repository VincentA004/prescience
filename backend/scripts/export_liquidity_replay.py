"""Export verified liquidity futures for the Prescience replay browser."""

import argparse
import asyncio
import json
from pathlib import Path

from app.prescience.fork_queue import ForkQueue
from app.prescience.round_journal import fingerprint
from app.prescience.world_ensemble import members
from scripts.run_world_ensemble import QUEUE, REPORT, _status, saved_manifest
from scripts.world_future import verified_world_frames

SOURCE_NAMES = {"rumor": "Liquidity rumor", "reserve-disclosure": "Verified reserve statement"}


def replay_evidence(wrapper):
    payload = wrapper["payload"]
    transition = payload["events"][0]["transition"]
    state = payload["actors"]["simulation"]
    tick = transition["tick"]
    events = transition["events"]
    # Read the actual checked refresh receipts. A public release has no actor
    # sender, even if it only reached one actor or group.
    received = {event["id"]: [] for event in events if event["source_id"] is not None}
    for operation in state["platform_operations"]:
        if operation["tick"] == tick and operation["method"] == "refresh":
            for message in operation["seen"]:
                received[message].append(operation["actor_id"])

    people = {}
    for actor, brain in state["brains"].items():
        report = transition["actors"].get(actor, {})
        people[actor] = {
            "before": report.get("probability_before", brain["probability_yes"]),
            "after": brain["probability_yes"],
            "memory": [{
                "source": entry["evidence"]["id"], "observed": entry["observed_tick"],
                "attended": entry["attended_tick"], "via": entry["via"],
            } for entry in brain["memory"]],
            "remaining_shares": state["budgets"][actor],
        }
    return {
        "tick": tick, "actors": people,
        "events": [{
            "kind": event["kind"], "source": event["source_id"], "sender": event["actor_id"],
            "recipients": received.get(event["id"], []), "outcome": event["outcome"],
        } for event in events],
    }


def replay_frame(wrapper):
    frame = replay_evidence(wrapper)
    payload = wrapper["payload"]
    state = payload["actors"]["simulation"]
    ledger = payload["events"][0]["transition"].get("bank", {})
    decisions = {row["actor_id"]: row for row in ledger.get("decisions", [])}
    for actor, person in frame["actors"].items():
        decision = decisions.get(actor, {})
        person.update(action=decision.get("action"), peers=decision.get("observed_withdrawals", []),
                      fear=state["bank"]["fear"][actor])
    withdrawals = state["bank"]["withdrawals"]
    return {
        **frame,
        "reserve": ledger.get("liquid_reserve", state["scenario"]["bank"]["liquid_reserve"] -
                              sum(row["paid"] for row in withdrawals)),
        "failure": next((row["tick"] for row in withdrawals if row["paid"] < row["requested"]), None),
        "withdrawals": ledger.get("cleared", []),
    }


async def export_ensemble(directory):
    record = saved_manifest(directory)
    manifest = record["manifest"]
    archive = json.loads((directory / REPORT).read_bytes())
    summary = archive["ensemble"]
    checkpoint = manifest["checkpoint"]
    scenario = checkpoint["payload"]["actors"]["simulation"]["scenario"]
    if (archive["manifest_sha256"] != record["sha256"]
            or archive["ensemble_sha256"] != fingerprint(summary)
            or summary["mode"] != "bank_failure" or manifest["intervention"] is None
            or "round" not in checkpoint["payload"]):
        raise ValueError("Use a verified liquidity ensemble forked after a committed simulation tick")
    roster = list(members(manifest))
    by_job = {row["job_id"]: row for row in summary["members"]}
    queue = ForkQueue(directory / QUEUE)
    rows = _status(queue, [item["id"] for item in roster], include_results=True)
    frames, by_digest, futures = [], {}, []

    def frame_id(wrapper):
        frame = replay_frame(wrapper)
        # Events within one tick are displayed in stable sender and source order.
        # Individual actor histories and withdrawal clearing order stay intact.
        frame["events"].sort(key=lambda event: (event["kind"], event["sender"] or "", event["source"] or ""))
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
        if result["journal_sha256"] != entry["journal_sha256"] or result["world_outcome"] != entry["value"]:
            raise ValueError(f"Future {identifier} disagrees with the archived report")
        rounds = await verified_world_frames(member["job"], result)
        futures.append({
            "pair": member["pair"] + 1,
            "arm": member["arm"],
            "outcome": result["world_outcome"],
            "failure": result["bank"]["failed_at"],
            "frames": [shared, *(frame_id(frame) for frame in rounds)],
        })
    return {
        "version": 2,
        "platform": manifest["platform"],
        "intervention": manifest["intervention"],
        "pairs": manifest["count"],
        "actors": {actor: {"role": spec.get("role", ""), "prior": spec["prior_yes"]}
                   for actor, spec in scenario["actors"].items()},
        "followers": scenario["followers"],
        "sources": {row["id"]: {"name": SOURCE_NAMES.get(row["id"], row["claim"]),
                                 "origin": row["origin"], "text": row["content"]}
                    for row in scenario["evidence"]},
        "futures": futures,
        "frames": frames,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay = asyncio.run(export_ensemble(args.ensemble))
    # Keep each archival record inspectable without turning the file into
    # thousands of pretty-printed actor snapshots.
    arrays = ("futures", "frames")
    encode = json.JSONEncoder(separators=(",", ":"), allow_nan=False).encode
    with args.output.open("w", encoding="utf-8") as output:
        header = {key: value for key, value in replay.items() if key not in arrays}
        output.write(encode(header)[:-1])
        for key in arrays:
            output.write(f',\n"{key}":[\n')
            output.write(",\n".join(map(encode, replay[key])))
            output.write("\n]")
        output.write("\n}\n")
