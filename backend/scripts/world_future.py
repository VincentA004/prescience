"""Execute and verify deterministic state-policy continuations of saved worlds."""

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from app.prescience.kalshi_benchmark import utc_time
from app.prescience.round_journal import RoundJournal, fingerprint, initial_payload, round_payload
from app.prescience.world_oasis import WorldOasis
from app.prescience.world_simulation import WorldSimulation
from scripts.run_world_simulation import JOURNAL, now_utc, summarize, write_json

JOB_FIELDS = {"kind", "protocol", "checkpoint", "seed", "through", "platform", "intervention"}


def _start(job):
    if (not isinstance(job, dict) or job.keys() != JOB_FIELDS or job["kind"] != "world_future"
            or type(job["protocol"]) is not int or job["protocol"] != 1 or job["platform"] not in ("memory", "oasis")):
        raise ValueError("Unsupported world future job")
    checkpoint = job["checkpoint"]
    frame = checkpoint["payload"]
    if checkpoint["sha256"] != fingerprint(frame):
        raise ValueError("Parent checkpoint digest disagrees with its payload")
    snapshot = frame["actors"]["simulation"]
    simulation = WorldSimulation.from_snapshot(snapshot)
    tick = simulation.world.tick
    if ("round" in frame and frame["round"] != tick) or ("round" not in frame and frame.get("version") != 1):
        raise ValueError("Parent checkpoint is not a committed world boundary")
    if type(job["through"]) is not int or job["through"] <= tick:
        raise ValueError("Future horizon must end after the parent checkpoint")
    cutoff = simulation.scenario["forecast"].get("source_cutoff_at")
    if simulation.forecaster is not None and cutoff and utc_time(cutoff) > utc_time(now_utc()):
        raise ValueError("The event forecast evidence cutoff is in the future")
    simulation.fork_future(job["seed"])
    intervention = None
    if job["intervention"] is not None:
        policy = job["intervention"]
        if (not isinstance(policy, dict) or policy.keys() != {"source_id", "audience", "tick"}
                or not isinstance(policy["audience"], list) or type(policy["tick"]) is not int
                or not tick < policy["tick"] <= job["through"]):
            raise ValueError("A future intervention requires a source, audience, and tick inside the horizon")
        event = simulation.intervene(policy["source_id"], tuple(policy["audience"]), policy["tick"])
        intervention = {"source_id": event.source_id, "audience": list(event.audience), "tick": event.tick,
                        "event_id": event.event_id}
    return simulation, {"platform": job["platform"], "policy": "state", "started_at": None,
                        "timing": "hypothetical_replay", "intervention": intervention,
                        "model_name": None, "model_digest": None, "future_seed": job["seed"],
                        "parent": {"checkpoint_sha256": checkpoint["sha256"], "tick": tick}}


async def _simulate(job, database=None, *, retain_frames=False):
    simulation, settings = _start(job)
    initial = initial_payload({"simulation": simulation.snapshot(), "run": settings})
    initial_sha = fingerprint(initial)
    rounds = []
    head = initial_sha
    proof = []
    async with AsyncExitStack() as stack:
        platform = None
        if database is not None:
            platform = await stack.enter_async_context(WorldOasis(database, simulation.platform_actors))
            await simulation.replay_platform(platform)
        while simulation.world.tick < job["through"] and simulation.world.outcome is None:
            transition = await simulation.step(platform)
            state = simulation.snapshot()
            data = round_payload(transition["tick"], [{"actor_id": "world", "transition": transition}],
                                 {"simulation": state, "committed_at": None}, head)
            head = fingerprint(data)
            if retain_frames:
                rounds.append({"sha256": head, "payload": data})
            proof.append({"tick": transition["tick"], "transition_sha256": fingerprint(transition),
                          "state_sha256": fingerprint(state)})
    report = simulation.report()
    result = {"job_sha256": fingerprint(job), "checkpoint_sha256": settings["parent"]["checkpoint_sha256"],
              "seed": job["seed"], "platform": job["platform"], "intervention": settings["intervention"],
              "through_tick": report["through_tick"], "world_outcome": report["world_outcome"],
              "probability_yes": report["probability_yes"], "journal_sha256": head,
              "replay": {"initial_sha256": initial_sha, "rounds": proof}}
    if "bank" in report:
        result["bank"] = report["bank"]
    return result, {"sha256": initial_sha, "payload": initial}, rounds


def execute_world_future(job: dict) -> dict:
    """Run the job in an isolated world and return retry-stable results and hashes."""
    async def run_job():
        if job["platform"] == "memory":
            result, _, _ = await _simulate(job)
            return result
        with TemporaryDirectory(prefix="prescience-world-future-") as work:
            result, _, _ = await _simulate(job, Path(work) / "oasis.db")
            return result

    return asyncio.run(run_job())


def _assert_verified(claimed, expected):
    if fingerprint(claimed) != fingerprint(expected):
        raise ValueError("Worker result disagrees with independent world future replay")


async def verify_world_future(job: dict, result: dict) -> dict:
    """Independently recompute the seeded state and check every committed transition."""
    expected, _, _ = await _simulate(job)
    _assert_verified(result, expected)
    return expected


async def materialize_world_future(job: dict, result: dict, output: Path) -> dict:
    """Re-create a verified worker future as an ordinary, inspectable world run."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".world-future-", dir=output.parent) as work:
        run = Path(work) / "run"
        run.mkdir()
        database = run / "oasis.db" if job["platform"] == "oasis" else None
        computed, initial, rounds = await _simulate(job, database, retain_frames=True)
        _assert_verified(result, computed)
        journal = RoundJournal(run / JOURNAL, initial["payload"]["actors"])
        for row in rounds:
            payload = row["payload"]
            journal.append(payload["round"], payload["events"], payload["actors"])
        if journal.head != result["journal_sha256"]:
            raise RuntimeError("Reconstructed journal disagrees with the verified world future")
        report = summarize(initial, rounds)
        write_json(run / "report.json", report)
        run.rename(output)
    return report
