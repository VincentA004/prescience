"""Run, resume, score, or replay an ensemble of local Prescience futures."""

import argparse
import asyncio
import fcntl
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event, Thread

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.forecast_report import binary_brier, read_resolution
from app.prescience.fork_queue import ForkQueue, STATUS_BATCH_LIMIT
from app.prescience.round_journal import fingerprint
from app.prescience.world_ensemble import aggregate, members, plan
from scripts.run_tribe_clips import write_json
from scripts.run_world_simulation import audit, checkpoint, load_run
from scripts.world_future import execute_world_future, materialize_world_future, verify_world_future

QUEUE = "futures.sqlite3"
MANIFEST = "manifest.json"
REPORT = "report.json"


def _renew(queue, job, seconds, done):
    while not done.wait(seconds / 3):
        if not queue.renew(job["id"], job["token"], seconds):
            return


def _worker(database, lease, stop):
    queue = ForkQueue(database)
    parent = mp.parent_process()
    name = f"local-{os.getpid()}"
    with stop, redirect_stdout(sys.stderr):
        while not stop.poll() and (parent is None or parent.is_alive()):
            job = queue.claim(name, lease)
            if job is None:
                stop.poll(0.1)
                continue
            done = Event()
            heartbeat = Thread(target=_renew, args=(queue, job, lease, done), daemon=True)
            heartbeat.start()
            try:
                try:
                    result = {"result": execute_world_future(job["payload"])}
                except Exception as error:
                    result = {"error": f"{type(error).__name__}: {error}"}
                queue.finish(job["id"], job["token"], **result)
            finally:
                done.set()
                heartbeat.join()


def _status(queue, identifiers, *, include_results=False):
    for index in range(0, len(identifiers), STATUS_BATCH_LIMIT):
        yield from queue.status_many(identifiers[index:index + STATUS_BATCH_LIMIT], include_results=include_results)


def enqueue(queue, roster):
    for item in roster:
        if queue.submit(item["job"]) != item["id"]:
            raise ValueError("Failed to enqueue the declared future")


def collect(queue, identifiers, output, *, workers, lease, timeout):
    if not 1 <= workers <= 32 or not 0.1 <= lease <= 600 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Use 1 to 32 workers, a supported lease, and a positive finite timeout")
    workers = min(workers, len(identifiers))
    ctx = mp.get_context("spawn")
    active = {}
    progress_path = output / "progress.json"
    previous_progress = json.loads(progress_path.read_bytes()) if progress_path.exists() else None
    restarts = previous_progress["worker_restarts"] if previous_progress else 0
    started = time.monotonic()
    try:
        while True:
            statuses = list(_status(queue, identifiers))
            if any(row is None for row in statuses):
                raise ValueError("The queue is missing a declared future")
            counts = Counter(row["state"] for row in statuses)
            progress = {"total": len(identifiers), "states": dict(counts), "worker_restarts": restarts,
                        "leased": [{"job_id": row["id"], "worker": row["worker"], "attempt": row["attempts"]}
                                   for row in statuses if row["state"] == "leased"]}
            if progress != previous_progress:
                write_json(progress_path, progress)
                previous_progress = progress
            if counts["failed"]:
                failure = next(row for row in statuses if row["state"] == "failed")
                raise RuntimeError(f"Future {failure['id']} exhausted its retries ({failure['error']})")
            if counts["done"] == len(identifiers):
                return list(_status(queue, identifiers, include_results=True)), restarts
            if time.monotonic() - started >= timeout:
                raise TimeoutError("Ensemble timed out. Use resume with the same output directory")
            for process in tuple(active):
                if not process.is_alive():
                    active.pop(process).close()
                    process.join()
                    process.close()
                    restarts += 1
            for _ in range(workers - len(active)):
                receiver, sender = ctx.Pipe(duplex=False)
                try:
                    process = ctx.Process(target=_worker, args=(queue.path, lease, receiver))
                    process.start()
                except BaseException:
                    sender.close()
                    raise
                finally:
                    receiver.close()
                active[process] = sender
            time.sleep(0.12)
    finally:
        for sender in active.values():
            sender.close()
        for process in active:
            process.join(2)
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()


def saved_manifest(output):
    record = json.loads((output / MANIFEST).read_bytes())
    if record["sha256"] != fingerprint(record["manifest"]):
        raise ValueError("The saved ensemble manifest digest is invalid")
    return record


async def _replay(output, item, result):
    destination = output / "replays" / item["id"]
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        if (await audit(destination))["journal_sha256"] != result["journal_sha256"]:
            raise ValueError("A saved replay disagrees with the ensemble result")
    else:
        await materialize_world_future(item["job"], result, destination)
    return str(destination.relative_to(output))


async def run_batch(args, manifest_record):
    manifest = manifest_record["manifest"]
    roster = list(members(manifest))
    queue = ForkQueue(args.output / QUEUE)
    enqueue(queue, roster)
    rows, restarts = collect(queue, [item["id"] for item in roster], args.output,
                             workers=args.workers, lease=args.lease_seconds, timeout=args.timeout)
    results = {}
    for item, row in zip(roster, rows, strict=True):
        results[item["id"]] = await verify_world_future(item["job"], row["result"])
    summary = aggregate(manifest, results)
    patterns = [pattern for arm in summary["arms"].values() for pattern in arm["patterns"]]
    indexed = {item["id"]: item for item in roster}
    replays = {job_id: await _replay(args.output, indexed[job_id], results[job_id])
               for job_id in dict.fromkeys(pattern["representative"] for pattern in patterns)}
    report = {"manifest_sha256": manifest_record["sha256"], "ensemble_sha256": fingerprint(summary),
              "ensemble": summary, "representative_replays": replays,
              "execution": {"jobs_verified": len(results), "retried_jobs": sum(row["attempts"] > 1 for row in rows),
                            "worker_restarts": restarts, "workers": sorted({row["worker"] for row in rows})}}
    write_json(args.output / REPORT, report)
    return report


def score_batch(output, outcome_path):
    manifest = saved_manifest(output)
    report = json.loads((output / REPORT).read_bytes())
    ensemble = report["ensemble"]
    if (report["manifest_sha256"] != manifest["sha256"] or report["ensemble_sha256"] != fingerprint(ensemble)
            or ensemble["mode"] != "forecast"):
        raise ValueError("Scoring requires an intact external-event forecast ensemble")
    forecast = manifest["manifest"]["checkpoint"]["payload"]["actors"]["simulation"]["scenario"]["forecast"]
    resolution = read_resolution(outcome_path, question=forecast["question"], settlement_rule=forecast["settlement_rule"])
    brier = None if resolution["outcome"] is None else {
        name: binary_brier(arm["probability_yes"], resolution["outcome"])
        for name, arm in ensemble["arms"].items()
    }
    return {"event_id": forecast["event_id"], "resolution": resolution,
            "timing": "hypothetical_replay", "brier": brier}


async def main(args):
    if args.command == "score":
        return score_batch(args.output, args.outcome)
    if args.command == "run":
        if args.intervene is None and (args.audience or args.intervention_tick is not None):
            raise ValueError("An intervention audience or tick requires a source")
        await audit(args.from_run)
        if load_run(args.from_run)["policy"] != "state":
            raise ValueError("Ensembles require a state-policy parent run")
        intervention = None if args.intervene is None else {
            "source_id": args.intervene, "audience": args.audience,
            "tick": args.at + 1 if args.intervention_tick is None else args.intervention_tick,
        }
        manifest = plan(checkpoint(args.from_run, args.at), count=args.pairs, seed=args.seed, through=args.through,
                        platform=args.platform, intervention=intervention)
        record = {"sha256": fingerprint(manifest), "manifest": manifest}
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / MANIFEST, record)
    else:
        record = saved_manifest(args.output)
    with (args.output / ".coordinator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("An ensemble coordinator is already using this output directory") from error
        if args.command == "replay":
            item = next((item for item in members(record["manifest"]) if item["id"] == args.job), None)
            if item is None:
                raise ValueError("That future is outside the ensemble manifest")
            result = ForkQueue(args.output / QUEUE).status(args.job)
            if result is None or result["state"] != "done":
                raise ValueError("That future is still pending")
            replay = await _replay(args.output, item, result["result"])
            return {"job_id": args.job, "replay": replay}
        return await run_batch(args, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fresh = commands.add_parser("run", help="Sample futures from an audited world checkpoint")
    fresh.add_argument("--from-run", type=Path, required=True)
    fresh.add_argument("--at", type=int, required=True)
    fresh.add_argument("--through", type=int, required=True)
    fresh.add_argument("--pairs", type=int, default=64, help="Number of future seeds per policy")
    fresh.add_argument("--seed", type=int, default=1904)
    fresh.add_argument("--platform", choices=["oasis", "memory"], default="oasis")
    fresh.add_argument("--intervene")
    fresh.add_argument("--audience", nargs="+", default=[])
    fresh.add_argument("--intervention-tick", type=int)
    resume = commands.add_parser("resume", help="Continue a batch using its durable queue")
    replay = commands.add_parser("replay", help="Materialize an audited future for trace or replay")
    replay.add_argument("--job", required=True, help="Full job ID from the batch report")
    scorer = commands.add_parser("score", help="Score the aggregate against a separate outcome")
    scorer.add_argument("--outcome", type=Path, required=True)
    for command in (fresh, resume, replay, scorer):
        command.add_argument("--output", type=Path, required=True)
    for command in (fresh, resume):
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--lease-seconds", type=float, default=10)
        command.add_argument("--timeout", type=float, default=300)
    try:
        with redirect_stdout(sys.stderr):
            result = asyncio.run(main(parser.parse_args()))
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
