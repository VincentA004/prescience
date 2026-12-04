"""Run the June core PCE experiment locally without model credentials."""

import argparse
import asyncio
import json
from copy import deepcopy
from functools import cache
from pathlib import Path
from statistics import fmean
from threading import Lock

from flask import Flask, request

from app.prescience.forecast_report import binary_brier
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.round_journal import fingerprint, initial_payload, round_payload
from app.prescience.world_ensemble import members, plan
from app.prescience.world_simulation import WorldSimulation
from scripts.attention_experiment import DEADLINE, FORECASTER, FORK_TICK, checked_prefix, sharing_jobs
from scripts.compare_macro_attention import JUNE_EVENT_ID, MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, calibrations, compile_cohort
from scripts.demo_investigation import register_investigation
from scripts.export_forecast_replay import forecast_frame
from scripts.world_future import execute_world_future, verified_world_frames

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/world_simulation/june-core-pce-demo.json"
BRIEFING = FIXTURE.with_name("june-core-pce-briefing.json")


def simulate_demo(fixture, settings, briefing=()):
    original = fixture["scenario"]
    if (not isinstance(settings, dict) or settings.keys() - {"bundle"} != {"audience", "release_tick", "reposts"}
            or not isinstance(settings["audience"], str)
            or settings["audience"] not in {"all", *original["actors"]}
            or type(settings["release_tick"]) is not int or not 1 <= settings["release_tick"] <= fixture["through"] + 1
            or type(settings["reposts"]) is not bool or type(settings.get("bundle", False)) is not bool):
        raise ValueError("Choose who receives the scored release, its timing, and whether to enable reposts or the briefing.")

    scenario = deepcopy(original)
    event = scenario["events"][0]
    event["tick"] = settings["release_tick"]
    event["audience"] = [] if settings["audience"] == "all" else [settings["audience"]]
    if settings.get("bundle", False):
        cutoff = utc_time(scenario["forecast"]["source_cutoff_at"])
        for source in briefing:
            if utc_time(source["published_at"]) >= cutoff:
                raise ValueError("A briefing source was published after the evidence cutoff")
            source_id = source["source_id"]
            scenario["evidence"].append({
                "id": source_id, "claim": source_id, "origin": source["publisher"],
                "content": source["post"], "salience": 0.85,
            })
            scenario["events"].append({
                "tick": 0, "kind": "release", "source_id": source_id, "audience": source["audience"],
            })
    if not settings["reposts"]:
        for actor in scenario["actors"].values():
            actor["share_budget"] = 0

    simulation = WorldSimulation.from_scenario(scenario)
    initial = initial_payload({"simulation": simulation.snapshot()})
    transition = asyncio.run(simulation.step())
    payload = round_payload(transition["tick"], [{"actor_id": "world", "transition": transition}],
                            {"simulation": simulation.snapshot()}, fingerprint(initial))
    checkpoint = {"sha256": fingerprint(payload), "payload": payload}
    initial_frame = forecast_frame(checkpoint)
    source = event["source_id"]
    futures = []
    for number, seed in enumerate(fixture["seeds"], start=1):
        job = {"kind": "world_future", "protocol": 1, "checkpoint": checkpoint, "seed": seed,
               "through": fixture["through"], "platform": "oasis", "intervention": None}
        result = execute_world_future(job)
        rounds = asyncio.run(verified_world_frames(job, result))
        frames = [initial_frame, *(forecast_frame(row) for row in rounds)]
        futures.append({
            "number": number, "seed": str(seed), "journal_sha256": result["journal_sha256"],
            "reach": sum(any(entry["source"] == source for entry in actor["memory"])
                         for actor in frames[-1]["actors"].values()),
            "observations": sum(len(actor["memory"]) for actor in frames[-1]["actors"].values()),
            "deliveries": sum(len(event["recipients"]) for frame in frames
                              for event in frame["events"] if event["sender"]),
            "frames": frames,
        })
    return {
        "settings": settings, "actors": {actor: {"role": spec.get("role"), "prior": spec["prior_yes"]}
                                        for actor, spec in scenario["actors"].items()},
        "followers": scenario["followers"],
        "probabilities": [fmean(frame["probability"] for frame in group)
                          for group in zip(*(future["frames"] for future in futures), strict=True)],
        "reach": fmean(future["reach"] for future in futures),
        "observations": fmean(future["observations"] for future in futures),
        "deliveries": fmean(future["deliveries"] for future in futures),
        "futures": futures,
    }


@cache
def june_attention_scenario():
    events = json.loads((MACRO / "events.json").read_bytes())["events"]
    models = calibrations(TRAINING, PCE_HISTORY)
    return next(scenario for scenario, _, _ in compile_cohort(events, MEASUREMENTS, models)
                if scenario["forecast"]["event_id"] == JUNE_EVENT_ID)


@cache
def original_attention_prefix():
    return asyncio.run(checked_prefix(june_attention_scenario(), through=FORK_TICK))


def simulate_attention_fork(settings):
    if (not isinstance(settings, dict) or settings.keys() != {"pairs"}
            or type(settings["pairs"]) is not int or settings["pairs"] not in {4, 8, 16}):
        raise ValueError("Choose 4, 8, or 16 matched pairs.")
    scenario = june_attention_scenario()
    prefix = original_attention_prefix()

    checkpoint = prefix[-1]
    manifest = plan(checkpoint, count=settings["pairs"], seed=scenario["seed"], through=DEADLINE,
                    platform="oasis", intervention={"attention_policy": "information_gain"})
    branches = {"baseline": [], "intervention": []}
    sources = {row["source_id"] for row in scenario["events"] if row["tick"] == FORK_TICK}
    for member in members(manifest):
        job = member["job"]
        result = execute_world_future(job)
        round_, = asyncio.run(verified_world_frames(job, result))
        actor = round_["payload"]["events"][0]["transition"]["actors"][FORECASTER]
        chosen, = actor["attended_source_ids"]
        if set(actor["observed_source_ids"]) != sources or chosen not in sources:
            raise RuntimeError("Both arms must receive the same two candidates at the fork.")
        branches[member["arm"]].append({
            "pair": member["pair"] + 1, "seed": str(result["seed"]),
            "journal_sha256": result["journal_sha256"], "chosen_source": chosen,
            "frame": forecast_frame(round_),
        })
    return {
        "checkpoint_sha256": checkpoint["sha256"], "fork_tick": FORK_TICK,
        "prefix": [forecast_frame(frame) for frame in prefix], "pairs": settings["pairs"],
        "followers": scenario["followers"],
        "verified_futures": sum(map(len, branches.values())),
        "arms": {arm: {"probability": fmean(row["frame"]["probability"] for row in rows), "futures": rows}
                 for arm, rows in branches.items()},
    }


def simulate_source_rewrite(settings):
    scenario = deepcopy(june_attention_scenario())
    releases = {row["source_id"]: row for row in scenario["events"]}
    if (not isinstance(settings, dict) or settings.keys() != {"source_id", "release_tick"}
            or not isinstance(settings["source_id"], str) or settings["source_id"] not in releases
            or type(settings["release_tick"]) is not int or not 1 <= settings["release_tick"] <= DEADLINE + 1):
        raise ValueError("Choose a June forecast report and a release tick from T1 to T4.")

    source_id, tick = settings["source_id"], settings["release_tick"]
    releases[source_id]["tick"] = tick
    for evidence in scenario["evidence"]:
        if evidence["id"] == source_id:
            evidence["available_tick"] = tick
    scenario["information_forecast"]["attention_policy"] = "information_gain"

    # Use the same 16 seeds as the audited joint-model replay. The revised
    # scenario starts before the first release so timing can change at any tick.
    original = plan(original_attention_prefix()[-1], count=16, seed=scenario["seed"],
                    through=DEADLINE, platform="oasis")
    checkpoint, = asyncio.run(checked_prefix(scenario, through=0))
    initial = forecast_frame(checkpoint)
    futures = []
    for member in members(original):
        job = {**member["job"], "checkpoint": checkpoint}
        result = execute_world_future(job)
        rounds = asyncio.run(verified_world_frames(job, result))
        futures.append({
            "number": member["pair"] + 1, "seed": str(result["seed"]), "journal_sha256": result["journal_sha256"],
            "frames": [initial, *(forecast_frame(row) for row in rounds)],
        })
    return {
        "settings": settings, "followers": scenario["followers"],
        "checkpoint_sha256": checkpoint["sha256"], "futures": futures,
        "probabilities": [fmean(frame["probability"] for frame in group)
                          for group in zip(*(future["frames"] for future in futures), strict=True)],
    }


def compare_june_sharing(*, pairs=16, platform="oasis"):
    """Compare both sharing policies from a common pre-release checkpoint."""
    checkpoint, jobs = asyncio.run(sharing_jobs(june_attention_scenario(), pairs=pairs, platform=platform,
                                               seed_checkpoint=original_attention_prefix()[-1]))
    base_frame = forecast_frame(checkpoint)
    world = WorldSimulation.from_snapshot(checkpoint["payload"]["actors"]["simulation"])
    local_frame = deepcopy(base_frame)
    for actor, brain in world.brains.items():
        local_frame["actors"][actor]["local_forecast"] = world.forecaster.actor_forecast(brain, base_frame["tick"])

    frames, frame_index = [], {}

    def frame_id(frame):
        digest = fingerprint(frame)
        if digest not in frame_index:
            frame_index[digest] = len(frames)
            frames.append(frame)
        return frame_index[digest]

    arms = {"baseline": [], "intervention": []}
    for arm, pair, job in jobs:
        result = execute_world_future(job)
        rounds = asyncio.run(verified_world_frames(job, result))
        start = local_frame if arm == "intervention" else base_frame
        arms[arm].append({
            "number": pair + 1, "seed": str(result["seed"]), "journal_sha256": result["journal_sha256"],
            "frames": [frame_id(start), *(frame_id(forecast_frame(row)) for row in rounds)],
        })
    settlements = json.loads((MACRO / "comparisons.json").read_bytes())["events"]
    outcome = next(row["outcome"] for row in settlements if row["event_id"] == JUNE_EVENT_ID)

    def summarize(rows):
        probabilities = [frames[row["frames"][-1]]["probability"] for row in rows]
        return {"probability_yes": fmean(probabilities), "range": [min(probabilities), max(probabilities)],
                "brier": binary_brier(fmean(probabilities), outcome), "futures": rows}

    return {"event_id": JUNE_EVENT_ID, "checkpoint_sha256": checkpoint["sha256"], "platform": platform,
            "pairs": pairs, "verified_futures": sum(map(len, arms.values())), "outcome": outcome, "frames": frames,
            "arms": {"current": summarize(arms["baseline"]), "actor_gain": summarize(arms["intervention"])}}


def create_demo_app(*, investigation_db=None, start_investigation_worker=True):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024
    register_investigation(app, database=investigation_db, start_worker=start_investigation_worker)
    fixture = json.loads(FIXTURE.read_bytes())
    briefing = json.loads(BRIEFING.read_bytes())
    lock = Lock()

    @app.post("/api/demo/forecast")
    def run_forecast():
        if not lock.acquire(blocking=False):
            return {"error": "A simulation is already running. Try again in a moment."}, 429
        try:
            return simulate_demo(fixture, request.get_json(silent=True), briefing)
        except ValueError as error:
            return {"error": str(error)}, 400
        finally:
            lock.release()

    @app.post("/api/demo/fork")
    def run_fork():
        if not lock.acquire(blocking=False):
            return {"error": "A simulation is already running. Try again in a moment."}, 429
        try:
            return simulate_attention_fork(request.get_json(silent=True))
        except ValueError as error:
            return {"error": str(error)}, 400
        finally:
            lock.release()

    @app.post("/api/demo/rewrite-source")
    def run_source_rewrite():
        if not lock.acquire(blocking=False):
            return {"error": "A simulation is already running. Try again in a moment."}, 429
        try:
            return simulate_source_rewrite(request.get_json(silent=True))
        except ValueError as error:
            return {"error": str(error)}, 400
        finally:
            lock.release()

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5002)
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--export-fork", type=Path, help="Write the audited 16-pair attention reference.")
    export.add_argument("--export-sharing", type=Path, help="Write the audited 16-pair sharing comparison.")
    args = parser.parse_args()
    if args.export_fork:
        reference = simulate_attention_fork({"pairs": 16})
        # The presentation needs every information-gain future. The archived
        # policy comparator only needs one pair for actor-level inspection.
        reference["arms"]["baseline"]["futures"] = reference["arms"]["baseline"]["futures"][:1]
        args.export_fork.write_text(json.dumps(reference, separators=(",", ":")) + "\n")
    elif args.export_sharing:
        args.export_sharing.write_text(json.dumps(compare_june_sharing(), separators=(",", ":")) + "\n")
    else:
        create_demo_app().run(host="127.0.0.1", port=args.port, threaded=True)
