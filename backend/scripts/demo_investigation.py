"""Serve the archived macro cohort and run matched coordinated-search forks."""

import asyncio
import gzip
import json
import os
import time
from copy import deepcopy
from functools import cache, lru_cache
from pathlib import Path
from threading import Lock

from flask import request, url_for

from app.prescience.persona import TRAIT_PIN_LIMITS
from app.prescience.persona_interpretation import PROTOCOL, attach_readings
from app.prescience.state_engine import EMOTIONS
from scripts.attention_experiment import DEADLINE, checked_prefix
from scripts.investigation_runs import InvestigationRuns
from scripts.world_future import execute_world_future, verified_world_frames

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/macro_ensemble_validation/investigation.json.gz"
READINGS = Path(__file__).resolve().parents[1] / "experiments/persona-layer/evidence-interpretations-qwen9b.json"
RUNS_DB = Path(__file__).resolve().parents[1] / "uploads/investigation-runs.sqlite3"
POLICY = "coordinated_gain"
LIMITS = {"repost_delay": (1, 6), "reading_slots": (0, 8), "push_tick": (1, 4), **TRAIT_PIN_LIMITS}
ALL_AGENTS = "all_agents"


@cache
def archive():
    return json.loads(gzip.decompress(FIXTURE.read_bytes()))


@cache
def interpretations():
    artifact = json.loads(READINGS.read_bytes())
    if artifact["design"]["protocol"] != PROTOCOL:
        raise ValueError("Replay needs interpretations from the current protocol")
    return artifact["readings"]


def metadata(event_id, contract):
    return {"id": event_id, **{field: contract[field] for field in ("question", "family", "month")}}


def shared_targets(contract):
    candidates = [{event["source_id"] for event in row["scenario"]["events"] if event["kind"] == "release"}
                  for row in contract["futures"]]
    return set.intersection(*candidates)


def validate_edits(payload, contract):
    edits = payload.get("edits") if isinstance(payload, dict) and payload.keys() == {"edits"} else None
    actors = contract["futures"][0]["scenario"]["actors"]
    sources = shared_targets(contract)
    actor_targets = {*actors, ALL_AGENTS}
    max_edits = len(actor_targets) * (len(LIMITS) - 1) + len(sources)
    if not isinstance(edits, list) or not 1 <= len(edits) <= max_edits:
        raise ValueError(f"Add between one and {max_edits} changes.")
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict) or edit.keys() != {"kind", "target", "value"}:
            raise ValueError("Each change needs a type, target, and value.")
        kind, target, value = (edit[key] for key in ("kind", "target", "value"))
        if not isinstance(kind, str) or kind not in LIMITS or not isinstance(target, str):
            raise ValueError("Choose a supported change and target.")
        lo, hi = LIMITS[kind]
        numeric_types = (int, float) if kind in TRAIT_PIN_LIMITS else (int,)
        if type(value) not in numeric_types or not lo <= value <= hi:
            value_kind = "a number" if kind in TRAIT_PIN_LIMITS else "a whole number"
            raise ValueError(f"Enter {value_kind} from {lo:g} to {hi:g}.")
        if target not in (sources if kind == "push_tick" else actor_targets):
            raise ValueError("Choose a target available in every future.")
        if (kind, target) in seen:
            raise ValueError("Each setting can be changed once.")
        seen.add((kind, target))
    return edits


def apply_edits(scenario, edits):
    # A specific agent's edit takes precedence over the roster setting.
    for edit in sorted(edits, key=lambda row: row["target"] != ALL_AGENTS):
        kind, target, value = (edit[key] for key in ("kind", "target", "value"))
        if kind == "push_tick":
            for event in scenario["events"]:
                if event["kind"] == "release" and event["source_id"] == target:
                    event["tick"] = value
            continue
        actors = scenario["actors"]
        targets = actors.values() if target == ALL_AGENTS else (actors[target],)
        for actor in targets:
            if kind == "repost_delay":
                actor["persona"]["repost_delay"] = value
            elif kind == "reading_slots":
                actor["profile"]["attention_slots"] = value
            else:
                actor["persona"].setdefault("trait_pins", {})[kind] = value


def leading_emotion(values):
    return EMOTIONS[max(range(len(EMOTIONS)), key=values.__getitem__)]


def pack_round(frame):
    tick = frame["payload"]["events"][0]["transition"]
    return {
        "tick": tick["tick"], "probability": tick["probability_yes"],
        "known": tick["event_forecast"]["attended_source_ids"],
        "actors": {key: {"read": row["attended_source_ids"], "probability": row["probability_after"],
                         "previous_probability": row["probability_before"], "traits": row["persona_traits"],
                         "sentiment": leading_emotion(row["affect_after"]),
                         "previous_sentiment": leading_emotion(row["affect_before"]),
                         "mental_state": row["mental_state"]}
                   for key, row in tick["actors"].items()},
        "events": [{"kind": event["kind"], "source": event["source_id"], "from": event["actor_id"],
                    "to": list(event["audience"])} for event in tick["events"] if event["source_id"]],
        "requests": [{key: row[key] for key in ("actor_id", "source_id", "delivery_tick")}
                     for row in tick["archive_requests"]],
        "reposts": [{"actor_id": row["actor_id"], "source_id": row["offered_source"], "delivery_tick": row["delivery_tick"]}
                    for row in tick["actions"] if row["action"] == "share"],
    }


async def build_jobs(contract, edits=()):
    jobs = []
    for original in contract["futures"]:
        scenario = original["scenario"]
        checkpoint, = await checked_prefix(scenario, through=0, platform="memory")
        if checkpoint["sha256"] != original["checkpoint"]:
            raise RuntimeError("The archived investigation checkpoint could not be verified.")
        scenario = attach_readings(scenario, contract["family"], interpretations())
        scenario["investigation"] = scenario["investigation"] | {"protect_forecast_route": True}
        if edits:
            scenario = deepcopy(scenario)
            apply_edits(scenario, edits)
        checkpoint, = await checked_prefix(scenario, through=0, platform="memory")
        jobs.append({"kind": "world_future", "protocol": 1, "checkpoint": checkpoint, "seed": int(original["seed"]),
                     "through": DEADLINE, "platform": "memory", "intervention": {"search_policy": POLICY}})
    return jobs


def run_future(job):
    result = execute_world_future(job)
    frames = asyncio.run(verified_world_frames(job, result))
    return {"seed": str(job["seed"]), "journal": result["journal_sha256"],
            "rounds": [pack_round(frame) for frame in frames]}


@lru_cache(maxsize=8)
def original_run(event_id):
    data = archive()
    contract = data["contracts"][event_id]
    futures = [run_future(job) for job in asyncio.run(build_jobs(contract))]
    first = contract["futures"][0]["scenario"]
    actors = {}
    for key, row in first["actors"].items():
        name, *point = data["points"][key]
        actors[key] = {**row["persona"], "name": name, "point": point, "prior": row["prior_yes"]}
    shared = shared_targets(contract)
    for future, entry in zip(futures, contract["futures"], strict=True):
        scenario = entry["scenario"]
        timestamps = scenario["investigation"]["catalog"]
        future["followers"] = scenario["followers"]
        future["sources"] = {row["id"]: {"text": row["content"], "published": timestamps.get(row["id"])}
                             for row in scenario["evidence"]}
        future["schedule"] = {row["source_id"]: row["tick"] for row in scenario["events"]
                              if row["kind"] == "release" and row["source_id"] in shared}
    return {"contract": metadata(event_id, contract), "master": data["master"], "actors": actors,
            "prior": asyncio.run(prior_at_start(first)), "policy": POLICY, "futures": futures}


async def prior_at_start(scenario):
    checkpoint, = await checked_prefix(scenario, through=0, platform="memory")
    return checkpoint["payload"]["events"][0]["transition"]["probability_yes"]


def register_investigation(app, *, database=None, start_worker=True):
    lock = Lock()
    path = Path(database or os.environ.get("PRESCIENCE_INVESTIGATION_DB") or RUNS_DB)
    runs = InvestigationRuns(path, run_future, start_worker=start_worker)
    app.extensions["investigation_runs"] = runs

    @app.get("/api/demo/investigation")
    def investigation_catalog():
        data = archive()
        return {"default": data["default"], "contracts": [metadata(key, value) for key, value in data["contracts"].items()]}

    @app.get("/api/demo/investigation/<event_id>")
    def investigation_original(event_id):
        if event_id not in archive()["contracts"]:
            return {"error": "Choose a recorded contract."}, 404
        if not lock.acquire(timeout=5):
            return {"error": "Another investigation is running. Try again in a moment."}, 429
        try:
            return original_run(event_id)
        finally:
            lock.release()

    @app.post("/api/demo/investigation/<event_id>/fork")
    def investigation_fork(event_id):
        contract = archive()["contracts"].get(event_id)
        if contract is None:
            return {"error": "Choose a recorded contract."}, 404
        request.max_content_length = 8192
        try:
            edits = validate_edits(request.get_json(silent=True), contract)
        except ValueError as error:
            return {"error": str(error)}, 400
        jobs = asyncio.run(build_jobs(contract, edits))
        run_id = runs.submit(event_id, POLICY, edits, jobs)
        location = url_for("investigation_run", event_id=event_id, run_id=run_id)
        run = runs.status(event_id, run_id)
        if "respond-async" not in request.headers.get("Prefer", "").lower():
            deadline = time.monotonic() + 15
            while run["state"] in {"queued", "running"} and time.monotonic() < deadline:
                time.sleep(.05)
                run = runs.status(event_id, run_id)
            if run["state"] == "done":
                return run
            if run["state"] == "failed":
                return run, 500
        return run, 202, {"Location": location}

    @app.get("/api/demo/investigation/<event_id>/fork")
    def investigation_latest(event_id):
        if event_id not in archive()["contracts"]:
            return {"error": "Choose a recorded contract."}, 404
        return runs.status(event_id) or {"state": "empty"}

    @app.get("/api/demo/investigation/<event_id>/fork/<run_id>")
    def investigation_run(event_id, run_id):
        run = runs.status(event_id, run_id)
        return run if run is not None else ({"error": "Saved fork not found."}, 404)
