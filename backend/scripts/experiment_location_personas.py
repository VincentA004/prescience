"""Run isolated, deterministic location-aware persona experiments on the frozen macro cohort."""

import argparse
import asyncio
import json
import sys
from threading import Lock
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import timezone
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean
from zoneinfo import ZoneInfo

from app.prescience.forecast_report import binary_brier
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.round_journal import fingerprint
from app.prescience.state_engine import EMOTIONS
from app.prescience.world_ensemble import members, plan
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import DEADLINE, FORK_TICK, checked_prefix
from scripts.compare_macro_attention import JUNE_EVENT_ID, MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, calibrations, compile_cohort
from scripts.export_forecast_replay import forecast_frame
from scripts.world_future import execute_world_future, verified_world_frames

LOCATIONS = {
    "reporter": ("Washington, DC", "America/New_York"),
    "researcher": ("London", "Europe/London"),
    "analyst": ("São Paulo", "America/Sao_Paulo"),
    "editor": ("Austin", "America/Chicago"),
    "observer": ("Accra", "Africa/Accra"),
    "reader": ("Bogotá", "America/Bogota"),
}


def affect(**scores):
    return [scores.get(name, 0.0) for name in EMOTIONS]


def generate_personas(scenario, seed):
    """Only local shift availability depends on geography. Traits vary by seed and actor."""
    model = scenario["information_forecast"]["model"]
    briefing = utc_time(scenario["forecast"]["source_cutoff_at"]).astimezone(timezone.utc).replace(hour=12, minute=30)
    generated = {}
    for actor_id, actor in scenario["actors"].items():
        city, zone = LOCATIONS[actor_id]
        local = briefing.astimezone(ZoneInfo(zone))
        hour = local.hour
        rng = Random(int(fingerprint([seed, actor_id])[:16], 16))
        shift = rng.choice((7, 8, 9, 10))
        active = shift <= hour < shift + 8
        profile = actor["profile"]
        profile.update(
            openness=round(max(0, min(1, profile["openness"] + rng.uniform(-.09, .09))), 3),
            affect_sensitivity=round(rng.uniform(.35, .85), 3),
            share_threshold=round(max(0, min(1, profile["share_threshold"] + rng.uniform(-.06, .06))), 3),
            baseline_affect=affect(neutral=rng.uniform(.29, .36), contentment=rng.uniform(.08, .17),
                                   fear=rng.uniform(.07, .17), surprise=rng.uniform(.07, .14)),
            attention_slots=profile["attention_slots"] + int(active),
        )
        generated[actor_id] = {
            **profile, "initial_shares": actor["share_budget"], "city": city, "timezone": zone,
            "local_hour": hour, "local_time": local.strftime("%H:%M"), "shift_start": shift, "on_shift": active,
        }

    for source in scenario["evidence"]:
        observation = scenario["information_forecast"]["observations"].get(source["id"])
        if observation is None:
            continue
        index = model["features"].index(observation["feature"]) + 1
        z = (observation["value"] - model["mean"][index]) / sqrt(model["covariance"][index][index])
        strength = min(1.0, .45 + abs(z) * .4)
        source["affect"] = affect(neutral=.10, surprise=min(.90, abs(z) * .68),
                                  **({"fear": strength} if z > 0 else {"contentment": strength}))
    return generated


def add_context(scenario, rows):
    """Release additional dated context without enrolling it as a model predictor."""
    cutoff = utc_time(scenario["forecast"]["source_cutoff_at"])
    keys = {row["id"] for row in scenario["evidence"]}
    lineages = {(row["claim"], row["origin"]) for row in scenario["evidence"]}
    provenance = []
    for row in rows:
        key, publisher, claim, post, url = (row[field] for field in ("source_id", "publisher", "claim", "post", "url"))
        audience, tick = row["audience"], row["tick"]
        if (not all(isinstance(value, str) and value.strip() for value in (key, publisher, claim, post, url))
                or not url.startswith("https://") or key in keys or (claim, publisher) in lineages
                or utc_time(row["published_at"]) >= cutoff or type(tick) is not int or not 1 <= tick <= DEADLINE
                or not isinstance(audience, list) or not audience
                or not all(isinstance(actor, str) and actor in scenario["actors"] for actor in audience)
                or len(audience) != len(set(audience))):
            raise ValueError(f"Invalid supplemental source {key!r} for {scenario['forecast']['event_id']}")
        keys.add(key)
        lineages.add((claim, publisher))
        scenario["evidence"].append({"id": key, "claim": claim, "origin": publisher, "content": post,
                                     "salience": .55, "available_tick": tick})
        scenario["events"].append({"kind": "release", "source_id": key, "tick": tick, "audience": audience})
        provenance.append({"source_id": key, "published_at": row["published_at"], "url": url, "title": row.get("title", post)})
    return provenance


def compact_frame(frame):
    return {"probability": frame["probability"], "events": frame["events"], "actors": {
        actor: {key: state[key] for key in ("memory", "attention", "affect")}
        for actor, state in frame["actors"].items()
    }}


async def run_arm(scenario, seeds, platform, export=False):
    scenario["information_forecast"]["attention_policy"] = "information_gain"
    checkpoint, = await checked_prefix(scenario, through=0, platform=platform)
    initial = forecast_frame(checkpoint)
    runs = []
    for seed in seeds:
        job = {"kind": "world_future", "protocol": 1, "checkpoint": checkpoint, "seed": seed,
               "through": DEADLINE, "platform": platform, "intervention": None}
        result = await asyncio.to_thread(execute_world_future, job)
        frames = [initial, *(forecast_frame(row) for row in await verified_world_frames(job, result))]
        changed = {
            actor for before, after in zip(frames, frames[1:]) for actor in scenario["actors"]
            if before["actors"][actor]["affect"] != after["actors"][actor]["affect"]
            and any(row["reason"] == "attended" for row in after["actors"][actor]["attention"])
        }
        run = {"seed": str(seed), "probability_yes": result["probability_yes"],
               "journal_sha256": result["journal_sha256"], "actors_changed_after_reading": len(changed)}
        if export:
            run["frames"] = [compact_frame(frame) for frame in frames]
        runs.append(run)
    return checkpoint["sha256"], runs


async def matched_seeds(scenario, pairs, platform):
    checkpoint = (await checked_prefix(scenario, through=FORK_TICK, platform=platform))[-1]
    manifest = plan(checkpoint, count=pairs, seed=scenario["seed"], through=DEADLINE, platform=platform)
    return [entry["job"]["seed"] for entry in members(manifest)]


async def demo_payload(scenario, profiles, generation_seed, seeds, platform, recorded, sources=()):
    delayed = deepcopy(scenario)
    cpi = "bls-core_cpi-2026-06"
    next(row for row in delayed["events"] if row.get("source_id") == cpi)["tick"] = DEADLINE + 1
    next(row for row in delayed["evidence"] if row["id"] == cpi)["available_tick"] = DEADLINE + 1
    _, alternate = await run_arm(delayed, seeds, platform, True)
    return {"seed": generation_seed, "profiles": profiles,
            "sources": {row["source_id"]: row["title"] for row in sources}, "runs": [
                {"seed": original["seed"], "recorded": original["frames"], "alternate": edited["frames"]}
                for original, edited in zip(recorded, alternate, strict=True)
            ]}


def serve_demo():
    from flask import Flask, request
    from scripts.demo_forecast_server import june_attention_scenario

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024
    lock = Lock()

    @app.after_request
    def local_cors(response):
        origin = request.headers.get("Origin")
        if origin in {"http://127.0.0.1:4317", "http://localhost:4317"}:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "POST"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.vary.add("Origin")
        return response

    @app.post("/api/personas")
    def generate():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or type(payload.get("seed")) is not int or not 0 <= payload["seed"] <= 2**31 - 1:
            return {"error": "Enter an integer seed from 0 to 2147483647."}, 400
        if not lock.acquire(blocking=False):
            return {"error": "A cohort is already generating."}, 429
        try:
            async def run():
                scenario = deepcopy(june_attention_scenario())
                seeds = await matched_seeds(scenario, 16, "memory")
                profiles = generate_personas(scenario, payload["seed"])
                _, recorded = await run_arm(scenario, seeds, "memory", True)
                return await demo_payload(scenario, profiles, payload["seed"], seeds, "memory", recorded)
            return asyncio.run(run())
        finally:
            lock.release()

    app.run(host="127.0.0.1", port=4318, threaded=True)


async def run_experiment(args):
    events_file, outcomes_file = MACRO / "events.json", MACRO / "comparisons.json"
    events = json.loads(events_file.read_bytes())["events"]
    outcomes = {row["event_id"]: row["outcome"] for row in json.loads(outcomes_file.read_bytes())["events"]}
    sources = json.loads(args.sources.read_bytes()) if args.sources else {}
    if (len(events) != 24 or {event["event_id"] for event in events} != outcomes.keys()
            or not isinstance(sources, dict) or not sources.keys() <= outcomes.keys()
            or not all(isinstance(rows, list) for rows in sources.values())):
        raise ValueError("Expected the 24 frozen events and optional source lists keyed by event ID")
    if args.event and args.event not in outcomes:
        raise ValueError(f"Unknown event: {args.event}")
    if args.demo and args.event and args.event != JUNE_EVENT_ID:
        raise ValueError("The globe demo can only be exported for the June core PCE event")
    cases = compile_cohort(events, MEASUREMENTS, calibrations(TRAINING, PCE_HISTORY))
    rows = []
    for baseline, family, _ in cases:
        event = baseline["forecast"]["event_id"]
        if args.event and args.event != event:
            continue
        seeds = await matched_seeds(baseline, args.pairs, args.platform)
        context = add_context(baseline, sources.get(event, []))
        if context:
            baseline["provenance"]["supplemental_sources"] = context
        experimental = deepcopy(baseline)
        profiles = generate_personas(experimental, args.seed)
        export = event == JUNE_EVENT_ID and args.demo is not None
        baseline_hash, control = await run_arm(baseline, seeds, args.platform)
        experiment_hash, treatment = await run_arm(experimental, seeds, args.platform, export)
        predictions = {label: fmean(run["probability_yes"] for run in arm) for label, arm in (
            ("control", control), ("personas", treatment),
        )}
        rows.append({
            "event_id": event, "family": family, "outcome": outcomes[event], "probability_yes": predictions,
            "brier": {label: binary_brier(value, outcomes[event]) for label, value in predictions.items()},
            "supplemental_sources": context, "checkpoints": {"control": baseline_hash, "personas": experiment_hash},
            "runs": {"control": control, "personas": [{k: v for k, v in run.items() if k != "frames"} for run in treatment]},
        })
        if export:
            write_json(args.demo, await demo_payload(experimental, profiles, args.seed, seeds, args.platform, treatment, context))
        print(f"{event}: verified {2 * len(seeds)} matched-case runs", file=sys.stderr, flush=True)
    report = {
        "design": {"platform": args.platform, "pairs_per_event": args.pairs, "persona_seed": args.seed,
                   "events_sha256": sha256_file(events_file), "settlements_sha256": sha256_file(outcomes_file),
                   "measurements_sha256": sha256_file(MEASUREMENTS),
                   "supplemental_sources_sha256": sha256_file(args.sources) if args.sources else None,
                   "affect": "Synthetic cues from standardized feature readings. No human sentiment labels."},
        "metrics": {"events": len(rows), "verified_runs": len(rows) * args.pairs * 2,
                    "mean_brier": {label: fmean(row["brier"][label] for row in rows) for label in ("control", "personas")},
                    "forecast_changed_events": sum(row["probability_yes"]["control"] != row["probability_yes"]["personas"] for row in rows),
                    "events_with_affect_change_after_reading": sum(any(run["actors_changed_after_reading"]
                        for run in row["runs"]["personas"]) for row in rows)},
        "events": rows,
    }
    write_json(args.output, report)
    return report["metrics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serve", action="store_true", help="Serve the local globe persona generator on port 4318")
    parser.add_argument("--demo", type=Path, help="Export the June persona replay for the globe")
    parser.add_argument("--event", help="Run only this frozen event")
    parser.add_argument("--seed", type=int, default=1306, help="Persona generation seed")
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--platform", choices=("memory", "oasis"), default="memory")
    parser.add_argument("--sources", type=Path, help="Optional dated context-only reports by event ID")
    args = parser.parse_args()
    if args.serve:
        serve_demo()
    else:
        if not args.output:
            parser.error("--output is required unless serving the demo")
        with redirect_stdout(sys.stderr):
            metrics = asyncio.run(run_experiment(args))
        print(json.dumps(metrics, indent=2))
