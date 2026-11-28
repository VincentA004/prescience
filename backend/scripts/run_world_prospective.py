"""Freeze pre-deadline world forecasts from audited prospective stock and beta-zero controls."""

import argparse
import asyncio
import json
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import ollama
from app.prescience.forecast_report import binary_brier, read_resolution
from app.prescience.kalshi_benchmark import utc_time
from scripts.artifact_io import sha256_file, write_json
from scripts.benchmark_world_validation import SERIES, compile_scenario, controls
from scripts.collect_semantic_relevance import _check_grade, semantic_request
from scripts.collect_source_forecasts import _predict, body_digest, local_json_completion, request_body
from scripts.world_presets import NETWORK
from scripts.run_world_simulation import audit, checkpoint, load_run, run

ARMS = {"stock": "stock", "beta-zero": "beta_zero"}
WORLD_ARMS = ("world", "no_relay")
BASELINES = ("stock", "beta_zero", "direct", "no_relay")


async def forecast(archive, previous, event, output):
    event_id = event["event_id"]
    deadline = utc_time(event["forecast_deadline_at"])
    cutoff = utc_time(event["source_cutoff_at"])
    if not cutoff <= datetime.now(timezone.utc) < deadline:
        raise ValueError(f"Prospective evidence window is closed for {event_id}")
    if event["kalshi_series_ticker"] == SERIES:
        raise ValueError("The current prospective workflow covers the non-claims cohort")
    control_report = previous / event_id / "report.json"
    proof = json.loads(control_report.read_bytes())
    for arm in ARMS:
        started = datetime.fromisoformat(proof["conditions"][arm]["started_at"])
        finished = datetime.fromisoformat(proof["conditions"][arm]["finished_at"])
        if not cutoff <= started <= finished < deadline:
            raise ValueError(f"Control forecast falls outside the evidence window for {event_id}/{arm}")
    with httpx.Client(base_url=ollama.BASE_URL, timeout=120, trust_env=False) as client:
        digest = ollama.installed_model_digest(client)
        roster, ballots, estimates = controls(archive, previous, event, digest, design="prospective", arms=ARMS)
        prior = _predict(client, request_body(event, protocol="reasoned"))
        sources, grades = {}, {}
        for source in event["sources"]:
            source_id = source["source_id"]
            body = request_body(event, prior=prior["probability_yes"], source=source, protocol="reasoned")
            sources[source_id] = _predict(client, body)
            body = semantic_request(event, source)
            grade = local_json_completion(client, body)
            _check_grade(grade)
            grades[source_id] = {**grade, "request_sha256": body_digest(body)}
        if ollama.installed_model_digest(client) != digest:
            raise ValueError("The local model changed during evidence assessment")
    output.mkdir(parents=True, exist_ok=False)
    cached = {"prior": prior, "sources": sources}
    write_json(output / "assessments.json", {**cached, "grades": grades, "model_digest": digest})
    config = compile_scenario(event, roster, ballots, cached, grades, None, [], dict.fromkeys(NETWORK, 0.65), proof["seed"])
    quantitative = config["provenance"].get("quantitative_evidence")
    journals, observed_anchors = {}, {}
    for arm, scenario in (("world", config), ("no_relay", {**config, "followers": {}})):
        path = output / f"{arm}.json"
        write_json(path, scenario)
        folder = output / arm
        await run(Namespace(command="run", scenario=path, output=folder, through=2, platform="oasis", policy="state"))
        saved, audit_result = load_run(folder), await audit(folder)
        if not saved["committed_before_deadline"]:
            raise ValueError(f"World forecast was saved after its deadline for {event_id}/{arm}")
        journals[arm] = audit_result["journal_sha256"]
        estimates[arm] = saved["probability_yes"]
        observed_anchors[arm] = saved["event_forecast"]["direct_probability_yes"]
    estimates["direct"] = quantitative["probability_yes"] if quantitative else observed_anchors["world"]
    return {"event_id": event_id, "series": event["kalshi_series_ticker"], "forecast_deadline_at": event["forecast_deadline_at"],
            "probability_yes": estimates, "model_digest": digest, "control_report_sha256": sha256_file(control_report),
            "world_journals": journals, "observed_anchors": observed_anchors,
            **({"quantitative_evidence": quantitative} if quantitative else {})}


async def score(rows, outcomes, events, output, expected):
    results = []
    now = datetime.now(timezone.utc)
    for row in rows:
        event = events[row["event_id"]]
        if not set(WORLD_ARMS) <= row["world_journals"].keys():
            raise ValueError(f"Saved world forecasts are incomplete for {row['event_id']}")
        for arm, digest in row["world_journals"].items():
            run_dir = output / row["event_id"] / arm
            saved = load_run(run_dir)
            anchor = row.get("observed_anchors", {}).get(arm, row["probability_yes"]["direct"])
            if (not saved["committed_before_deadline"]
                    or saved["forecast"]["event_id"] != row["event_id"]
                    or saved["probability_yes"] != row["probability_yes"][arm]
                    or saved["event_forecast"]["direct_probability_yes"] != anchor
                    or (await audit(run_dir))["journal_sha256"] != digest):
                raise ValueError(f"Saved world forecast changed for {row['event_id']}/{arm}")
        if "observed_anchors" in row:
            primary = output / row["event_id"] / "world"
            compiled = checkpoint(primary, -1)["payload"]["actors"]["simulation"]["scenario"]
            quantitative = compiled["provenance"].get("quantitative_evidence")
            direct = quantitative["probability_yes"] if quantitative else row["observed_anchors"]["world"]
            if quantitative != row.get("quantitative_evidence") or direct != row["probability_yes"]["direct"]:
                raise ValueError(f"Saved standalone baseline changed for {row['event_id']}")
        path = outcomes / f"{row['event_id']}.json"
        result = {"status": "pending", "outcome": None}
        if now >= utc_time(event["forecast_deadline_at"]):
            result = read_resolution(path, question=event["question"], settlement_rule=event["settlement_rule"])
        outcome = result["outcome"]
        results.append({**row, "resolution_status": result["status"], "outcome": outcome, "brier": None if outcome is None else {
            arm: binary_brier(p_yes, outcome) for arm, p_yes in row["probability_yes"].items()
        }})
    scored = [row["brier"] for row in results if row["brier"] is not None]
    means = {arm: fmean(row[arm] for row in scored) for arm in scored[0]} if scored else None
    improvement = {arm: means[arm] - means["world"] for arm in BASELINES} if means else None
    passed = all(delta > 0 for delta in improvement.values()) if len(scored) == expected else None
    return {"resolved": len(scored), "expected": expected, "events": results, "mean_brier": means,
            "brier_improvement_over_baselines": improvement, "directional_gate_passed": passed}


async def main(args):
    manifest = args.archive / "held-out.json"
    cohort = json.loads(manifest.read_bytes())
    if cohort["split"] != "held-out" or cohort["provenance"]["design"] != "prospective":
        raise ValueError("Use the frozen prospective held-out manifest")
    events = {row["event_id"]: row for row in cohort["events"]}
    receipt_path = args.output / "forecast.json"
    manifest_sha = sha256_file(manifest)
    if args.outcomes is not None:
        saved = json.loads(receipt_path.read_bytes())
        if saved["manifest_sha256"] != manifest_sha:
            raise ValueError("Prospective cohort changed since the forecasts were saved")
        print(json.dumps(await score(saved["events"], args.outcomes, events, args.output,
                                     len(saved["planned_events"])), indent=2))
        return
    if not args.controls or not args.event or len(set(args.event)) != len(args.event) or not set(args.event) <= events.keys():
        raise ValueError("Provide audited controls and unique events from the prospective cohort")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for event_id in args.event:
        row = await forecast(args.archive, args.controls, events[event_id], args.output / event_id)
        rows.append(row)
        print(json.dumps(row), flush=True)
        write_json(receipt_path, {"manifest_sha256": manifest_sha, "planned_events": args.event,
                                  "design": "Shared six stock ballots and three rounds. Original world is primary. "
                                            "The world uses the packaged calibration for supported releases. "
                                            "Peer trust is fixed at 0.65 and strategy history is empty.",
                                  "events": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--controls", type=Path, help="Directory with one audited run folder per event")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event", nargs="+")
    parser.add_argument("--outcomes", type=Path, help="Score a saved forecast against newly available resolutions")
    asyncio.run(main(parser.parse_args()))
