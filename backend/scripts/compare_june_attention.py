"""Run a matched attention-policy experiment for the archived June core PCE contract."""

import argparse
import asyncio
import csv
import json
import sys
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import date
from math import log, log1p
from pathlib import Path

from app.prescience.forecast_report import binary_brier
from app.prescience.information_forecast import JointReleaseModel
from app.prescience.macro_forecast import market_evidence
from app.prescience.round_journal import fingerprint, read_journal
from app.prescience.world_ensemble import plan
from scripts.benchmark_macro_ensemble import compile_scenario
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.run_world_ensemble import MANIFEST, run_batch
from scripts.run_world_simulation import JOURNAL, audit, checkpoint, run

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
MACRO = FIXTURES / "macro_ensemble_validation"
WORLD = FIXTURES / "world_simulation"
EVENT_ID = "KXPCECORE-26JUN-T0.2"
FORECASTER = "reporter"
FORK_TICK = 2
DEADLINE = 3
FEATURES = ("core_cpi", "core_ppi", "prior_core_pce")
CANDIDATES = (
    ("bls-ppi-2026-06", "core_ppi", "researcher", "BLS",
     "June final-demand producer prices excluding food, energy and trade services rose 0.1%, "
     "following a 0.8% increase in May."),
    ("bea-core-pce-2026-05", "prior_core_pce", "analyst", "BEA",
     "May core PCE rose 0.3% from April, on the measure that excludes food and energy."),
)


def _record(path, key, event_id):
    record, = [row for row in json.loads(path.read_bytes())[key] if row["event_id"] == event_id]
    return record


def _fit(path, target_month):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    months = [date.fromisoformat(row["reference_month"]) for row in rows]
    for month, row in zip(months, rows, strict=True):
        target = date.fromisoformat(row["pce_released_on"])
        if not month < target < target_month or any(
            date.fromisoformat(row[column]) >= target
            for column in ("cpi_released_on", "ppi_released_on", "prior_pce_released_on")
        ):
            raise ValueError("Calibration must use earlier targets and predictors released before their targets")
    if months != sorted(set(months)):
        raise ValueError("Expected one ordered calibration row per reference month")
    model = JointReleaseModel.fit(FEATURES, [[float(row[name]) for name in ("core_pce", *FEATURES)] for row in rows])
    return model, {
        "matched_months": len(rows), "first_month": months[0].isoformat(), "last_month": months[-1].isoformat(),
        "last_target_release": max(row["pce_released_on"] for row in rows), "dataset_sha256": sha256_file(path),
        "series": {"core_pce": "PCEPILFE", "core_cpi": "CPILFESL", "core_ppi": "WPSFD49116"},
    }


def compile_experiment(event, history):
    cpi = market_evidence(event)
    if cpi is None or cpi.family != "core_pce":
        raise ValueError("June experiment requires the frozen core PCE contract and its CPI evidence")
    model, training = _fit(history, cpi.month)
    with (MACRO / "attention-evidence.csv").open(newline="") as stream:
        measurements = {row["feature"]: row for row in csv.DictReader(stream) if row["event_id"] == EVENT_ID}
    candidates = [
        {"source_id": source_id, "feature": feature, "value": float(measurements[feature]["value"]),
         "published_at": f'{measurements[feature]["published_on"]}T12:30:00Z',
         "author": author, "publisher": publisher, "post": post}
        for source_id, feature, author, publisher, post in CANDIDATES
    ]
    return compile_attention_scenario(event, cpi, FEATURES[0], model, training, candidates)


def compile_attention_scenario(event, anchor, anchor_feature, model, training, candidates):
    scenario = compile_scenario(event)
    archived = scenario.pop("provenance")["quantitative_evidence"]["probability_yes"]
    del scenario["event_forecast"]
    scenario["evidence"][0].pop("probability_yes")
    scenario["followers"] = scenario["followers"].copy()
    scenario["actors"][FORECASTER]["profile"]["attention_slots"] = 1
    # Keep the already-read CPI report from competing with the two specialist relays.
    scenario["actors"][FORECASTER]["share_budget"] = 0
    observations = {anchor.source_id: {"feature": anchor_feature, "value": anchor.signal,
                                        "published_at": f'{event["sources"][0]["published_on"]}T12:30:00Z'}}
    for source in candidates:
        source_id, author = source["source_id"], source["author"]
        observations[source_id] = {key: source[key] for key in ("feature", "value", "published_at")}
        scenario["evidence"].append({
            "id": source_id, "claim": source_id, "origin": source["publisher"], "content": source["post"],
            "salience": 0.85, "available_tick": FORK_TICK,
        })
        scenario["events"].append({"kind": "release", "tick": FORK_TICK, "source_id": source_id, "audience": [author]})
        scenario["followers"][author] = sorted({*scenario["followers"][author], FORECASTER})
    scenario["information_forecast"] = {
        "actor": FORECASTER, "attention_policy": "engagement", "threshold": str(anchor.threshold),
        "model": model.snapshot(), "observations": observations,
    }
    scenario["provenance"] = {"training": training, "archived_cpi_only_probability_yes": archived}
    return scenario


def _decision(path):
    _, rounds = read_journal(path / JOURNAL)
    round_, = rounds
    transition = round_["payload"]["events"][0]["transition"]
    actor = transition["actors"][FORECASTER]
    return {
        "tick": transition["tick"], "received_source_ids": actor["observed_source_ids"],
        "chosen_source_ids": actor["attended_source_ids"], "attention": actor["attention"],
        "forecast_source_ids": transition["event_forecast"]["attended_source_ids"],
        "model_sha256": transition["event_forecast"]["model_sha256"],
    }


async def run_attention(scenario, output, *, platform, pairs, workers):
    output.mkdir(parents=True, exist_ok=False)
    scenario_path = output / "scenario.json"
    write_json(scenario_path, scenario)
    parent_path = output / "parent"
    parent = await run(Namespace(command="run", scenario=scenario_path, output=parent_path,
                                 platform=platform, policy="state", through=FORK_TICK))
    await audit(parent_path)
    fork = checkpoint(parent_path, FORK_TICK)
    pending = fork["payload"]["actors"]["simulation"]["world"]["events"]
    relays = {(row["source_id"], row["actor_id"]) for row in pending
              if row["kind"] == "share" and row["tick"] == DEADLINE}
    expected = {(row["source_id"], row["audience"][0]) for row in scenario["events"] if row["tick"] == FORK_TICK}
    if len(expected) != 2 or not expected <= relays:
        raise ValueError("Both specialist forecasts need a scheduled relay at the shared checkpoint")
    manifest = plan(fork, count=pairs, seed=scenario["seed"], through=DEADLINE,
                    platform=platform, intervention={"attention_policy": "information_gain"})
    ensemble_path = output / "ensemble"
    ensemble_path.mkdir()
    record = {"sha256": fingerprint(manifest), "manifest": manifest}
    write_json(ensemble_path / MANIFEST, record)
    result = await run_batch(Namespace(output=ensemble_path, workers=workers, lease_seconds=10, timeout=240), record)
    ensemble = result["ensemble"]
    arms = {}
    for name, label in (("baseline", "current_attention"), ("intervention", "information_gain")):
        arm = ensemble["arms"][name]
        replay_id = arm["patterns"][0]["representative"]
        replay = result["representative_replays"][replay_id]
        decision = _decision(ensemble_path / replay)
        if set(decision["received_source_ids"]) != {key for key, _ in expected} or len(decision["chosen_source_ids"]) != 1:
            raise ValueError("Both attention policies need the same two candidates and one final reading slot")
        arms[label] = {
            "probability_yes": arm["probability_yes"], "range": arm["range"],
            "representative_replay": f"ensemble/{replay}", "decision": decision,
        }
    comparison = {
        "event_id": scenario["forecast"]["event_id"], "timing": "retrospective_replay", "platform": platform,
        "design": "Both arms use the same checkpoint, joint release model, deliveries and seeds. Only reporter attention ranking changes.",
        "training": scenario["provenance"]["training"], "pairs": ensemble["pairs"],
        "jobs_verified": result["execution"]["jobs_verified"],
        "shared_probability_yes_at_fork": parent["probability_yes"], "arms": arms,
        "paired_probability_change": ensemble["paired"]["probability_change"],
        "archived_cpi_only_probability_yes": scenario["provenance"]["archived_cpi_only_probability_yes"],
    }
    write_json(output / "forecasts.json", comparison)
    return comparison


def score_attention(comparison, settlement):
    outcome = settlement["outcome"]
    scores = {
        label: {"brier": binary_brier(arm["probability_yes"], outcome),
                "log_loss": -log(arm["probability_yes"]) if outcome else -log1p(-arm["probability_yes"])}
        for label, arm in comparison["arms"].items()
    }
    return {**comparison, "outcome": outcome, "published_value": settlement["published_value"], "scores": scores}


async def compare(args):
    event = _record(MACRO / "events.json", "events", EVENT_ID)
    scenario = compile_experiment(event, args.history)
    comparison = await run_attention(scenario, args.output, platform=args.platform, pairs=args.pairs, workers=args.workers)
    settlement = _record(MACRO / "comparisons.json", "events", EVENT_ID)
    scored = score_attention(comparison, settlement)
    write_json(args.output / "comparison.json", scored)
    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=WORLD / "june-core-pce-first-releases.csv")
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--platform", choices=("oasis", "memory"), default="oasis")
    with redirect_stdout(sys.stderr):
        report = asyncio.run(compare(parser.parse_args()))
    print(json.dumps(report, indent=2))
