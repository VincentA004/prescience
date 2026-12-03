"""Compare seeded persona priors against the frozen 24-event information-gain cohort."""

import argparse
import asyncio
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
from statistics import fmean
from math import sqrt

from app.prescience.forecast_report import binary_brier
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.persona import make_roster, seeded_rng, validate_judgments
from app.prescience.state_engine import EMOTIONS
from scripts.artifact_io import sha256_file, write_json
from scripts.attention_experiment import DEADLINE, checked_prefix
from scripts.compare_macro_attention import MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, _cluster_interval, calibrations, compile_cohort
from scripts.experiment_location_personas import matched_seeds
from scripts.world_future import execute_world_future, verified_world_frames

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "precutoff-sources"
ARMS = ("original", "shared_prior", "role_only", "full_profile")
FUTURES, SOURCES = 16, 8


def affect(**scores):
    return [scores.get(name, 0.0) for name in EMOTIONS]


def draw_sources(scenario, supplemental, vintages, future_seed):
    cutoff = utc_time(scenario["forecast"]["source_cutoff_at"])
    latest = [row for row in vintages if utc_time(row["published_at"]) < cutoff][-7:]
    newest = next(row for row in supplemental if row.get("numeric_feature"))
    if any(latest[-1][key] != newest[key] for key in ("published_at", "value", "url")):
        raise ValueError("The current G.17 source disagrees with the archived vintage")
    historical = seeded_rng("source-draw", future_seed).sample(latest[:-1], 3)
    extra = [*supplemental]
    for vintage in sorted(historical, key=lambda row: row["published_at"]):
        day = vintage["published_at"][:10]
        extra.append({
            "source_id": f"fed-g17-{day}", "publisher": "Federal Reserve",
            "post": f"The G.17 released on {day} reported a {vintage['value']:+.1f}% monthly change "
                    "in total industrial production, seasonally adjusted.",
            **{key: vintage[key] for key in ("url", "published_at")},
        })
    if (len(scenario["evidence"]) + len(extra) != SOURCES
            or len({row["source_id"] for row in extra}) != len(extra)
            or any(utc_time(row["published_at"]) >= cutoff for row in extra)):
        raise ValueError("Expected eight distinct pre-cutoff sources per future")
    return extra


def configure_world(original, roster, draws, master_seed, future_seed):
    """Build one matched world layout. Source-content values never drive recipient sampling."""
    scenario = deepcopy(original)
    cutoff = utc_time(scenario["forecast"]["source_cutoff_at"])
    briefing_at = (cutoff - timedelta(days=1)).replace(hour=12, minute=30)
    scenario["persona_layer"] = {"briefing_at": briefing_at.strftime("%Y-%m-%dT%H:%M:%SZ"), "use_priors": False}
    information = scenario["information_forecast"]
    information.update(attention_policy="information_gain", sharing_policy="information_gain")
    historical_prior = scenario["historical_prior"]
    actor_ids = list(roster)
    relays = [actor for actor in actor_ids if actor != information["actor"]]
    scenario["actors"] = {
        actor: {"group": f"desk-{index}", "role": persona["role"], "persona": persona,
                "prior_yes": historical_prior, "share_budget": 0 if index == 0 else 2,
                "profile": {"attention_slots": 1}}
        for index, (actor, persona) in enumerate(roster.items())
    }
    scenario["followers"] = {"reporter": []}
    for actor in relays:
        rng = seeded_rng("network", master_seed, actor)
        peers = [peer for peer in relays if peer != actor]
        followers = rng.sample(peers, min(3, len(peers)))
        scenario["followers"][actor] = sorted({*followers, "reporter"})
    recipients = seeded_rng("release-audience", future_seed)
    desks = recipients.sample(relays, min(3, len(relays)))
    for release in scenario["events"]:
        if release["tick"] == 2:
            # Both measured reports hit the same primary desks, so timing and read order matter.
            release["audience"] = desks[:2]
    for source in scenario["evidence"]:
        observation = information["observations"][source["id"]]
        model = information["model"]
        index = model["features"].index(observation["feature"]) + 1
        z = min(2, abs(observation["value"] - model["mean"][index]) / sqrt(model["covariance"][index][index]))
        source["affect"] = affect(neutral=.2, surprise=.3 + .3 * z)
    for index, row in enumerate(draws):
        tick = 1 if index == 0 else 2
        audience = desks[:2] if index < 2 else recipients.sample(relays, min(2, len(relays)))
        scenario["evidence"].append({
            "id": row["source_id"], "claim": row["source_id"], "origin": row["publisher"],
            "content": row["post"], "available_tick": tick, "salience": .5,
            "affect": affect(neutral=.35, surprise=.18),
        })
        scenario["events"].append({"kind": "release", "tick": tick, "source_id": row["source_id"], "audience": audience})
    scenario["provenance"]["persona_evidence"] = [
        {"source_id": source, "published_at": row["published_at"]} for source, row in
        sorted(information["observations"].items())
    ] + [{key: row[key] for key in ("source_id", "url", "published_at")} for row in draws]
    del scenario["historical_prior"]
    return scenario


def apply_judgments(scenario, judgments):
    if judgments.keys() != scenario["actors"].keys():
        raise ValueError("Judgments need to cover the exact roster")
    scenario = deepcopy(scenario)
    scenario["persona_layer"]["use_priors"] = True
    for actor, judgment in judgments.items():
        scenario["actors"][actor]["prior_yes"] = judgment["probability_yes"]
        scenario["actors"][actor]["persona"]["judgment"] = judgment
    return scenario


async def run_future(scenario, seed, platform, checkpoint=None, *, intervention=None):
    if checkpoint is None:
        checkpoint, = await checked_prefix(scenario, through=0, platform=platform)
    job = {"kind": "world_future", "protocol": 1, "checkpoint": checkpoint, "seed": seed,
           "through": DEADLINE, "platform": platform, "intervention": intervention}
    result = await asyncio.to_thread(execute_world_future, job)
    frames = await verified_world_frames(job, result)
    transitions = [frame["payload"]["events"][0]["transition"] for frame in frames]
    forecaster = scenario["information_forecast"]["actor"]
    trace = {
        "seed": str(seed), "probability_yes": result["probability_yes"], "journal_sha256": result["journal_sha256"],
        "forecaster_sources": transitions[-1]["event_forecast"]["attended_source_ids"],
        "read_trace": [{actor: report["attended_source_ids"] for actor, report in row["actors"].items()}
                       for row in transitions],
        "share_trace": [[{key: action[key] for key in ("actor_id", "offered_source", "action")}
                         | {"delivery_tick": action.get("delivery_tick")} for action in row["actions"]]
                        for row in transitions],
        "probability_path": [row["probability_yes"] for row in transitions],
        "local_probability_paths": {
            actor: [transitions[0]["actors"][actor]["local_forecast"]["probability_before"],
                    *(row["actors"][actor]["local_forecast"]["probability_after"] for row in transitions)]
            for actor in scenario["actors"]
        } if "persona_layer" in scenario else {},
    }
    if "investigation" in scenario:
        trace["archive_trace"] = [{"tick": row["tick"], "requests": row["archive_requests"],
                                   "deliveries": [event for event in row["events"]
                                                  if event["kind"] == "archive_delivery"]}
                                  for row in transitions]
    return trace


def summarize(rows):
    metrics = {"events": len(rows),
               "mean_brier": {arm: fmean(row["brier"][arm] for row in rows) for arm in ARMS}}
    for candidate, control in (("full_profile", "original"), ("full_profile", "shared_prior"),
                               ("full_profile", "role_only"), ("role_only", "shared_prior")):
        a, b = candidate, control
        deltas = [row["brier"][b] - row["brier"][a] for row in rows]
        paired = [(future["arms"][a], future["arms"][b]) for row in rows for future in row["futures"]]
        metrics[f"{a}_vs_{b}"] = {
            "brier_gain": fmean(deltas),
            "brier_wins": sum(gain > 1e-12 for gain in deltas),
            "brier_losses": sum(gain < -1e-12 for gain in deltas),
            "events_probability_changed": sum(abs(row["probabilities"][a] - row["probabilities"][b]) > 1e-12
                                              for row in rows),
            "futures_read_trace_changed": sum(a["read_trace"] != b["read_trace"] for a, b in paired),
            "futures_share_trace_changed": sum(a["share_trace"] != b["share_trace"] for a, b in paired),
            "futures_forecaster_evidence_changed": sum(a["forecaster_sources"] != b["forecaster_sources"] for a, b in paired),
        }
        if len(rows) == 24:
            metrics[f"{a}_vs_{b}"]["month_bootstrap_95_interval"] = _cluster_interval([
                {"reference_month": row["reference_month"], "brier_gain": gain}
                for row, gain in zip(rows, deltas, strict=True)
            ])
    return metrics


async def benchmark(args):
    judgments = json.loads(args.judgments.read_bytes())
    design = judgments["design"]
    roster = make_roster(design["master_seed"], len(design["roster"]), version=design.get("roster_version", 1))
    if design["roster"] != roster or len(roster) != 16:
        raise ValueError("Use validated judgments for exactly 16 seeded agents")
    events_path, outcomes_path = MACRO / "events.json", MACRO / "comparisons.json"
    events = json.loads(events_path.read_bytes())["events"]
    outcomes = {row["event_id"]: row["outcome"] for row in json.loads(outcomes_path.read_bytes())["events"]}
    supplement_path = SOURCE_ROOT / "sources.json"
    vintages_path = SOURCE_ROOT / "industrial-production-vintages.json"
    supplemental = json.loads(supplement_path.read_bytes())
    vintages = json.loads(vintages_path.read_bytes())
    if len(events) != 24 or {row["event_id"] for row in events} != outcomes.keys() or outcomes.keys() != supplemental.keys():
        raise ValueError("Require the frozen 24-event cohort and its full source pack")
    for family, arms in judgments["families"].items():
        for arm in ("role", "profile"):
            validate_judgments([{"actor": actor, **{key: item[key] for key in
                                ("probability_yes", "rationale", "watch_for")}}
                                for actor, item in arms[arm].items()], roster)
    rows = []
    for original, family, month in compile_cohort(events, MEASUREMENTS, calibrations(TRAINING, PCE_HISTORY)):
        key = original["forecast"]["event_id"]
        if args.event and key != args.event:
            continue
        seeds = await matched_seeds(original, FUTURES, args.platform)
        original["information_forecast"]["attention_policy"] = "information_gain"
        original_checkpoint, = await checked_prefix(original, through=0, platform=args.platform)
        baseline = original | {"historical_prior": design["historical_base_rates"][family]}
        futures = []
        for seed in seeds:
            draws = draw_sources(baseline, supplemental[key], vintages, seed)
            shared = configure_world(baseline, roster, draws, design["master_seed"], seed)
            settings = (original, shared, apply_judgments(shared, judgments["families"][family]["role"]),
                        apply_judgments(shared, judgments["families"][family]["profile"]))
            runs = await asyncio.gather(*(run_future(scenario, seed, args.platform,
                                                     original_checkpoint if arm == "original" else None)
                                          for arm, scenario in zip(ARMS, settings, strict=True)))
            futures.append({"sources": shared["provenance"]["persona_evidence"],
                            "arms": dict(zip(ARMS, runs, strict=True))})
        probabilities = {arm: fmean(future["arms"][arm]["probability_yes"] for future in futures) for arm in ARMS}
        rows.append({"event_id": key, "family": family, "reference_month": month,
                     "cutoff": original["forecast"]["source_cutoff_at"], "outcome": outcomes[key],
                     "probabilities": probabilities, "brier": {arm: binary_brier(p, outcomes[key])
                                                              for arm, p in probabilities.items()},
                     "futures": futures})
        print(f"{key}: verified {len(ARMS) * FUTURES} runs", flush=True)
    if not rows:
        raise ValueError("No frozen event matched")
    metrics = {"all": summarize(rows), **{family: summarize([row for row in rows if row["family"] == family])
                                         for family in {row["family"] for row in rows}}}
    write_json(args.output, {"design": {
        "agents": len(roster), "futures_per_arm": FUTURES, "sources_per_persona_future": SOURCES,
        "platform": args.platform, "master_seed": design["master_seed"], "through_tick": DEADLINE,
        "verified_runs": len(rows) * len(ARMS) * FUTURES,
        "digests": {path.name: sha256_file(path) for path in
                    (events_path, outcomes_path, supplement_path, vintages_path, args.judgments)},
    }, "metrics": metrics, "events": rows})
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--platform", choices=("memory", "oasis"), default="memory")
    parser.add_argument("--event", help="Run only one frozen event for debugging")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(benchmark(args))["all"], indent=2))
