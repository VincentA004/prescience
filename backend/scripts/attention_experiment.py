"""Compile and run a paired attention experiment on one market contract."""

from argparse import Namespace
from copy import deepcopy
from math import log, log1p
from pathlib import Path
from tempfile import TemporaryDirectory

from app.prescience.forecast_report import binary_brier
from app.prescience.round_journal import fingerprint, initial_payload, read_journal, round_payload
from app.prescience.world_ensemble import members, plan
from app.prescience.world_oasis import WorldOasis
from app.prescience.world_simulation import WorldSimulation
from scripts.artifact_io import write_json
from scripts.benchmark_macro_ensemble import compile_scenario
from scripts.run_world_ensemble import MANIFEST, run_batch
from scripts.run_world_simulation import JOURNAL, audit, checkpoint, run

FORECASTER = "reporter"
FORK_TICK = 2
DEADLINE = 3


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


async def _attention_prefix(scenario, database=None, *, through):
    simulation = WorldSimulation.from_scenario(scenario)
    head = fingerprint(initial_payload({"simulation": simulation.snapshot()}))
    rounds = []

    async def step(platform):
        nonlocal head
        transition = await simulation.step(platform)
        payload = round_payload(transition["tick"], [{"actor_id": "world", "transition": transition}],
                                {"simulation": simulation.snapshot()}, head)
        head = fingerprint(payload)
        rounds.append({"sha256": head, "payload": payload})

    if database is None:
        for _ in range(through + 1):
            await step(None)
    else:
        async with WorldOasis(database, simulation.platform_actors) as platform:
            for _ in range(through + 1):
                await step(platform)
    return rounds


async def checked_prefix(scenario, *, through, platform="oasis"):
    if platform == "memory":
        return await _attention_prefix(scenario, through=through)
    with TemporaryDirectory(prefix="prescience-attention-prefix-") as work:
        prefix = await _attention_prefix(scenario, Path(work) / "oasis.db", through=through)
    if prefix != await _attention_prefix(scenario, through=through):
        raise RuntimeError("The shared checkpoint failed independent replay.")
    return prefix


async def sharing_jobs(scenario, *, pairs, platform, seed_checkpoint=None):
    if seed_checkpoint is None:
        seed_checkpoint = (await checked_prefix(scenario, through=FORK_TICK, platform=platform))[-1]
    seed_plan = plan(seed_checkpoint, count=pairs, seed=scenario["seed"], through=DEADLINE, platform=platform)
    seeds = [item["job"]["seed"] for item in members(seed_plan)]

    scenario = deepcopy(scenario)
    scenario["information_forecast"]["attention_policy"] = "information_gain"
    checkpoint, = await checked_prefix(scenario, through=0, platform=platform)
    manifest = plan(checkpoint, count=pairs, seed=scenario["seed"], through=DEADLINE,
                    platform=platform, intervention={"sharing_policy": "information_gain"})
    return checkpoint, [(item["arm"], item["pair"], {**item["job"], "seed": seeds[item["pair"]]})
                        for item in members(manifest)]


def score_attention(comparison, settlement):
    outcome = settlement["outcome"]
    scores = {
        label: {"brier": binary_brier(arm["probability_yes"], outcome),
                "log_loss": -log(arm["probability_yes"]) if outcome else -log1p(-arm["probability_yes"])}
        for label, arm in comparison["arms"].items()
    }
    return {**comparison, "outcome": outcome, "published_value": settlement["published_value"], "scores": scores}
