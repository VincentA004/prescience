import asyncio
import json
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import pytest

from app.prescience.round_journal import fingerprint
from app.prescience.world import Evidence, WorldEvent, WorldRuntime
from app.prescience.world_simulation import WorldSimulation
from scripts.export_liquidity_replay import replay_frame
from scripts.run_world_simulation import audit, checkpoint, run, trace
from scripts.world_future import execute_world_future, materialize_world_future, verify_world_future


SCENARIO = Path(__file__).resolve().parents[1] / "fixtures/world_simulation/liquidity-run.json"


def test_future_seed_epochs_do_not_reorder_earlier_events():
    world = WorldRuntime(42, {"actor": "group"},
                         [Evidence(key, key, "source", key) for key in ("a", "b")],
                         [WorldEvent(tick, "release", key) for tick in range(3) for key in ("a", "b")])
    first = world.step().events
    assert "seed_epochs" not in world.snapshot()
    world.fork_future(17)
    second = world.step().events
    world.fork_future(301)
    saved = json.loads(json.dumps(world.snapshot()))
    restored = WorldRuntime.from_snapshot(saved)
    assert restored.timeline == (*first, *second)
    assert [restored.seed_at(tick) for tick in (0, 1, 2)] == [42, 17, 301]
    assert restored.step() == world.step()
    saved["seed_epochs"][1]["after_tick"] = 5
    with pytest.raises(ValueError, match="seed epochs"):
        WorldRuntime.from_snapshot(saved)


@pytest.mark.asyncio
async def test_same_checkpoint_yields_retry_stable_paired_native_futures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = tmp_path / "saved"
    await run(Namespace(command="run", scenario=SCENARIO, platform="oasis", policy="state", output=original, through=0))
    parent = checkpoint(original, 0)
    original_state = parent["payload"]["actors"]["simulation"]
    job = {"kind": "world_future", "protocol": 1, "checkpoint": parent, "seed": 6131,
           "through": 4, "platform": "oasis", "intervention": None}
    baseline = await asyncio.to_thread(execute_world_future, job)
    assert baseline == await asyncio.to_thread(execute_world_future, job)
    altered = {**job, "intervention": {"source_id": "reserve-disclosure", "audience": ["contact-leads"], "tick": 1}}
    disclosure = await asyncio.to_thread(execute_world_future, altered)
    assert baseline["checkpoint_sha256"] == disclosure["checkpoint_sha256"] == parent["sha256"]
    assert baseline["seed"] == disclosure["seed"] == job["seed"]
    assert baseline["job_sha256"] != disclosure["job_sha256"]
    assert baseline["bank"]["withdrawals"][0] == disclosure["bank"]["withdrawals"][0]
    assert baseline["world_outcome"] == 1
    assert disclosure["world_outcome"] == 0

    for spec, result, label in ((job, baseline, "baseline"), (altered, disclosure, "disclosure")):
        assert result == await verify_world_future(spec, result)
        output = tmp_path / label
        report = await materialize_world_future(spec, result, output)
        assert (output / "oasis.db").is_file()
        assert report["committed_at"] is None and report["committed_before_deadline"] is None
        assert report["timing"] == "hypothetical_replay"
        assert (await audit(output))["journal_sha256"] == result["journal_sha256"]
        restored = checkpoint(output, 0)["payload"]["actors"]["simulation"]
        assert restored["brains"] == original_state["brains"]
        assert restored["bank"] == original_state["bank"]
        assert restored["platform_operations"] == original_state["platform_operations"]
        assert WorldSimulation.from_snapshot(restored).world.seed_at(0) == original_state["world"]["seed"]
    a = trace(tmp_path / "baseline", "broker")["ticks"][0]["bank_decisions"][0]
    b = trace(tmp_path / "disclosure", "broker")["ticks"][0]["bank_decisions"][0]
    assert a["preference_shock"] == b["preference_shock"]
    assert (a["action"], b["action"]) == ("withdraw", "wait")

    control_frame = replay_frame(checkpoint(tmp_path / "baseline", 1))
    disclosure_frame = replay_frame(checkpoint(tmp_path / "disclosure", 1))
    assert (control_frame["reserve"], disclosure_frame["reserve"]) == (0, 40)
    direct = next(row for row in disclosure_frame["events"] if row["kind"] == "intervention")
    assert direct["sender"] is None
    assert direct["recipients"] == ["broker", "caretaker"]
    assert {actor for actor, person in disclosure_frame["actors"].items()
            if any(entry["source"] == "reserve-disclosure" for entry in person["memory"])} == {"broker", "caretaker"}
    rumor_repost = next(row for row in disclosure_frame["events"] if row["sender"] == "shopkeeper")
    assert rumor_repost["recipients"] == original_state["scenario"]["followers"]["shopkeeper"]
    assert replay_frame(checkpoint(tmp_path / "baseline", 4))["failure"] == 2
    assert replay_frame(checkpoint(tmp_path / "disclosure", 4))["failure"] is None

    other = {**job, "seed": 6132}
    other_result = await asyncio.to_thread(execute_world_future, other)
    assert other_result["checkpoint_sha256"] == baseline["checkpoint_sha256"]
    assert other_result["replay"]["rounds"][0] != baseline["replay"]["rounds"][0]

    changed = deepcopy(disclosure)
    changed["bank"]["liquid_reserve"] += 1
    with pytest.raises(ValueError, match="independent world future replay"):
        await verify_world_future(altered, changed)
    corrupt = deepcopy(altered)
    corrupt["checkpoint"]["payload"]["round"] += 1
    with pytest.raises(ValueError, match="checkpoint digest"):
        await verify_world_future(corrupt, disclosure)
    corrupt["checkpoint"]["sha256"] = fingerprint(corrupt["checkpoint"]["payload"])
    with pytest.raises(ValueError, match="committed world boundary"):
        await verify_world_future(corrupt, disclosure)
