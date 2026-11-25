import json
from argparse import Namespace
from pathlib import Path

import pytest

from app.prescience.world_simulation import WorldSimulation
from scripts.run_world_simulation import audit, compare, run, trace

SCENARIO = Path(__file__).resolve().parents[1] / "fixtures/world_simulation/liquidity-run.json"


@pytest.mark.asyncio
async def test_ledger_conserves_cash_and_watches_only_earlier_confirmed_requests():
    world = WorldSimulation.from_scenario(json.loads(SCENARIO.read_bytes()))
    first = await world.step()
    assert all(not row["observed_withdrawals"] for row in first["bank"]["decisions"])
    assert ("clerk", "verify", 3) in [(row["actor_id"], row["action"], row["verification_tick"])
                                      for row in first["bank"]["decisions"]]
    second = await world.step()
    observed = {row["actor_id"]: row["observed_withdrawals"] for row in second["bank"]["decisions"]}
    assert observed["broker"] == observed["caretaker"] == ["shopkeeper"]
    assert observed["household"] == []

    saved = json.loads(json.dumps(world.snapshot()))
    restored = WorldSimulation.from_snapshot(saved)
    assert await world.step() == await restored.step()
    report = world.report()["bank"]
    assert report["failed_at"] == 2 and world.world.outcome is None
    assert sum(row["paid"] for row in report["withdrawals"]) + report["liquid_reserve"] == 60
    assert all(balance >= 0 for balance in report["balances"].values())
    assert len({row["actor_id"] for row in report["withdrawals"]}) == len(report["withdrawals"])
    assert (await world.step())["outcome"] is None
    assert (await world.step())["outcome"] == 1

    saved["bank"]["withdrawals"][0]["paid"] = 25
    with pytest.raises(ValueError, match="cash ledger"):
        WorldSimulation.from_snapshot(saved)


@pytest.mark.asyncio
async def test_targeted_disclosure_forks_a_real_oasis_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    baseline, disclosure = tmp_path / "baseline", tmp_path / "disclosure"
    await run(Namespace(command="run", scenario=SCENARIO, platform="oasis", policy="state", output=baseline, through=4))
    await run(Namespace(command="branch", from_run=baseline, at=0, through=4, output=disclosure,
                        intervene="reserve-disclosure", intervention_tick=1, audience=["contact-leads"]))
    report = compare(baseline, disclosure)
    assert report["bank"]["baseline"]["outcome"] == 1
    assert report["bank"]["intervention"]["outcome"] == 0
    assert report["bank"]["baseline"]["withdrawals"][0] == report["bank"]["intervention"]["withdrawals"][0]
    before = trace(baseline, "broker")["ticks"][1]["bank_decisions"][0]
    after = trace(disclosure, "broker")["ticks"][0]["bank_decisions"][0]
    assert before["preference_shock"] == after["preference_shock"]
    assert before["action"] == "withdraw" and after["action"] == "wait"
    assert after["fear_after"] < before["fear_after"]
    assert (await audit(baseline))["bank_decisions_replayed"] > 0
    assert (await audit(disclosure))["bank_decisions_replayed"] > 0
