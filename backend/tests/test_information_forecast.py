import asyncio
import json
from collections import Counter
from math import erfc, sqrt

import numpy as np
import pytest

from app.prescience.information_forecast import JointReleaseModel
from app.prescience.round_journal import fingerprint, initial_payload, read_journal
from app.prescience.world_ensemble import members, plan
from app.prescience.world_simulation import WorldSimulation
from scripts.compare_macro_attention import JUNE_EVENT_ID, MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, calibrations, compile_cohort
from scripts.run_world_simulation import JOURNAL
from scripts.world_future import execute_world_future, materialize_world_future
from scripts.world_presets import NETWORK


def frozen_cohort(measurements=MEASUREMENTS):
    events = json.loads((MACRO / "events.json").read_bytes())["events"]
    return list(compile_cohort(events, measurements, calibrations(TRAINING, PCE_HISTORY)))


def test_joint_forecast_conditions_on_measurements_and_discounts_overlap():
    model = JointReleaseModel(
        ("cpi", "ppi", "unrelated"), np.zeros(4),
        np.array([[1, 0.8, 0.64, 0], [0.8, 1, 0.8, 0], [0.64, 0.8, 1, 0], [0, 0, 0, 1]]),
    )
    p_yes = model.estimate({"cpi": 1}, 0)
    assert p_yes == pytest.approx(0.5 * erfc(-0.8 / sqrt(2 * (1 - 0.8 ** 2))))
    assert model.gain_bits("ppi", {}, 0) > 0
    assert model.gain_bits("ppi", {"cpi": 1}, 0) == pytest.approx(0, abs=1e-15)
    assert model.gain_bits("cpi", {"cpi": 1}, 0) == 0
    assert model.gain_bits("unrelated", {}, 0) == 0
    assert model.estimate({"cpi": 1, "ppi": -1}, 0) == pytest.approx(p_yes)


@pytest.mark.asyncio
async def test_june_attention_fork_shares_inputs_and_preserves_forecast_provenance(tmp_path):
    original_network = fingerprint(NETWORK)
    scenario = next(s for s, _, _ in frozen_cohort() if s["forecast"]["event_id"] == JUNE_EVENT_ID)
    assert fingerprint(NETWORK) == original_network
    world = WorldSimulation.from_scenario(scenario)
    assert world.report()["probability_yes"] == world.report()["event_forecast"]["probability_yes"]
    for _ in range(3):
        await world.step()
    initial = world.report()["event_forecast"]
    assert initial["attended_source_ids"] == ["bls-core_cpi-2026-06"]

    payload = initial_payload({"simulation": world.snapshot()})
    manifest = plan({"sha256": fingerprint(payload), "payload": payload}, count=1, seed=7, through=3,
                    platform="memory", intervention={"attention_policy": "information_gain"})
    results = {}
    for item in members(manifest):
        result = await asyncio.to_thread(execute_world_future, item["job"])
        replay = tmp_path / item["arm"]
        await materialize_world_future(item["job"], result, replay)
        _, (frame,) = read_journal(replay / JOURNAL)
        results[item["arm"]] = frame["payload"]["events"][0]["transition"]
    default, information = results["baseline"], results["intervention"]
    before, after = default["actors"]["reporter"], information["actors"]["reporter"]
    assert before["observed_source_ids"] == after["observed_source_ids"]
    assert before["attended_source_ids"] == ["bea-core-pce-2026-05"]
    assert after["attended_source_ids"] == ["bls-ppi-2026-06"]
    assert after["attention"][0]["information_gain_bits"] > after["attention"][1]["information_gain_bits"] > 0
    assert default["event_forecast"]["model_sha256"] == information["event_forecast"]["model_sha256"]
    assert information["probability_yes"] < initial["probability_yes"] < default["probability_yes"]

    # Peeking at the realized candidate value would change the rank in some situations.
    # The bound forecaster receives only its feature ID and the observations already read.
    model = world.forecaster
    source = "bls-ppi-2026-06"
    original = model.gain_bits(source, initial["attended_source_ids"])
    scenario["information_forecast"]["observations"][source]["value"] = 10
    revised = WorldSimulation.from_scenario(scenario).forecaster
    assert revised.gain_bits(source, initial["attended_source_ids"]) == original
    assert model.gain_bits(source, (*initial["attended_source_ids"], source)) == 0


def test_cohort_covers_every_family_and_rejects_late_measurements(tmp_path):
    cohort = frozen_cohort()
    assert Counter(family for _, family, _ in cohort) == {"core_pce": 8, "headline_cpi": 8, "unemployment": 8}

    invalid = tmp_path / "measurements.csv"
    invalid.write_text(MEASUREMENTS.read_text().replace("2026-07-15,0.1", "2026-07-30,0.1"))
    with pytest.raises(ValueError, match="Unexpected vintage"):
        frozen_cohort(invalid)


@pytest.mark.asyncio
async def test_actor_sharing_uses_expected_gain_and_recipient_read_receipts():
    scenario = next(s for s, _, _ in frozen_cohort() if s["forecast"]["event_id"] == JUNE_EVENT_ID)
    scenario["information_forecast"]["attention_policy"] = "information_gain"
    scenario["followers"]["researcher"] = ["reporter"]
    scenario["actors"]["researcher"]["profile"]["attention_slots"] = 2
    cpi, ppi, pce = "bls-core_cpi-2026-06", "bls-ppi-2026-06", "bea-core-pce-2026-05"
    for event in scenario["events"]:
        if event.get("source_id") == cpi:
            event["audience"] = ["reporter", "researcher"]
        elif event.get("source_id") in (ppi, pce):
            event["audience"] = ["researcher"]

    current = WorldSimulation.from_scenario(scenario)
    proposed = WorldSimulation.from_scenario(scenario)
    proposed.set_sharing_policy("information_gain")
    for sim in (current, proposed):
        await sim.step()
    assert (await current.step())["actions"][0]["offered_source"] == cpi
    assert (await proposed.step())["actions"] == []  # The only recipient already read CPI.
    restored = WorldSimulation.from_snapshot(proposed.snapshot())
    default_round, gain_round = await current.step(), await proposed.step()
    assert await restored.step() == gain_round
    assert default_round["actions"][0]["offered_source"] == pce
    share, = gain_round["actions"]
    assert share["offered_source"] == ppi
    assert share["recipient_information_gain_bits"] == {"reporter": proposed.forecaster.gain_bits(ppi, [cpi])}
    assert share["expected_information_gain_bits"] > proposed.forecaster.gain_bits(pce, [cpi])
    local = gain_round["actors"]["researcher"]["local_forecast"]
    assert set(local["attended_source_ids"]) == {cpi, ppi, pce}
    assert local["probability_before"] == proposed.forecaster.estimate([cpi])
    assert local["probability_after"] == proposed.forecaster.estimate([cpi, ppi, pce])
    assert (await proposed.step())["event_forecast"]["attended_source_ids"] == [cpi, ppi]
    assert (await current.step())["event_forecast"]["attended_source_ids"] == [pce, cpi]
