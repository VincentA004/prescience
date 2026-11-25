import json
from argparse import Namespace
from copy import deepcopy

import pytest

from app.prescience.world_simulation import WorldSimulation
from scripts import run_world_simulation as runner


@pytest.fixture
def scenario():
    return {
        "version": 1, "seed": 1904, "followers": {},
        "forecast": {"event_id": "current", "question": "Will it happen?", "source_cutoff_at": "2026-11-24T00:00:00Z"},
        "actors": {
            actor: {"group": "readers", "prior_yes": 0.5, "profile": {"openness": 1, "default_trust": 1}}
            for actor in ("alpha", "alpha-copy", "beta")
        },
        "events": [
            {"tick": 1, "kind": "release", "source_id": "direct", "audience": ["alpha"]},
            {"tick": 1, "kind": "release", "source_id": "direct-recap", "audience": ["beta"]},
            {"tick": 2, "kind": "release", "source_id": "plus", "audience": ["alpha", "alpha-copy"]},
            {"tick": 2, "kind": "release", "source_id": "minus", "audience": ["beta"]},
            {"tick": 3, "kind": "release", "source_id": "settlement-leak"},
            {"tick": 3, "kind": "settlement", "outcome": 1},
        ],
        "evidence": [
            {"id": key, "claim": claim, "origin": "survey", "content": key,
             "available_tick": tick, "probability_yes": estimate}
            for key, claim, tick, estimate in (
                ("direct", "report", 1, 0.6), ("direct-recap", "report", 1, 0.9), ("plus", "analysis-a", 2, 0.9),
                ("minus", "analysis-b", 2, 0.3), ("settlement-leak", "final-result", 3, 1.0),
            )
        ],
        "event_forecast": {
            "baseline_source_id": "direct", "scope": "forecast:weekly", "strength": 0.5,
            "source_groups": {"direct": "official", "direct-recap": "official", "plus": "panel",
                              "minus": "panel", "settlement-leak": "result"},
            "strategies": {"alpha": "a", "alpha-copy": "a", "beta": "b"},
            "history": [{
                "event_id": "previous", "scope": "forecast:weekly", "outcome": 1, "direct_probability_yes": 0.5,
                "strategy_probabilities_yes": {"a": 0.9, "b": 0.1},
                "forecast_at": "2026-11-01T00:00:00Z", "available_at": "2026-11-07T00:00:00Z",
            }],
        },
    }


@pytest.mark.asyncio
async def test_pool_deduplicates_and_reweights_only_attended_forecasts(scenario):
    sim = WorldSimulation.from_scenario(scenario)
    assert (await sim.step())["probability_yes"] == 0.5
    direct = await sim.step()
    assert direct["probability_yes"] == 0.6
    assert direct["population_probability_yes"] != 0.6
    assert direct["event_forecast"]["contributions"] == []

    result = await sim.step()
    forecast = result["event_forecast"]
    assert forecast["fixed_weight_probability_yes"] == pytest.approx(0.6)
    assert forecast["probability_yes"] > 0.6
    assert forecast["strategy_skills"]["a"]["brier_improvement"] == pytest.approx(0.24 / 9)
    assert forecast["strategy_skills"]["a"]["weight"] > forecast["strategy_skills"]["b"]["weight"]
    assert [(row["actor_id"], row["source_id"]) for row in forecast["contributions"][0]["proposals"]] == [
        ("alpha", "plus"), ("beta", "minus"),
    ]
    assert len(forecast["contributions"]) == 1

    restored = WorldSimulation.from_snapshot(sim.snapshot())
    settled = await restored.step()
    assert settled["probability_yes"] == result["probability_yes"]
    assert settled["event_forecast"] == forecast
    assert restored.report()["event_forecast"] == forecast


def test_forecaster_rejects_future_feedback_and_split_lineages(scenario):
    future = deepcopy(scenario)
    future["event_forecast"]["history"][0]["available_at"] = "2026-11-25T00:00:00Z"
    with pytest.raises(ValueError, match="available by"):
        WorldSimulation.from_scenario(future)

    scenario["event_forecast"]["source_groups"]["direct-recap"] = "appears-independent"
    with pytest.raises(ValueError, match="lineage"):
        WorldSimulation.from_scenario(scenario)


@pytest.mark.asyncio
async def test_numerical_anchor_waits_for_an_actor_to_read_its_source(scenario):
    scenario["actors"]["alpha"]["profile"]["attention_slots"] = 0
    scenario["event_forecast"]["anchor_requires_attention"] = True
    world = WorldSimulation.from_scenario(scenario)
    await world.step()
    report = await world.step()
    assert report["actors"]["alpha"]["observed_source_ids"] == ["direct"]
    assert report["event_forecast"]["direct_source_id"] is None
    assert report["probability_yes"] == 0.5


@pytest.mark.asyncio
async def test_novel_evidence_gets_attention_and_share_priority_within_actor_limits(scenario):
    scenario["actors"]["alpha"]["profile"].update(attention_slots=1, share_threshold=0.45)
    scenario["followers"] = {"alpha": ["beta"]}
    for event in scenario["events"]:
        if event.get("source_id") == "direct":
            event["tick"] = 2
    for source in scenario["evidence"]:
        if source["id"] == "direct":
            source["salience"] = 0.9
    baseline = WorldSimulation.from_scenario(scenario)
    scenario["event_forecast"]["prioritize_novel_evidence"] = True
    candidate = WorldSimulation.from_scenario(scenario)
    for _ in range(2):
        await baseline.step()
        await candidate.step()
    before, after = await baseline.step(), await candidate.step()
    assert before["actors"]["alpha"]["attended_source_ids"] == ["direct"]
    assert after["actors"]["alpha"]["attended_source_ids"] == ["plus"]
    assert after["actions"][0]["offered_source"] == "plus"
    assert after["event_forecast"]["direct_probability_yes"] == before["event_forecast"]["direct_probability_yes"]
    restored = WorldSimulation.from_snapshot(candidate.snapshot())
    assert await candidate.step() == await restored.step()


@pytest.mark.asyncio
async def test_world_scoring_creates_chronological_feedback(scenario, tmp_path, monkeypatch):
    scenario["forecast"].update(settlement_rule="The event occurs.", forecast_deadline_at="2026-11-25T00:00:00Z")
    monkeypatch.setattr(runner, "now_utc", lambda: "2026-11-24T01:00:00Z")
    config, output = tmp_path / "world.json", tmp_path / "run"
    config.write_text(json.dumps(scenario))
    await runner.run(Namespace(command="run", scenario=config, output=output, platform="memory", policy="state", through=2))
    assert (await runner.audit(output))["status"] == "verified"
    outcome_path = tmp_path / "outcome.json"
    with pytest.raises(ValueError, match="resolved"):
        runner.skill_record(output, outcome_path)

    outcome_path.write_text(json.dumps({**scenario["forecast"], "outcome": 1, "available_at": "2026-11-26T00:00:00Z"}))
    scored = runner.score(output, outcome_path)
    with pytest.raises(ValueError, match="not yet available"):
        runner.skill_record(output, outcome_path)
    monkeypatch.setattr(runner, "now_utc", lambda: "2026-11-26T01:00:00Z")
    record = runner.skill_record(output, outcome_path)
    assert record["direct_probability_yes"] == 0.6
    assert record["journal_sha256"] == runner.load_run(output)["journal_sha256"]
    assert record["strategy_probabilities_yes"] == pytest.approx({"a": 0.75, "b": 0.45})
    assert scored["comparators"]["direct"]["brier_score"] == pytest.approx(0.16)
