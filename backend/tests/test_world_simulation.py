import json
import sqlite3
from argparse import Namespace

import pytest

from app.prescience.world_oasis import WorldOasis
from app.prescience.world_simulation import WorldSimulation
from scripts.run_world_simulation import audit, compare, run, score, trace


@pytest.fixture
def scenario():
    return {
        "version": 1,
        "seed": 47,
        "forecast": {
            "event_id": "rail-opening", "question": "Will the westbound rail line open by Friday?",
            "settlement_rule": "Yes if a passenger train runs westbound by Friday.",
        },
        "actors": {
            "reporter": {"group": "newsroom", "prior_yes": 0.5, "share_budget": 2,
                         "profile": {"openness": 1, "default_trust": 1}},
            "reader": {"group": "subscribers", "prior_yes": 0.5, "profile": {}},
            "bystander": {"group": "other", "prior_yes": 0.5, "profile": {}},
        },
        "followers": {"reporter": ["reader"]},
        "evidence": [
            {"id": "progress", "claim": "works-completed", "origin": "transport-office",
             "content": "Track repairs are nearly complete.", "probability_yes": 0.65},
            {"id": "inspection", "claim": "safety-certified", "origin": "safety-inspector",
             "content": "The track passed its final safety inspection.", "probability_yes": 0.85,
             "available_tick": 2},
            {"id": "completion", "claim": "opening-confirmed", "origin": "operator",
             "content": "The first train has arrived.", "probability_yes": 1.0, "available_tick": 4},
        ],
        "events": [
            {"kind": "release", "tick": 0, "source_id": "progress", "audience": ["newsroom"]},
            {"kind": "release", "tick": 4, "source_id": "completion"},
            {"kind": "settlement", "tick": 4, "outcome": 1},
        ],
    }


def native_trace(database, through_tick):
    with sqlite3.connect(database) as db:
        return db.execute(
            "SELECT user_id, created_at, action, info FROM trace WHERE created_at <= ? ORDER BY rowid",
            (through_tick,),
        ).fetchall()


@pytest.mark.asyncio
async def test_oasis_world_checkpoint_branches_private_news_and_freezes_forecast(scenario, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simulation = WorldSimulation.from_scenario(scenario)
    prefix_path = tmp_path / "prefix.db"
    async with WorldOasis(prefix_path, simulation.platform_actors) as platform:
        direct = await simulation.step(platform)
        assert direct["actors"]["reporter"]["observed_source_ids"] == ["progress"]
        assert direct["actors"]["reader"]["observed_source_ids"] == []
        assert direct["actions"][0]["offered_source"] == "progress"
        relayed = await simulation.step(platform)
        assert relayed["actors"]["reader"]["observed_source_ids"] == ["progress"]
        assert relayed["actors"]["bystander"]["observed_source_ids"] == []
        prefix_ids = platform.post_ids
        assert set(prefix_ids) == {direct["events"][0]["id"], relayed["events"][0]["id"]}
        actor_ids = platform.actor_ids

    checkpoint = json.loads(json.dumps(simulation.snapshot()))
    baseline = WorldSimulation.from_snapshot(checkpoint)
    targeted = WorldSimulation.from_snapshot(checkpoint)
    intervention = targeted.intervene("inspection", ("newsroom",), tick=2)
    baseline_path = tmp_path / "baseline.db"
    targeted_path = tmp_path / "targeted.db"
    async with (
        WorldOasis(baseline_path, baseline.platform_actors) as baseline_platform,
        WorldOasis(targeted_path, targeted.platform_actors) as targeted_platform,
    ):
        await baseline.replay_platform(baseline_platform)
        await targeted.replay_platform(targeted_platform)
        assert baseline_platform.post_ids == targeted_platform.post_ids == prefix_ids
        assert baseline.last_forecast == targeted.last_forecast == relayed["probability_yes"]
        first_control = await baseline.step(baseline_platform)
        first_targeted = await targeted.step(targeted_platform)
        assert first_control["probability_yes"] == relayed["probability_yes"]
        assert first_targeted["probability_yes"] > first_control["probability_yes"]
        assert first_targeted["actors"]["reporter"]["observed_source_ids"] == ["inspection"]
        assert first_targeted["actors"]["reader"]["observed_source_ids"] == []
        second_control = await baseline.step(baseline_platform)
        second_targeted = await targeted.step(targeted_platform)
        assert second_targeted["actors"]["reader"]["observed_source_ids"] == ["inspection"]
        assert second_targeted["actors"]["bystander"]["observed_source_ids"] == []
        assert second_targeted["probability_yes"] > first_targeted["probability_yes"]
        share = second_targeted["events"][0]
        assert (share["kind"], share["actor_id"], share["source_id"]) == ("share", "reporter", "inspection")
        target_post = targeted_platform.post_ids[intervention.event_id]
        share_post = targeted_platform.post_ids[share["id"]]

        for branch, platform, before in (
            (baseline, baseline_platform, second_control), (targeted, targeted_platform, second_targeted),
        ):
            settled = await branch.step(platform)
            assert settled["outcome"] == 1
            assert settled["probability_yes"] == before["probability_yes"]
            assert settled["actors"] == {} and settled["actions"] == []
            assert branch.report()["forecast_tick"] == 3
            with pytest.raises(ValueError, match="settled"):
                await branch.step(platform)

    prefix_trace = native_trace(prefix_path, 1)
    assert native_trace(baseline_path, 1) == native_trace(targeted_path, 1) == prefix_trace
    with sqlite3.connect(targeted_path) as db:
        assert db.execute("SELECT original_post_id FROM post WHERE post_id = ?", (share_post,)).fetchone() == (
            target_post,
        )
        rows = db.execute(
            "SELECT user_id, created_at, info FROM trace WHERE action = 'refresh' AND created_at IN (2, 3) ORDER BY rowid",
        )
        assert [(actor, tick, [post["post_id"] for post in json.loads(info)["posts"]]) for actor, tick, info in rows] == [
            (actor_ids["reporter"], 2, [target_post]),
            (actor_ids["reader"], 3, [share_post]),
        ]


@pytest.mark.asyncio
async def test_world_runner_audits_branch_and_scores_frozen_forecast(scenario, tmp_path):
    config = tmp_path / "scenario.json"
    config.write_text(json.dumps(scenario))
    baseline, branch = tmp_path / "baseline", tmp_path / "branch"
    await run(Namespace(command="run", scenario=config, platform="memory", policy="state", output=baseline, through=4))
    await run(Namespace(command="branch", from_run=baseline, at=1, through=4, output=branch,
                        intervene="inspection", intervention_tick=None, audience=["newsroom"]))
    comparison = compare(baseline, branch)
    assert comparison["reach"]["baseline"]["observed"] == []
    assert comparison["reach"]["intervention"]["observed"] == ["reader", "reporter"]
    assert comparison["change"] > 0
    assert (await audit(baseline))["status"] == "verified"
    assert (await audit(branch))["ticks_replayed"] == 3
    reported = trace(branch, "reader")
    assert reported["ticks"][1]["effects"][0]["via"] == "reporter"

    outcome = tmp_path / "outcome.json"
    assert score(branch, outcome)["brier_score"] is None
    outcome.write_text(json.dumps({**scenario["forecast"], "outcome": 1}))
    assert score(branch, outcome)["brier_score"] == (1 - comparison["intervention_probability_yes"]) ** 2

    report = branch / "report.json"
    changed = json.loads(report.read_bytes())
    changed["probability_yes"] = 0.1
    report.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="disagrees"):
        await audit(branch)


@pytest.mark.asyncio
async def test_failed_decision_can_resume_from_the_last_checkpoint(scenario):
    simulation = WorldSimulation.from_scenario(scenario)
    checkpoint = simulation.snapshot()

    async def invalid_choice(_):
        return {"action": "invent-news"}

    with pytest.raises(ValueError, match="sharing"):
        await simulation.step(choose=invalid_choice)
    with pytest.raises(RuntimeError, match="Restore the last checkpoint"):
        await simulation.step()
    restored = WorldSimulation.from_snapshot(checkpoint)
    tick = await restored.step()
    assert tick["tick"] == 0
    assert tick["actions"][0]["offered_source"] == "progress"
