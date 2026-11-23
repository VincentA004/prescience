import json
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

import pytest


@pytest.fixture
def twitter_run(tmp_path, monkeypatch):
    # OASIS configures its own file logs at import time.
    monkeypatch.chdir(tmp_path)
    from camel.models.stub_model import StubModel
    from camel.types import ModelType
    from oasis import Platform

    from app.prescience import action_controller
    from scripts.run_twitter_simulation import TwitterSimulationRunner

    class RecordingModel(StubModel):
        def __init__(self):
            super().__init__(ModelType.STUB)
            self.calls = []

        async def _arun(self, messages, response_format=None, tools=None):
            self.calls.append((messages, {tool["function"]["name"] for tool in tools or []}))
            return await super()._arun(messages, response_format, tools)

    def make(*, controlled=True, draw=0.0, schedule=((2,),), recommend=None):
        config = {
            "event_config": {
                "initial_posts": [
                    {"poster_agent_id": 0, "content": "Article A", "source_id": "a"},
                    {"poster_agent_id": 1, "content": "Hidden article B", "source_id": "b"},
                ]
            }
        }
        if controlled:
            config["prescience"] = {
                "seed": 17,
                "baseline": [0.5] * 7,
                "source_readouts": {"a": [1.0] * 7, "b": [0.0] * 7},
                "noise_scale": 0.0,
            }
        config_path = tmp_path / "simulation_config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        (tmp_path / "twitter_profiles.csv").write_text(
            "username,description,user_char\n"
            "alice,Alice,Reporter\n"
            "bob,Bob,Reporter\n"
            "chris,Chris,Reader\n"
            "devon,Devon,Reader\n",
            encoding="utf-8",
        )
        model = RecordingModel()
        runner = TwitterSimulationRunner(str(config_path), wait_for_commands=False)
        monkeypatch.setattr(runner, "_create_model", lambda: model)
        monkeypatch.setattr(
            runner,
            "_get_active_agents_for_round",
            lambda env, hour, round_number: [
                (actor_id, env.agent_graph.get_agent(actor_id))
                for actor_id in schedule[round_number]
            ],
        )
        monkeypatch.setattr(action_controller, "Random", lambda seed: SimpleNamespace(random=lambda: draw))

        async def update_recommendations(platform):
            originals = dict(platform.db.execute(
                "SELECT user_id, post_id FROM post WHERE original_post_id IS NULL"
            ))
            platform.db.execute("DELETE FROM rec")
            if originals:
                rows = recommend(platform.db, originals) if recommend else [(2, originals[0])]
                platform.db.executemany("INSERT INTO rec (user_id, post_id) VALUES (?, ?)", rows)
            platform.db.commit()

        monkeypatch.setattr(Platform, "update_rec_table", update_recommendations)
        return runner, model

    return make


def _read_trace(tmp_path):
    trace = tmp_path / "prescience_actions.jsonl"
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


@pytest.mark.asyncio
async def test_reposts_use_actor_observations_and_skip_previously_reposted_copies(twitter_run, tmp_path):
    def recommend(db, originals):
        copy = db.execute("SELECT post_id FROM post WHERE user_id = 3").fetchone()
        if copy:
            return [(2, copy[0])]
        return [(2, originals[0]), (3, originals[0])]

    runner, model = twitter_run(schedule=((0, 2, 3), (2,)), recommend=recommend)
    await runner.run(max_rounds=2)

    with sqlite3.connect(tmp_path / "twitter_simulation.db") as db:
        originals = dict(db.execute("SELECT user_id, post_id FROM post WHERE original_post_id IS NULL"))
        reposts = db.execute(
            "SELECT user_id, post_id, original_post_id FROM post WHERE original_post_id IS NOT NULL "
            "ORDER BY user_id"
        ).fetchall()
    assert originals[1] > originals[0]
    assert [(actor, target) for actor, _, target in reposts] == [(2, originals[0]), (3, originals[0])]

    trace = _read_trace(tmp_path)
    actor_two = [entry for entry in trace if entry["actor_id"] == 2]
    assert [entry["event"] for entry in actor_two] == ["feed_observation", "decision", "result"] * 2
    assert actor_two[0]["post_ids"] == [originals[0]]
    assert actor_two[1]["state"]["applied_source_id"] == "a"
    assert actor_two[1]["state"]["state_after"] == [0.625] * 7
    assert actor_two[2]["result"] == {"success": True, "post_id": reposts[0][1]}
    assert actor_two[3]["post_ids"] == [reposts[1][1]]
    assert actor_two[4]["state"]["observed_source_ids"] == ["a"]
    assert actor_two[4]["state"]["applied_source_id"] is None
    assert actor_two[4]["repost"]["target"] is None
    assert actor_two[5]["action"] == "llm_fallback"

    author_update = next(
        entry for entry in trace if entry["actor_id"] == 0 and entry["event"] == "decision"
    )
    assert author_update["state"]["applied_source_id"] == "a"
    assert author_update["repost"]["target"] is None
    assert len(model.calls) == 2  # The author and actor 2's second activation.
    memory, _ = runner.agent_graph.get_agent(2).memory.get_context()
    assert any("Article A" in message["content"] for message in memory)
    assert all("Hidden article B" not in message["content"] for message in memory)


@pytest.mark.asyncio
@pytest.mark.parametrize("controlled", [True, False])
async def test_fallback_reuses_feed_and_only_controlled_mode_hides_repost(twitter_run, tmp_path, controlled):
    runner, model = twitter_run(controlled=controlled, draw=0.99)
    await runner.run(max_rounds=1)

    [(messages, tools)] = model.calls
    expected_tools = {action.value for action in runner.AVAILABLE_ACTIONS}
    if controlled:
        expected_tools.remove("repost")
    assert tools == expected_tools
    assert any("Article A" in message["content"] for message in messages)
    assert all("Hidden article B" not in message["content"] for message in messages)

    with sqlite3.connect(tmp_path / "twitter_simulation.db") as db:
        refreshes = db.execute("SELECT user_id FROM trace WHERE action = 'refresh'").fetchall()
        reposts = db.execute("SELECT user_id FROM trace WHERE action = 'repost'").fetchall()
    assert refreshes == [(2,)]
    assert not reposts
    assert runner.env.platform.sandbox_clock.time_step == 2  # Initial posts and one round.
    if controlled:
        record = _read_trace(tmp_path)[-1]
        assert record["action"] == "llm_fallback"
    else:
        assert not (tmp_path / "prescience_actions.jsonl").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("corrupt_actor", [True, False])
async def test_rejects_wrong_actor_or_unobserved_winning_target(twitter_run, tmp_path, monkeypatch, corrupt_actor):
    from app.prescience.action_controller import ActionController, ObservedPost

    runner, model = twitter_run()
    decide = ActionController.decide

    def corrupt_decision(self, state, **kwargs):
        decision = decide(self, state, **kwargs)
        if corrupt_actor:
            return replace(decision, actor_id=1)
        (hidden_id,) = runner.env.platform.db.execute("SELECT post_id FROM post WHERE user_id = 1").fetchone()
        return replace(decision, target=ObservedPost(hidden_id, 1))

    monkeypatch.setattr(ActionController, "decide", corrupt_decision)
    with pytest.raises(RuntimeError, match="Invalid native repost target for actor 2"):
        await runner.run(max_rounds=1)

    with sqlite3.connect(tmp_path / "twitter_simulation.db") as db:
        assert db.execute("SELECT COUNT(*) FROM trace WHERE action = 'repost'").fetchone() == (0,)
    assert _read_trace(tmp_path)[-1]["event"] == "error"
    assert json.loads((tmp_path / "env_status.json").read_text())["status"] == "stopped"
    assert not model.calls
