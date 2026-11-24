import asyncio
import hashlib
import json
import sqlite3
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def test_quote_first_in_oasis_feed_uses_own_report_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from oasis.social_platform.platform_utils import PlatformUtils

    from app.prescience.oasis_compat import fix_quote_feed_renderer

    original = (1, 4, None, "Source text", None, 0, 0, 0, 0)
    quote = (2, 5, 1, "Source text", "Context from the reader", 1, 0, 0, 0)
    repost = (3, 6, 2, None, None, 2, 0, 0, 0)
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE post (post_id INTEGER, user_id INTEGER, original_post_id INTEGER, content TEXT,
                quote_content TEXT, created_at INTEGER, num_likes INTEGER, num_dislikes INTEGER,
                num_shares INTEGER, num_reports INTEGER);
            CREATE TABLE comment (comment_id INTEGER, post_id INTEGER, user_id INTEGER, content TEXT,
                created_at INTEGER, num_likes INTEGER, num_dislikes INTEGER);
            INSERT INTO comment VALUES (8, 2, 7, 'A comment on the quote', 2, 0, 0);
        """)
        db.executemany("INSERT INTO post VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            (*original, 0), (*quote, 2), (*repost, 0),
        ])
        utils = PlatformUtils(db, db.cursor(), None, None, False, None)
        fix_quote_feed_renderer(SimpleNamespace(pl_utils=utils))
        quoted, source, copied = utils._add_comments_to_posts([quote, original, repost])

    assert quoted["post_id"] == 2 and quoted["num_reports"] == 2
    assert quoted["content"] == (
        "[Warning: This post has been reported 2 times]\n"
        "User 5 quoted a post from User 4. Quote content: Context from the reader. Original Content: Source text"
    )
    assert [row["comment_id"] for row in quoted["comments"]] == [8]
    assert source["post_id"] == 1 and source["num_reports"] == 0
    assert copied["post_id"] == 3 and copied["num_reports"] == 2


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

    def make(*, controlled=True, draw=0.0, schedule=((2,),), recommend=None, forecast=False,
             beta=1.0, clip_readouts=None):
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
                "beta": beta,
            }
        if forecast:
            config["forecast"] = {
                "question": "Will the ballot fixture pass?",
                "settlement_rule": "Yes if the vote is recorded as approved.",
                "seed": 47,
            }
        if clip_readouts is not None:
            from app.prescience.multimodal import CACHE_FILE

            (tmp_path / CACHE_FILE).write_bytes(clip_readouts)
            config["multimodal_readouts"] = {"file": CACHE_FILE, "variant": "audio_language"}
            if controlled:
                del config["prescience"]["baseline"]
                del config["prescience"]["source_readouts"]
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


def _mock_forecast_client(monkeypatch, runner, reply):
    class Client:
        def __init__(self):
            self.create = AsyncMock(side_effect=reply)
            self.chat = SimpleNamespace(completions=self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

    client = Client()
    monkeypatch.setattr(runner, "_create_forecast_client", lambda: client)
    return client.create


def _forecast_reply(probability=0.75, citations=()):
    raw = json.dumps({"probability_yes": probability, "supporting_observation_ids": list(citations)})
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=raw))])


def test_fenced_ballot_accepts_exact_json_and_keeps_citation_validation():
    from app.prescience.forecast import _decode_ballot

    raw = '```json\n{"probability_yes": 0.4, "supporting_observation_ids": ["budget"]}\n```'
    assert _decode_ballot(raw, "stop", {"budget"}, allow_json_fence=True)["probability_yes"] == 0.4
    with pytest.raises(ValueError, match="had not observed"):
        _decode_ballot(raw, "stop", {"agenda"}, allow_json_fence=True)
    with pytest.raises(ValueError, match="Expected a JSON ballot"):
        _decode_ballot("Ballot follows\n" + raw, "stop", {"budget"}, allow_json_fence=True)
    with pytest.raises(ValueError, match="Expected a JSON ballot"):
        _decode_ballot(raw, "stop", {"budget"})


@pytest.mark.asyncio
@pytest.mark.parametrize("controlled", [False, True], ids=["stock", "beta-zero"])
async def test_openrouter_runs_actions_and_parallel_ballots_through_oasis(twitter_run, tmp_path, monkeypatch, controlled):
    import httpx
    from camel.models import openai_compatible_model
    from camel.models.stub_model import StubTokenCounter
    from openai import AsyncOpenAI

    from app import openrouter

    runner, _ = twitter_run(controlled=controlled, beta=0.0, draw=0.99, schedule=((2, 3),), forecast=True)
    monkeypatch.setattr(runner, "_create_model", type(runner)._create_model.__get__(runner))
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
    monkeypatch.setenv("OPENROUTER_MODEL", openrouter.DEFAULT_MODEL)
    monkeypatch.setenv("OPENROUTER_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("OPENROUTER_REQUESTS_PER_MINUTE", "20")
    budget = openrouter._RequestStarts(20)
    monkeypatch.setattr(openrouter, "_request_starts", lambda _: budget)
    action_tools = []
    ballot_seeds = []
    active = peak = 0

    async def complete(request):
        nonlocal active, peak
        body = json.loads(request.content)
        assert body["model"] == openrouter.DEFAULT_MODEL
        if tools := body.get("tools"):
            action_tools.append({tool["function"]["name"] for tool in tools})
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call-{len(action_tools)}", "type": "function",
                "function": {"name": "do_nothing", "arguments": "{}"},
            }]}
            finish = "tool_calls"
        else:
            ballot_seeds.append(body["seed"])
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
            finally:
                active -= 1
            message = {"role": "assistant", "content": '{"probability_yes":0.5,"supporting_observation_ids":[]}'}
            finish = "stop"
        return httpx.Response(200, json={
            "id": "completion-1", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        })

    def client(**kwargs):
        return AsyncOpenAI(http_client=httpx.AsyncClient(transport=httpx.MockTransport(complete)), **kwargs)

    monkeypatch.setattr(openai_compatible_model, "AsyncOpenAI", client)
    monkeypatch.setattr(openai_compatible_model, "OpenAITokenCounter", lambda _: StubTokenCounter())
    monkeypatch.setattr(openrouter, "AsyncOpenAI", client)

    await runner.run(max_rounds=1)

    assert peak == 2
    assert len(action_tools) == 2
    assert all(("repost" in tools) is not controlled for tools in action_tools)
    report = json.loads((tmp_path / "forecast_ballots.json").read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert len(set(ballot_seeds)) == 8
    assert all([ballot["actor_id"] for ballot in phase["ballots"]] == [0, 1, 2, 3] for phase in report["phases"].values())
    with sqlite3.connect(tmp_path / "twitter_simulation.db") as db:
        assert db.execute("SELECT COUNT(*) FROM trace WHERE action = 'do_nothing'").fetchone() == (2,)


@pytest.mark.asyncio
@pytest.mark.parametrize("controlled", [False, True], ids=["stock", "beta-zero"])
async def test_forecast_repair_stays_actor_local_and_does_not_change_simulation(twitter_run, tmp_path, monkeypatch, controlled):
    runner, action_model = twitter_run(controlled=controlled, beta=0.0, draw=0.99, forecast=True)
    attempted = False

    def reply(*, messages, **kwargs):
        nonlocal attempted
        context = json.loads(messages[1]["content"])
        actor = context["persona"]
        sources = [source["observation_id"] for source in context["observed_sources"]]
        if "chris" in actor.lower():
            assert "Hidden article B" not in json.dumps(context)
            if not attempted:
                attempted = True
                assert not sources
                return _forecast_reply(citations=["b"])
        return _forecast_reply(0.75 if sources else 0.25, sources)

    calls = _mock_forecast_client(monkeypatch, runner, reply)
    await runner.run(max_rounds=1)

    report = json.loads((tmp_path / "forecast_ballots.json").read_text(encoding="utf-8"))
    before = report["phases"]["pre_discussion"]
    after = report["phases"]["post_discussion"]
    assert report["status"] == "completed"
    assert (before["probability_yes"], after["probability_yes"]) == (0.5, 0.625)
    before_chris, after_chris = before["ballots"][2], after["ballots"][2]
    assert before_chris["prior_only"] and before_chris["probability_no"] == 0.75
    assert after_chris["supporting_observation_ids"] == ["a"]
    assert after["ballots"][3]["prior_only"]
    assert "had not observed" in before_chris["attempts"][0]["error"]
    assert "error" not in before_chris["attempts"][1]
    assert calls.await_count == 9
    first, repair = (calls.await_args_list[index].kwargs for index in (2, 3))
    assert repair["messages"][:2] == first["messages"]
    assert first["seed"] != repair["seed"]
    assert all("tools" not in entry.kwargs for entry in calls.await_args_list)
    assert len(action_model.calls) == 1
    messages, tools = action_model.calls[0]
    assert ("repost" in tools) is not controlled
    assert runner.forecast_settings.question not in json.dumps(messages)
    for _, agent in runner.agent_graph.get_agents():
        memory, _ = agent.memory.get_context()
        assert runner.forecast_settings.question not in json.dumps(memory)
        assert "supporting_observation_ids" not in json.dumps(memory)
    with sqlite3.connect(tmp_path / "twitter_simulation.db") as db:
        assert db.execute("SELECT user_id FROM trace WHERE action = 'refresh'").fetchall() == [(2,)]
        assert db.execute("SELECT COUNT(*) FROM trace WHERE action = 'interview'").fetchone() == (0,)
    assert runner.env.platform.sandbox_clock.time_step == 2


@pytest.mark.asyncio
async def test_forecast_recognizes_a_source_first_seen_as_a_native_repost(twitter_run, tmp_path, monkeypatch):
    def recommend(db, originals):
        copy = db.execute("SELECT post_id FROM post WHERE user_id = 2 AND original_post_id IS NOT NULL").fetchone()
        return [(3, copy[0])] if copy else [(2, originals[0])]

    runner, _ = twitter_run(beta=0.0, schedule=((2,), (3,)), recommend=recommend, forecast=True)

    def reply(*, messages, **kwargs):
        observations = json.loads(messages[1]["content"])["observed_sources"]
        return _forecast_reply(citations=[item["observation_id"] for item in observations])

    _mock_forecast_client(monkeypatch, runner, reply)
    await runner.run(max_rounds=2)

    with sqlite3.connect(tmp_path / "twitter_simulation.db") as db:
        (repost_id,) = db.execute("SELECT post_id FROM post WHERE user_id = 2").fetchone()
    report = json.loads((tmp_path / "forecast_ballots.json").read_text(encoding="utf-8"))
    assert report["phases"]["pre_discussion"]["ballots"][3]["prior_only"]
    ballot = report["phases"]["post_discussion"]["ballots"][3]
    assert ballot["supporting_observation_ids"] == ["a"]
    [source] = ballot["observed_sources"]
    assert (source["post_id"], source["kind"], source["step"]) == (repost_id, "feed", 2)
    assert "Article A" in source["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", [True, -0.01, float("nan"), 1.01], ids=["boolean", "negative", "nan", "too-large"])
async def test_unrepairable_ballot_fails_the_run_and_suppresses_the_phase_average(
    twitter_run, tmp_path, monkeypatch, bad_value,
):
    runner, action_model = twitter_run(controlled=False, forecast=True)

    def reply(*, messages, **kwargs):
        persona = json.loads(messages[1]["content"])["persona"]
        return _forecast_reply(bad_value if "chris" in persona.lower() else 0.5)

    _mock_forecast_client(monkeypatch, runner, reply)
    with pytest.raises(ValueError, match=r"Invalid pre_discussion forecast ballots after repair for actors \[2\]"):
        await runner.run(max_rounds=1)

    report = json.loads((tmp_path / "forecast_ballots.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert "post_discussion" not in report["phases"]
    phase = report["phases"]["pre_discussion"]
    assert "probability_yes" not in phase
    assert len(phase["ballots"]) == 4
    assert len(phase["ballots"][2]["attempts"]) == 2
    assert "probability_yes" not in phase["ballots"][2]
    assert not action_model.calls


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
@pytest.mark.parametrize("use_clip_cache", [False, True], ids=["text", "clip-cache"])
async def test_fallback_reuses_feed_and_only_controlled_mode_hides_repost(
    twitter_run, tmp_path, controlled, use_clip_cache,
):
    from app.prescience.state_engine import EMOTIONS

    clip_readouts = None
    if use_clip_cache:
        clip_readouts = json.dumps({
            "schema_version": 1, "emotion_order": EMOTIONS,
            "sources": {"a": {"content": "Article A"}, "b": {"content": "Hidden article B"}},
            "variants": {
                "full": {"baseline": [0.5] * 7, "source_readouts": {"a": [1.0] * 7, "b": [0.0] * 7}},
                "audio_language": {
                    "baseline": [0.5] * 7, "source_readouts": {"a": [0.75] * 7, "b": [0.0] * 7},
                },
            },
        }).encode()
    runner, model = twitter_run(controlled=controlled, draw=0.99, clip_readouts=clip_readouts)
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
    assert not (tmp_path / "forecast_ballots.json").exists()
    if controlled:
        record = _read_trace(tmp_path)[-1]
        assert record["action"] == "llm_fallback"
        state = _read_trace(tmp_path)[-2]["state"]
        assert state["applied_source_id"] == "a"
        assert state["state_after"] == [0.5625 if use_clip_cache else 0.625] * 7
    else:
        assert not (tmp_path / "prescience_actions.jsonl").exists()
    if use_clip_cache:
        saved = json.loads((tmp_path / "multimodal-input.json").read_text())
        assert saved == {"cache_sha256": hashlib.sha256(clip_readouts).hexdigest(), "variant": "audio_language"}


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
