import json

from scripts.demo_forecast_server import BRIEFING, FIXTURE, create_demo_app


def test_june_counterfactual_separates_evidence_availability_from_reach():
    client = create_demo_app().test_client()
    settings = {"audience": "reporter", "release_tick": 1, "reposts": True}

    def run(**overrides):
        response = client.post("/api/demo/forecast", json=settings | overrides)
        assert response.status_code == 200
        return response.get_json()

    reference = run()
    delay = run(release_tick=4)
    no_reposts = run(reposts=False)
    expected = [str(seed) for seed in json.loads(FIXTURE.read_bytes())["seeds"]]
    assert len(expected) == 16
    for run_result in [reference, delay, no_reposts]:
        assert [future["seed"] for future in run_result["futures"]] == expected
        assert len({future["journal_sha256"] for future in run_result["futures"]}) == 16

    assert reference["probabilities"][-1] == no_reposts["probabilities"][-1] == 0.018092105263157895
    assert delay["probabilities"] == [0.25] * 4
    assert (reference["reach"], delay["reach"], no_reposts["reach"]) == (6, 0, 1)
    assert (reference["deliveries"], delay["deliveries"], no_reposts["deliveries"]) == (9, 0, 0)
    assert client.post("/api/demo/forecast", json=settings | {"release_tick": 100}).status_code == 400


def test_opening_briefing_gives_actors_private_sources_that_spread_through_reposts():
    client = create_demo_app().test_client()
    settings = {"audience": "reporter", "release_tick": 1, "reposts": True, "bundle": True}
    response = client.post("/api/demo/forecast", json=settings)
    assert response.status_code == 200
    bundle = response.get_json()
    briefing = json.loads(BRIEFING.read_bytes())
    source_by_actor = {actor: item["source_id"] for item in briefing for actor in item["audience"]}
    assert len(bundle["futures"]) == 16
    for future in bundle["futures"]:
        start, *rounds = future["frames"]
        assert {actor: [row["source"] for row in state["memory"]] for actor, state in start["actors"].items()} == {
            actor: [source] for actor, source in source_by_actor.items()
        }
        for before, after in zip([start, *rounds[:-1]], rounds, strict=True):
            for event in after["events"]:
                if event["sender"]:
                    assert event["source"] in {row["source"] for row in before["actors"][event["sender"]]["memory"]}
        assert any(entry["via"] for actor in rounds[-1]["actors"].values() for entry in actor["memory"])

    response = client.post("/api/demo/forecast", json=settings | {"reposts": False})
    assert response.status_code == 200
    isolated = response.get_json()
    assert bundle["observations"] > isolated["observations"] == 7
    assert bundle["deliveries"] > isolated["deliveries"] == 0
    assert isolated["probabilities"] == bundle["probabilities"]


def test_attention_fork_reuses_checkpoint_and_rng_prefix_across_pair_counts():
    client = create_demo_app().test_client()

    def run(count):
        response = client.post("/api/demo/fork", json={"pairs": count})
        assert response.status_code == 200
        return response.json

    smaller, larger = run(4), run(8)
    assert smaller["verified_futures"] == 8
    assert larger["verified_futures"] == 16
    assert smaller["checkpoint_sha256"] == larger["checkpoint_sha256"]
    assert smaller["prefix"] == larger["prefix"]
    assert smaller["prefix"][-1]["tick"] == smaller["fork_tick"] == 2
    for arm, expected in {"baseline": "bea-core-pce-2026-05", "intervention": "bls-ppi-2026-06"}.items():
        futures = smaller["arms"][arm]["futures"]
        assert futures == larger["arms"][arm]["futures"][:4]
        assert all(row["frame"]["tick"] == 3 and row["chosen_source"] == expected for row in futures)
    for baseline, intervention in zip(smaller["arms"]["baseline"]["futures"],
                                      smaller["arms"]["intervention"]["futures"], strict=True):
        assert baseline["seed"] == intervention["seed"]
        assert baseline["journal_sha256"] != intervention["journal_sha256"]
        assert baseline["frame"]["probability"] > intervention["frame"]["probability"]
    assert client.post("/api/demo/fork", json={"pairs": True}).status_code == 400


def test_source_rewrite_holds_seeds_and_recomputes_joint_forecast():
    client = create_demo_app().test_client()
    recorded = client.post("/api/demo/fork", json={"pairs": 4}).json
    cpi = "bls-core_cpi-2026-06"
    edited = client.post("/api/demo/rewrite-source", json={"source_id": cpi, "release_tick": 4})
    assert edited.status_code == 200
    result = edited.json
    assert len(result["futures"]) == 16
    original = recorded["arms"]["intervention"]
    assert [row["seed"] for row in result["futures"][:4]] == [row["seed"] for row in original["futures"]]
    assert original["probability"] == 0.007695987032140403
    assert result["probabilities"][-1] == 0.22418156951406723
    for edited_world in result["futures"]:
        final = edited_world["frames"][-1]["actors"]["reporter"]["memory"]
        assert {row["source"] for row in final} == {"bls-ppi-2026-06", "bea-core-pce-2026-05"}
        assert {row["source"] for row in final if row["attended"] is not None} == {"bls-ppi-2026-06"}
    assert client.post("/api/demo/rewrite-source", json={"source_id": "fabricated", "release_tick": 4}).status_code == 400
