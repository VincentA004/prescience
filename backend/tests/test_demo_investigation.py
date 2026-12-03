from math import isclose

from scripts.demo_forecast_server import create_demo_app


def test_investigation_compares_a_fork_to_the_same_original_seeds():
    client = create_demo_app().test_client()
    catalog = client.get("/api/demo/investigation").json
    assert len(catalog["contracts"]) == 24
    assert catalog["default"] == "KXPCECORE-26JUN-T0.2"

    path = "/api/demo/investigation/" + catalog["default"]
    original = client.get(path).json
    assert original["policy"] == "coordinated_gain"
    assert len(original["futures"]) == 16
    traits = [future["rounds"][0]["actors"]["consumer"]["traits"] for future in original["futures"]]
    assert len({trait["reaction_intensity"] for trait in traits}) == 16
    assert all(0 <= trait["sharing_probability"] <= 1 and .7 <= trait["reaction_intensity"] <= 1.3
               and trait["delay"] in (1, 2) for trait in traits)
    source = "bls-core_cpi-2026-06"
    assert all(future["schedule"][source] == 1 for future in original["futures"])
    first = original["futures"][0]["rounds"][0]
    maya = first["actors"]["reporter"]
    assert maya["read"] == [source]
    assert maya["mental_state"]["new_readings"][source]["stance"] in {"for", "against", "mixed"}
    assert isclose(maya["previous_probability"], original["actors"]["reporter"]["prior"])
    assert any(action["actor_id"] != "reporter" and action["delivery_tick"] > first["tick"] for action in first["reposts"])

    patch = {"edits": [{"kind": "push_tick", "target": source, "value": 4},
                       {"kind": "repost_delay", "target": "consumer", "value": 4}]}
    bad = client.post(path + "/fork", json={**patch, "policy": "push_only"})
    assert bad.status_code == 400
    response = client.post(path + "/fork", json=patch)
    assert response.status_code == 200
    fork = response.json
    assert fork["policy"] == original["policy"]
    assert [future["seed"] for future in fork["futures"]] == [future["seed"] for future in original["futures"]]
    for future in fork["futures"]:
        for tick in future["rounds"]:
            assert all(set(row["mental_state"]["new_readings"]) == set(row["read"]) for row in tick["actors"].values())
    assert [future["rounds"][0]["actors"]["consumer"]["traits"] for future in fork["futures"]] == [
        {**trait, "delay": 4} for trait in traits]
    assert all(not any(event["source"] == source and event["kind"] == "release"
                       for tick in future["rounds"] for event in tick["events"]) for future in fork["futures"])
    assert client.get(path).json == original


def test_fork_pins_the_selected_persona_traits_without_rerolling_other_agents():
    client = create_demo_app().test_client()
    path = "/api/demo/investigation/KXPCECORE-26JUN-T0.2"
    original = client.get(path).json
    pins = {"sharing_probability": 0, "exploration": .95, "reaction_intensity": 1.2}
    invalid = {"edits": [{"kind": "exploration", "target": "consumer", "value": True}]}
    assert client.post(path + "/fork", json=invalid).status_code == 400
    response = client.post(path + "/fork", json={
        "edits": [{"kind": key, "target": "consumer", "value": value} for key, value in pins.items()]
    })
    assert response.status_code == 200
    for baseline, fork in zip(original["futures"], response.json["futures"], strict=True):
        assert baseline["seed"] == fork["seed"]
        for before, after in zip(baseline["rounds"], fork["rounds"], strict=True):
            for actor, row in before["actors"].items():
                before_traits, after_traits = row["traits"], after["actors"][actor]["traits"]
                if actor == "consumer":
                    assert {key: after_traits[key] for key in pins} == pins
                    assert after_traits["delay"] == before_traits["delay"]
                else:
                    assert after_traits == before_traits


def test_roster_wide_traits_allow_individual_overrides_and_report_edits():
    client = create_demo_app().test_client()
    path = "/api/demo/investigation/KXPCECORE-26JUN-T0.2"
    original = client.get(path).json
    limits = {"sharing_probability": 1, "exploration": 1, "reaction_intensity": 1.3,
              "repost_delay": 6, "reading_slots": 8}
    edits = [
        {"kind": "repost_delay", "target": "consumer", "value": 2},
        {"kind": "reading_slots", "target": "reporter", "value": 1},
        {"kind": "push_tick", "target": "bls-core_cpi-2026-06", "value": 4},
        *({"kind": kind, "target": "all_agents", "value": value} for kind, value in limits.items()),
    ]
    response = client.post(path + "/fork", json={"edits": edits})
    assert response.status_code == 200
    fork = response.json
    assert [run["seed"] for run in fork["futures"]] == [run["seed"] for run in original["futures"]]
    for run in fork["futures"]:
        for tick in run["rounds"]:
            assert not any(event["kind"] == "release" and event["source"] == "bls-core_cpi-2026-06"
                           for event in tick["events"])
            for actor, row in tick["actors"].items():
                traits = row["traits"]
                assert [traits[key] for key in ("sharing_probability", "exploration", "reaction_intensity")] == [1, 1, 1.3]
                assert traits["delay"] == (2 if actor == "consumer" else 6)
                assert traits["attention_slots"] in ((1, 2) if actor == "reporter" else (8, 9))
