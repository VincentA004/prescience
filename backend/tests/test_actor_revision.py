import pytest

from app.prescience.world_simulation import WorldSimulation


@pytest.mark.asyncio
async def test_revisions_require_the_paired_actor_and_count_shared_forecasts_once():
    scenario = {
        "version": 1, "seed": 1904, "followers": {},
        "actors": {key: {"group": "test", "prior_yes": 0.5, "profile": {}}
                   for key in ("alpha", "beta")},
        "forecast": {"event_id": "event", "question": "Will it happen?"},
        "events": [
            {"kind": "release", "tick": 1, "source_id": "revision", "audience": ["beta"]},
            {"kind": "release", "tick": 1, "source_id": "independent"},
        ],
        "evidence": [{"id": key, "claim": "event", "origin": key, "content": key, "probability_yes": p}
                     for key, p in (("revision", 0.8), ("independent", 0.75))],
        "revision_forecast": {"prior_weights": [0, 1], "revision_weights": [0, 1, 1], "weights": [0, 1, 1, 1],
                              "revision_sources": {"revision": "alpha"}, "independent_sources": ["independent"]},
    }
    world = WorldSimulation.from_scenario(scenario)
    assert (await world.step())["probability_yes"] == 0.5
    forecast = (await world.step())["event_forecast"]
    assert forecast["probability_yes"] == pytest.approx(0.75)
    assert forecast["contributions"] == [{"channel": "independent_forecast", "actors": ["alpha", "beta"],
                                          "source_id": "independent"}]

    branch = WorldSimulation.from_snapshot(world.snapshot())
    branch.intervene("revision", ("alpha",), 2)
    assert (await branch.step())["probability_yes"] == pytest.approx(6 / 7)
    assert (await world.step())["probability_yes"] == pytest.approx(0.75)
