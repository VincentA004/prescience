import asyncio

from app.prescience.persona_interpretation import LENSES
from app.prescience.world_simulation import WorldSimulation
from scripts.demo_investigation import archive


def test_read_interpretations_update_state_and_replay_without_reweighting_forecast():
    entry = archive()["contracts"]["KXPCECORE-26JUN-T0.2"]["futures"][0]
    baseline = entry["scenario"]
    book = {
        row["id"]: {lens: {"stance": "against", "share": 2, "search": "production",
                          "reason": "Illustrative interpretation for replay verification."}
                    for lens in LENSES}
        for row in baseline["evidence"]
    }

    async def check():
        simulation = WorldSimulation.from_scenario(baseline | {"evidence_interpretations": book})
        lazy = WorldSimulation.from_scenario(baseline | {"evidence_interpretations": {}})
        calls = set()

        async def interpret(source, content):
            assert source not in calls
            assert content == lazy.world.sources[source].content
            calls.add(source)
            return book[source]

        for world in (simulation, lazy):
            await world.step()
            world.fork_future(int(entry["seed"]))
            world.apply_future_intervention({"search_policy": "coordinated_gain"}, 3)
        assert not calls
        first = await simulation.step()
        assert first == await lazy.step(interpret=interpret)
        assert calls == {source for report in first["actors"].values() for source in report["attended_source_ids"]}
        actor = first["actors"]["reporter"]
        assert actor["mental_state"]["direction"] < 0
        assert actor["mental_state"]["follow_up"] == "production"
        assert set(actor["mental_state"]["new_readings"]) == set(actor["attended_source_ids"])
        assert actor["mental_state"]["new_readings"]
        assert not first["actors"]["consumer"]["mental_state"]["new_readings"]
        resumed = WorldSimulation.from_snapshot(simulation.snapshot())
        for _ in range(2):
            transition = await simulation.step()
            assert transition == await resumed.step()
            assert transition == await lazy.step(interpret=interpret)
            sources = transition["event_forecast"]["attended_source_ids"]
            assert transition["probability_yes"] == simulation.forecaster.estimate(sources)
            for report in transition["actors"].values():
                assert set(report["mental_state"]["new_readings"]) == set(report["attended_source_ids"])

    asyncio.run(check())
