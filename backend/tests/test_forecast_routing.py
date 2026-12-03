import asyncio
from copy import deepcopy

from app.prescience.world_simulation import WorldSimulation
from scripts.demo_investigation import archive


def scenario_for_routing():
    contract = archive()["contracts"]["KXCPI-26JUN-T0.2"]
    scenario = deepcopy(contract["futures"][0]["scenario"])
    scenario["investigation"].update(policy="coordinated_gain", protect_forecast_route=True)
    actor = scenario["information_forecast"]["actor"]
    anchor = "bls-headline_cpi-2026-05"
    context = "fed-beige-book-2026-06-03"
    for row in scenario["actors"].values():
        row["share_budget"] = 0
    scenario["actors"][actor]["persona"]["trait_pins"] = {"exploration": 0}
    for source in scenario["evidence"]:
        source["available_tick"] = 1 if source["id"] == anchor else 2
    scenario["events"] = [{"kind": "release", "tick": 1, "source_id": anchor, "audience": [actor]},
                          {"kind": "release", "tick": 2, "source_id": context, "audience": [actor]}]
    return scenario, actor, anchor, context


def test_context_read_does_not_spend_protected_request():
    async def check():
        scenario, actor, anchor, context = scenario_for_routing()
        world = WorldSimulation.from_scenario(scenario)
        for _ in range(2):
            await world.step()
        tick = await world.step()
        assert tick["actors"][actor]["attended_source_ids"] == [context]
        request, = [row for row in tick["archive_requests"] if row["actor_id"] == actor]
        assert request["protected_request"]
        assert request["reading_slots_used"] == 0
        assert request["delivery_tick"] == 3
        assert request["forecast_route_gain_bits"] > 0
        restored = WorldSimulation.from_snapshot(world.snapshot())
        close = await world.step()
        assert close == await restored.step()
        assert set(close["event_forecast"]["attended_source_ids"]) == {anchor, request["source_id"]}

    asyncio.run(check())


def test_committed_delivery_and_closed_reading_window_block_requests():
    async def check():
        scenario, actor, anchor, _ = scenario_for_routing()
        for source in scenario["information_forecast"]["observations"].keys() - {anchor}:
            scenario["events"].append({"kind": "release", "tick": 3, "source_id": source, "audience": [actor]})
        for protected, settlement in ((True, False), (True, True), (False, True)):
            candidate = deepcopy(scenario)
            candidate["investigation"]["protect_forecast_route"] = protected
            if settlement:
                candidate["events"].append({"kind": "settlement", "tick": 3, "outcome": 1})
            world = WorldSimulation.from_scenario(candidate)
            for _ in range(2):
                await world.step()
            tick = await world.step()
            assert not any(row["actor_id"] == actor for row in tick["archive_requests"])

    asyncio.run(check())


def test_post_close_read_updates_actor_and_leaves_official_forecast_at_close():
    async def check():
        scenario, actor, anchor, _ = scenario_for_routing()
        late = "bls-ppi-2026-05"
        del scenario["investigation"]["catalog"][late]
        scenario["events"].append({"kind": "release", "tick": 4, "source_id": late, "audience": [actor]})
        for protected in (True, False):
            scenario["investigation"]["protect_forecast_route"] = protected
            world = WorldSimulation.from_scenario(scenario)
            for _ in range(3):
                await world.step()
            close = await world.step()
            tick = await world.step()
            assert late in tick["actors"][actor]["attended_source_ids"]
            assert tick["event_forecast"] == close["event_forecast"]
            assert tick["probability_yes"] == close["probability_yes"]

    asyncio.run(check())
