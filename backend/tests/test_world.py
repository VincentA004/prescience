import json

import pytest

from app.prescience.world import Evidence, WorldEvent, WorldRuntime


GROUPS = {"a": "north", "b": "south", "c": "south"}


def source(source_id, *, available_tick=0, claim=None):
    return Evidence(source_id, claim or source_id, "Statistics office", "A verified source", .72,
                    available_tick=available_tick)


def test_audience_and_peer_receipts_preserve_first_observation_and_original_source():
    report = source("report")
    release = WorldEvent(0, "release", report.id, ("north",))
    world = WorldRuntime(42, GROUPS, [report], [release], followers={"a": ["b"]})
    initial = world.step()
    assert initial.tick == 0
    assert initial.observations == {"a": (report,), "b": (), "c": ()}
    assert initial.deliveries["a"][0].event_id == release.event_id
    assert initial.deliveries["a"][0].from_actor is None

    with pytest.raises(ValueError, match="followers"):
        world.schedule(WorldEvent(1, "share", report.id, ("south",), actor_id="a"))
    share = WorldEvent(1, "share", report.id, actor_id="a")
    world.schedule(share)
    world.schedule(share)  # Scheduling the same envelope is idempotent.
    update = world.step()
    assert update.observations == {"a": (), "b": (report,), "c": ()}
    [delivery] = update.deliveries["b"]
    assert delivery.kind == "share"
    assert delivery.from_actor == "a"
    assert delivery.event_id == share.event_id
    assert delivery.evidence.origin == report.origin
    assert world.visible_evidence("a") == world.visible_evidence("b") == (report,)
    assert world.visible_evidence("c") == ()


def test_branches_keep_seeded_exogenous_order_and_isolate_an_intervention():
    first, second, correction = source("early"), source("late"), source("correction")
    releases = [WorldEvent(0, "release", first.id), WorldEvent(2, "release", second.id),
                WorldEvent(2, "release", first.id)]
    world = WorldRuntime(23, GROUPS, [first, second, correction], releases)
    assert world.step().tick == 0

    snapshot = json.loads(json.dumps(world.snapshot()))
    branch = WorldRuntime.from_snapshot(snapshot)
    assert branch.snapshot() == snapshot
    assert world.branch().snapshot() == snapshot
    new = WorldEvent(2, "intervention", correction.id, ("south",))
    branch.schedule(new)

    world.step()
    branch.step()
    control, treated = world.step(), branch.step()
    assert tuple(event for event in treated.events if event != new) == control.events
    assert correction in treated.observations["b"]
    assert correction not in treated.observations["a"]
    assert correction not in world.visible_evidence("b")
    repeated = [item for item in control.deliveries["a"] if item.evidence == first]
    assert len(repeated) == 1 and first not in control.observations["a"]
    assert WorldRuntime.from_snapshot(branch.snapshot()).timeline == branch.timeline


def test_forecast_timeline_exposes_settlement_only_at_its_tick():
    report = source("report", available_tick=1)
    settlement = WorldEvent(3, "settlement", outcome=1)
    world = WorldRuntime(2, GROUPS, [report], [settlement])
    with pytest.raises(ValueError, match="available"):
        world.schedule(WorldEvent(0, "release", report.id))
    world.schedule(WorldEvent(1, "release", report.id))
    assert world.outcome is None
    for _ in range(3):
        step = world.step()
        assert step.outcome is None
        assert settlement not in step.events
    clone = world.branch()
    assert world.step().events == clone.step().events == (settlement,)
    assert world.outcome == clone.outcome == 1
    with pytest.raises(ValueError, match="future tick"):
        world.schedule(WorldEvent(0, "release", report.id))
    with pytest.raises(ValueError, match="only one"):
        world.schedule(WorldEvent(4, "settlement", outcome=0))


def test_unseen_same_tick_share_rejects_the_tick_without_partial_delivery():
    report = source("report")
    world = WorldRuntime(5, GROUPS, [report], [WorldEvent(0, "release", report.id, ("a",)),
                                              WorldEvent(0, "share", report.id, actor_id="a")],
                         followers={"a": ["b"]})
    with pytest.raises(ValueError, match="unseen before tick 0"):
        world.step()
    assert world.tick == -1 and world.timeline == ()
    assert world.visible_evidence("a") == world.visible_evidence("b") == ()


def test_actor_can_share_a_lineage_once_even_if_two_copies_were_observed():
    report, copy = (source(source_id, claim="claims") for source_id in ("report", "copy"))
    world = WorldRuntime(1, GROUPS, [report, copy], [
        WorldEvent(0, "release", report.id, ("a",)), WorldEvent(0, "release", copy.id, ("a",)),
    ], followers={"a": ["b", "c"]})
    world.step()
    world.schedule(WorldEvent(1, "share", report.id, ("b",), actor_id="a"))
    with pytest.raises(ValueError, match="each source lineage once"):
        world.schedule(WorldEvent(2, "share", copy.id, ("c",), actor_id="a"))


def test_nonforecasting_stimulus_can_be_observed_and_replayed():
    notice = Evidence("notice", "attention", "Notice board", "Public discussion has begun.")
    world = WorldRuntime(6, GROUPS, [notice], [WorldEvent(0, "release", notice.id)])
    assert world.step().observations["a"][0].probability_yes is None
    assert WorldRuntime.from_snapshot(world.snapshot()).visible_evidence("a") == (notice,)
    with pytest.raises(ValueError, match="requires a forecast proposal"):
        Evidence("notice", "attention", "Notice board", "Public discussion has begun.",
                 reference_probability_yes=.5)
