from random import Random

import pytest

from app.prescience.state_engine import ActorState


def test_state_starts_at_baseline_and_halves_its_deviation_every_two_rounds():
    baseline = (0.2, 0.4, 0.6, 0.8, 0.5, 0.1, 0.9)
    actor = ActorState(baseline, seed=1, noise_scale=0.0)
    assert actor.state == baseline

    readout = (1.0, 0.0, 0.6, 0.4, 0.5, 0.9, 0.1)
    first = actor.activate(0, [("article", readout)])
    assert first.decayed_state == baseline
    assert first.source_input == readout
    assert first.state_after == pytest.approx((0.4, 0.3, 0.6, 0.7, 0.5, 0.3, 0.7))

    decay_only = actor.activate(2)
    assert decay_only.elapsed_rounds == 2
    assert decay_only.applied_source_id is None
    assert decay_only.source_input is None
    assert decay_only.state_after == decay_only.decayed_state
    assert actor.state == pytest.approx((0.3, 0.35, 0.6, 0.75, 0.5, 0.2, 0.8))

    skipped_rounds = actor.activate(6)
    assert skipped_rounds.elapsed_rounds == 4
    assert actor.state == pytest.approx((0.225, 0.3875, 0.6, 0.7875, 0.5, 0.125, 0.875))


def test_activation_decays_before_blending_the_next_readout():
    actor = ActorState((0.2,) * 7, seed=1, noise_scale=0.0)
    actor.activate(0, [("first", (1.0,) * 7)])

    update = actor.activate(1, [("second", (0.0,) * 7)])

    assert update.state_before == pytest.approx((0.4,) * 7)
    assert update.decayed_state == pytest.approx((0.3414213562373095,) * 7)
    assert update.state_after == pytest.approx((0.2560660171779821,) * 7)


def test_actor_uses_one_source_per_activation_in_first_seen_order():
    actor = ActorState((0.5,) * 7, seed=1, noise_scale=0.0)
    high, low = (1.0,) * 7, (0.0,) * 7

    first = actor.activate(0, [("a", high), ("b", low), ("a", high)])
    second = actor.activate(0, [("c", high), ("b", low)])
    third = actor.activate(0, [("a", high)])
    fourth = actor.activate(0, [("c", high)])

    assert first.observed_source_ids == ("a", "b", "a")
    assert [step.applied_source_id for step in (first, second, third, fourth)] == [
        "a", "b", "c", None
    ]
    assert second.decayed_state == first.state_after
    assert fourth.state_after == third.state_after


def test_default_gaussian_offset_is_reproducible_persistent_and_clipped():
    baseline = (0.5,) * 7
    actor = ActorState(baseline, seed=17)
    replica = ActorState(baseline, seed=17)
    rng = Random(17)
    offsets = tuple(rng.gauss(0.0, 0.05) for _ in baseline)

    first = actor.activate(0, [("middle", baseline)])
    assert first == replica.activate(0, [("middle", baseline)])
    assert first.source_input == pytest.approx(tuple(0.5 + offset for offset in offsets))

    boundary = tuple(0.0 if offset < 0.0 else 1.0 for offset in offsets)
    assert set(boundary) == {0.0, 1.0}
    second = actor.activate(1, [("boundary", boundary)])
    assert second.source_input == boundary
    assert actor.activate(2, [("other", baseline)]).source_input == first.source_input


def test_one_actors_sightings_and_updates_do_not_affect_another_actor():
    baseline = (0.5,) * 7
    first = ActorState(baseline, seed=1)
    second = ActorState(baseline, seed=2)

    first_update = first.activate(0, [("shared", baseline), ("first-only", baseline)])
    assert second.activate(0).state_after == baseline
    second_update = second.activate(0, [("shared", baseline)])

    assert second_update.applied_source_id == "shared"
    assert second_update.source_input != first_update.source_input
    assert second.activate(0).applied_source_id is None
    assert first.activate(0).applied_source_id == "first-only"


def test_invalid_observation_leaves_state_queue_and_clock_intact():
    baseline = (0.5,) * 7
    actor = ActorState(baseline, seed=1, noise_scale=0.0)

    with pytest.raises(ValueError, match="source readout"):
        actor.activate(2, [("valid", baseline), ("invalid", (float("nan"),) * 7)])

    assert actor.state == baseline
    assert actor.activate(0).applied_source_id is None
    assert actor.activate(0, [("valid", baseline)]).applied_source_id == "valid"


def test_activation_rejects_going_backwards_in_time():
    actor = ActorState((0.5,) * 7, seed=1, noise_scale=0.0)
    actor.activate(2)

    with pytest.raises(ValueError, match="round_number"):
        actor.activate(1)
