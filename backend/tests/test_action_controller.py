import pytest

from app.prescience import action_controller
from app.prescience.action_controller import ActionController, ObservedPost
from app.prescience.state_engine import ActorState

BASELINE = (0.2, 0.3, 0.4, 0.1, 0.6, 0.7, 0.8)
ELEVATED = (0.4, 0.7, 1.0, 0.4, 0.0, 0.0, 0.0)
OBSERVED_POST = ObservedPost(post_id=5, author_id=20)


@pytest.mark.parametrize(
    ("state", "beta", "activation", "probability"),
    [
        (ELEVATED, 1.0, 0.3, 0.2523167164083753),
        (ELEVATED, 2.0, 0.3, 0.31296489523166265),
        ((0.2, 0.3, 1.0, 0.1, 0.0, 0.0, 0.0), 1.0, 0.0, 0.20),
        ((0.0,) * 7, 1.0, -0.2, 0.1699058932800955),
    ],
)
def test_activation_and_logistic_repost_probability(state, beta, activation, probability):
    controller = ActionController(10, BASELINE, seed=17, beta=beta)

    decision = controller.decide(state, observed_posts=[OBSERVED_POST], reposted_target_ids=set())

    assert decision.activation == pytest.approx(activation)
    assert decision.probability == pytest.approx(probability)


def test_default_controller_accepts_the_updated_actor_state():
    baseline = (0.5,) * 7
    actor = ActorState(baseline, seed=17, noise_scale=0.0)
    controller = ActionController(10, baseline, seed=17)
    update = actor.activate(0, [("article", (1.0,) * 7)])

    decision = controller.decide(
        update.state_after, observed_posts=[OBSERVED_POST], reposted_target_ids=set()
    )

    assert decision.activation == pytest.approx(0.125)
    assert decision.probability == pytest.approx(0.2207511556362296)


def test_beta_zero_keeps_probability_and_decisions_independent_of_emotion_state():
    first = ActionController(10, BASELINE, seed=17, beta=0.0)
    second = ActionController(10, BASELINE, seed=17, beta=0.0)
    history = {"observed_posts": [OBSERVED_POST], "reposted_target_ids": set()}

    for _ in range(5):
        high = first.decide(ELEVATED, **history)
        low = second.decide((0.0,) * 7, **history)

        assert high.activation > 0.0 > low.activation
        assert high.probability == low.probability == 0.20
        assert high.target == low.target == OBSERVED_POST
        assert high.draw == low.draw
        assert high.should_repost == low.should_repost


def test_actors_get_independent_random_streams_from_the_same_run_seed():
    first = ActionController(10, BASELINE, seed=17)
    second = ActionController(11, BASELINE, seed=17)
    second_replica = ActionController(11, BASELINE, seed=17)
    history = {"observed_posts": [OBSERVED_POST], "reposted_target_ids": set()}

    first_decision = first.decide(BASELINE, **history)
    second_decision = second.decide(BASELINE, **history)

    assert first_decision.draw != second_decision.draw
    assert second_decision == second_replica.decide(BASELINE, **history)


@pytest.mark.parametrize(("draw", "should_repost"), [(0.19, True), (0.20, False), (0.21, False)])
def test_native_repost_requires_a_draw_strictly_below_probability(monkeypatch, draw, should_repost):
    monkeypatch.setattr(action_controller.Random, "random", lambda rng: draw)
    controller = ActionController(10, BASELINE, seed=17, beta=0.0)

    decision = controller.decide(BASELINE, observed_posts=[OBSERVED_POST], reposted_target_ids=set())

    assert decision.draw == draw
    assert decision.should_repost is should_repost


def test_newest_eligible_observed_post_excludes_own_posts_and_reposted_targets():
    controller = ActionController(10, BASELINE, seed=17)
    reposted = ObservedPost(post_id=3, author_id=20)
    repeat_copy = ObservedPost(post_id=8, author_id=30, native_repost_of=3)
    own = ObservedPost(post_id=9, author_id=10)
    newest_eligible = ObservedPost(post_id=6, author_id=30, native_repost_of=4)

    decision = controller.decide(
        BASELINE,
        observed_posts=[newest_eligible, own, reposted, repeat_copy, OBSERVED_POST],
        reposted_target_ids={3},
    )

    assert decision.actor_id == 10
    assert decision.target == newest_eligible
    assert decision.target.native_target_id == 4


def test_no_eligible_observed_post_skips_the_random_draw():
    controller = ActionController(10, BASELINE, seed=17)
    fresh = ActionController(10, BASELINE, seed=17)

    skipped = controller.decide(
        BASELINE, observed_posts=[OBSERVED_POST], reposted_target_ids={OBSERVED_POST.post_id}
    )

    assert skipped.target is None
    assert skipped.draw is None
    assert not skipped.should_repost
    history = {"observed_posts": [OBSERVED_POST], "reposted_target_ids": set()}
    assert controller.decide(BASELINE, **history) == fresh.decide(BASELINE, **history)
