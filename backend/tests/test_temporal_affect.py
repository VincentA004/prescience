from types import SimpleNamespace

import numpy as np
import pytest

from scripts.evaluate_temporal_affect import summarize_regions
from scripts.replay_post_affect import ARMS, affect_activation, replay


def test_time_reversal_keeps_mean_and_peak_and_inverts_change():
    series = np.array([[1, 2], [1, 6], [4, 3], [7, 2], [4, 1], [7, 0]], dtype=float)
    mean, peak, change = summarize_regions(series)
    reversed_mean, reversed_peak, reversed_change = summarize_regions(series[::-1])
    np.testing.assert_allclose(reversed_mean, mean)
    np.testing.assert_allclose(reversed_peak, peak)
    np.testing.assert_allclose(change, [4.5, -3.5])
    np.testing.assert_allclose(reversed_change, -change)


def test_arousal_replay_decays_locally_and_uses_the_same_eligible_draw():
    def row(actor, source=None, target=None, draw=None):
        return SimpleNamespace(
            step=1,
            state=SimpleNamespace(elapsed_rounds=2, applied_source_id=source),
            repost=SimpleNamespace(actor_id=actor, target=target, draw=draw),
        )

    target = SimpleNamespace(post_id=81)
    estimates = {"source": {arm: 7.0 for arm in ARMS} | {"direct": 4.0}}
    rows = [row(0, "source"), row(1, target=target, draw=0.21), row(0, target=target, draw=0.21)]
    decisions = replay(rows, estimates, baseline=4.0, beta=1.0)
    neutral, exposed = decisions
    assert exposed["target_post_id"] == neutral["target_post_id"] == 81
    assert exposed["draw"] == neutral["draw"] == 0.21
    assert not any(neutral["would_repost"].values())
    assert exposed["activation"]["direct-plus-pooled-tribe"] == pytest.approx(0.125)
    assert exposed["would_repost"]["direct-plus-pooled-tribe"]
    assert not exposed["would_repost"]["beta-zero"]
    assert not exposed["would_repost"]["direct"]
    assert affect_activation(1.0, 2, estimate=None, median=4.0) == 0.5
