from types import SimpleNamespace

import numpy as np
import pytest

from app.prescience.action_controller import ObservedPost, RepostDecision
from scripts.replay_tribe_magnitude import VARIANTS, calibrate, replay, summarize


def test_threshold_is_calibrated_against_leave_one_out_neutrals():
    centroid, threshold, distances = calibrate(np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]]))
    np.testing.assert_array_equal(centroid, [2, 2])
    assert distances == pytest.approx([3, 0, 3])
    assert threshold == pytest.approx(3)


def test_magnitude_replay_only_vetoes_open_gates_for_scored_targets():
    def activation(step, post, observations, draw):
        return SimpleNamespace(
            step=step, state=SimpleNamespace(observed_source_ids=observations),
            repost=RepostDecision(0, 0.0, 0.2, ObservedPost(post, 1), draw),
        )

    rows = [
        activation(1, 1, ["own", "quiet", "quiet"], 0.1),
        activation(2, 2, ["loud", "quiet"], 0.3),
        activation(3, 3, ["loud"], 0.1),
    ]
    thresholds = {"quiet": dict.fromkeys(VARIANTS, False), "loud": dict.fromkeys(VARIANTS, True)}
    matched = replay(rows, thresholds, {1: "quiet", 2: "loud", 3: None}, {0: "own"})
    assert [row["source"] for row in matched["first_sightings"]] == ["quiet", "loud"]
    summary = summarize([matched])
    assert summary["beta_zero_open_gates"] == 2
    assert summary["scored_targets"] == 2
    assert all(row["flips"] == row["open_gates"] == 1 for row in summary["variants"].values())
