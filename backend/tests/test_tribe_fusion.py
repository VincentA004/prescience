import csv
import importlib
from pathlib import Path

import numpy as np
import pytest

from scripts.evaluate_tribe_fusion import errors, predict, shuffle_index
from scripts.prepare_fusion_holdout import load_holdout


def test_capture_alignment_accepts_reordering_and_rejects_duplicate_time(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    align = importlib.import_module("cache_tribe_fusion").alignment_indices
    assert align(["p", "p", "q"], [(0, 1), (1, 1), (0, 1)],
                 ["p", "q", "p"], [(1, 1), (0, 1), (0, 1)]) == [2, 0, 1]
    with pytest.raises(ValueError, match="timestamps"):
        align(["p", "p"], [(0, 1), (1, 1)], ["p", "p"], [(0, 1), (0, 1)])


def test_fusion_probe_keeps_the_external_holdout_outside_training():
    groups = np.array(["health"] * 4 + ["climate"] * 4 + ["covid"] * 4)
    train, held = np.arange(8), np.arange(8, 12)
    waveform = np.linspace(0, 1, 12)
    features = [np.column_stack((waveform, waveform ** 2))]
    outcomes = np.column_stack((0.2 + waveform * 0.3, 0.1 + waveform * 0.2))
    first, alpha = predict(features, outcomes, train, held, groups, survey=True)
    outcomes[held] = np.nan
    second, repeated = predict(features, outcomes, train, held, groups, survey=True)
    np.testing.assert_allclose(first, second)
    assert alpha == repeated

    shuffled = shuffle_index(groups, train, held, seed=1)
    assert all(i != value for i, value in enumerate(shuffled))
    assert np.array_equal(groups[shuffled], groups)
    assert set(shuffled[train]) == set(train)
    assert set(shuffled[held]) == set(held)


def test_independent_ratings_follow_randomized_trial_order(tmp_path):
    stimuli = tmp_path / "articles.csv"
    outcomes = tmp_path / "ratings.csv"
    with stimuli.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["article_number", "main_headline", "snippet", "content"])
        for index in range(10):
            writer.writerow([index, f"Article number {index}", "Snippet", "covid" if index == 9 else "climate"])
    with outcomes.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["SID", "survey_name", "item", "value"])
        for raters, value in enumerate([0, 20, 50, 80, 100]):
            writer.writerow([raters, "stim_order", "stim_order", "9,8,7,6,5,4,3,2,1,0"])
            writer.writerow([raters, "sharing_broad", "1_sharing_broad", value])
            writer.writerow([raters, "sharing_broad", "10_sharing_broad", 100])
    posts, labels = load_holdout(stimuli, outcomes, exclude=set())
    assert [post["id"] for post in posts] == ["fusion-fresh-009"]
    assert labels["fusion-fresh-009"] == {
        "mean_sharing_intention": 50.0, "fraction_above_midpoint": 0.4, "n_raters": 5,
    }


def test_single_target_regressor_compares_each_article_once():
    values = errors(np.array([2.0, 4.0]), np.array([[1.0], [5.0]]), survey=False)
    np.testing.assert_array_equal(values, [[1.0], [1.0]])
