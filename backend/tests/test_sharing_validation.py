import csv

import numpy as np
import pytest

from scripts.evaluate_recorded_sharing import roi_within_fold
from scripts.evaluate_sharing_validation import outcome_errors, predict_sharing
from scripts.prepare_sharing_validation import load_articles


def test_sharing_packet_uses_unprompted_broadcast_ratings(tmp_path):
    direct = {"article_cond": "control", "sharing_type_key": "msg_share_broad",
              "article_number": "0", "topic": "health"}
    rows = [{**direct, "msg_share": value, "SID": str(i)}
            for i, value in enumerate([0, 20, 50, 80, 100])]
    rows.extend([
        {**direct, "article_cond": "self", "msg_share": 100, "SID": "6"},
        {**direct, "sharing_type_key": "msg_share_narrow", "msg_share": 100, "SID": "7"},
    ])
    stimuli = tmp_path / "stimuli.csv"
    stimuli.write_text("main_headline,snippet,topic\nAir quality improves,Outdoor monitors show gains.,health\n")
    responses = tmp_path / "responses.csv"
    with responses.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    posts, ratings = load_articles(stimuli, responses)
    assert posts == [{"id": "share-study4-00", "text": "Air quality improves. Outdoor monitors show gains",
                      "topic": "health"}]
    assert ratings["share-study4-00"] == {
        "mean_sharing_intention": 50.0, "fraction_above_midpoint": 0.4, "n_raters": 5,
    }


def test_grouped_brier_equals_scoring_each_rater_and_test_outcomes_stay_blind():
    outcomes = np.array([0, 0, 1, 0])
    errors = outcome_errors(np.array([[0.7, 0.3]]), np.array([[0.5, outcomes.mean()]]))
    assert errors[0, 0] == pytest.approx(20.0)
    assert errors[0, 1] == pytest.approx(np.mean((outcomes - 0.3) ** 2))

    feature = np.linspace(0, 1, 12).reshape(12, 1)
    targets = np.column_stack((feature * 0.7, 0.25 + feature * 0.2))
    train, test = np.arange(8), np.arange(8, 12)
    first, penalties = predict_sharing([feature], targets, train, test)
    targets[test] = np.nan
    second, repeated_penalties = predict_sharing([feature], targets, train, test)
    np.testing.assert_allclose(first, second)
    assert penalties == repeated_penalties


def test_regional_decoder_cross_fits_training_rows_and_hides_test_fmri():
    source = np.linspace(0, 1, 15).reshape(-1, 1)
    cortex = np.stack((source[:, 0] ** 2, np.sin(source[:, 0])), axis=1)
    measured = np.column_stack((source, cortex))
    train, test = np.arange(12), np.arange(12, 15)
    first = roi_within_fold([source], cortex, measured, train, test)
    assert np.isfinite(first["pooled"]).all()

    source_hidden = measured.copy()
    source_hidden[test] = np.nan
    second = roi_within_fold([source], cortex, source_hidden, train, test)
    for arm in first:
        np.testing.assert_allclose(first[arm], second[arm])
