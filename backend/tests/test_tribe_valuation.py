import numpy as np
import pytest

from scripts.evaluate_tribe_valuation import (
    BASE, COMPARISONS, SHUFFLED, SPATIAL, VALUATION, gate, models, roi_means,
)


def test_valuation_and_control_pool_distinct_equal_size_regions():
    full = np.array([[0.0, 4.0, 9.0, 12.0], [3.0, 5.0, 22.0, 20.0]])
    geometry = {"valuation": np.array([0, 2]), "thalamus": np.array([1, 3])}
    features = roi_means(full, geometry)
    np.testing.assert_array_equal(features["valuation"], [[4.5], [12.5]])
    np.testing.assert_array_equal(features["thalamus"], [[8.0], [12.5]])
    geometry["thalamus"] = np.array([2, 3])
    with pytest.raises(ValueError, match="overlapping"):
        roi_means(full, geometry)


def test_valuation_arms_keep_identical_matched_media_and_cortical_features():
    features = {
        name: np.arange(12).reshape(-1, 1) + i for i, name in enumerate(
            ("native_text", "native_audio", "vmpfc", "cortex", "valuation", "thalamus", "subcortex"),
        )
    }
    groups = np.array(["health"] * 4 + ["climate"] * 4 + ["covid"] * 4)
    train, held = np.arange(8), np.arange(8, 12)
    arms = models(features, groups, train, held, seed=33)
    for name in (VALUATION, SHUFFLED, SPATIAL):
        assert all(a is b for a, b in zip(arms[name][:-1], arms[BASE], strict=True))
    assert arms[VALUATION][-1] is features["valuation"]
    assert arms[SPATIAL][-1] is features["thalamus"]
    actual = arms[SHUFFLED][-1][:, 0]
    original = features["valuation"][:, 0]
    assert np.all(actual != original)
    for topic in np.unique(groups):
        assert set(actual[groups == topic]) == set(original[groups == topic])


def test_valuation_gate_requires_incremental_and_anatomically_specific_signal():
    logged = {"valuation_minus_control": {
        name: {"mae": {"approx_95pct_interval": [-0.3, -0.02]}} for name in COMPARISONS
    }}
    survey = {"valuation_minus_control": {
        name: {"intent_mae_points": {"delta": -0.1}} for name in COMPARISONS
    }}
    measured = {
        "valuation_minus_control": {BASE: {"mae": {"delta": -0.1}}},
        "spearman_external_raters": {BASE: 0.30, VALUATION: 0.41},
    }
    assert gate(logged, survey, measured)["shadow_integration_warranted"]
    logged["valuation_minus_control"][SPATIAL]["mae"]["approx_95pct_interval"][1] = 0.0
    result = gate(logged, survey, measured)
    assert result["checks"] == {"logged_shares": False, "survey_transfer": True, "measured_valuation": True}
    assert not result["shadow_integration_warranted"]
