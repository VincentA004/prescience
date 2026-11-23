import numpy as np
import pytest

from app.prescience.emotion_readout import N_VERTICES, score_response
from app.prescience.state_engine import EMOTIONS


@pytest.fixture
def cortex():
    vertices = [2, 3, 5, 10_242, 10_243]
    mask = np.zeros(N_VERTICES, dtype=bool)
    mask[vertices] = True
    response = np.zeros(N_VERTICES)
    response[mask] = [-2, -1, 0, 1, 2]
    maps = np.tile(response, (len(EMOTIONS), 1))
    return response, maps, mask


def test_rescales_known_pearson_correlations_in_emotion_order(cortex):
    response, maps, mask = cortex
    maps[0, mask] = 2 * response[mask] + 9
    maps[1, mask] = -response[mask]
    maps[2, mask] = [1, -2, 2, -2, 1]
    response[~mask] = np.nan
    maps[:, ~mask] = np.inf

    readout = score_response(response, maps, mask)

    assert readout.correlations == pytest.approx((1, -1, 0, 1, 1, 1, 1))
    assert readout.scores == pytest.approx((1, 0, 0.5, 1, 1, 1, 1))


def test_rejects_nonfinite_values_inside_the_common_mask(cortex):
    response, maps, mask = cortex
    maps[4, 2] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        score_response(response, maps, mask)


@pytest.mark.parametrize("constant_input", ["response", "map"])
def test_rejects_constant_signals(cortex, constant_input):
    response, maps, mask = cortex
    values = response if constant_input == "response" else maps[4]
    values[mask] = 1
    with pytest.raises(ValueError, match="nonzero variance"):
        score_response(response, maps, mask)


def test_rejects_a_response_in_the_wrong_space(cortex):
    response, maps, mask = cortex
    with pytest.raises(ValueError, match="20484 fsaverage5 vertices"):
        score_response(response[:-1], maps, mask)
