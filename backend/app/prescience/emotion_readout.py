"""Pearson similarity on the common TRIBE v2 and emotion-map cortex."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .state_engine import EMOTIONS, EmotionVector

HEMISPHERE_ORDER = ("L", "R")
VERTICES_PER_HEMISPHERE = 10_242
N_VERTICES = len(HEMISPHERE_ORDER) * VERTICES_PER_HEMISPHERE


@dataclass(frozen=True, slots=True)
class EmotionReadout:
    correlations: EmotionVector
    scores: EmotionVector


def score_response(response: ArrayLike, maps: ArrayLike, cortex_mask: ArrayLike) -> EmotionReadout:
    """Score one averaged fsaverage5 response, using the mask for every map."""
    response = np.asarray(response, dtype=np.float64)
    maps = np.asarray(maps, dtype=np.float64)
    mask = np.asarray(cortex_mask)
    if response.shape != (N_VERTICES,):
        raise ValueError(f"Expected a response with {N_VERTICES} fsaverage5 vertices")
    if maps.shape != (len(EMOTIONS), N_VERTICES):
        raise ValueError(f"Expected {len(EMOTIONS)} maps with {N_VERTICES} fsaverage5 vertices each")
    if mask.shape != response.shape or mask.dtype != np.bool_ or np.count_nonzero(mask) < 3:
        raise ValueError("Expected a boolean cortex mask retaining at least three vertices")

    rows = np.vstack((response[mask], maps[:, mask]))
    if not np.isfinite(rows).all():
        raise ValueError("Response and emotion maps must be finite on the shared cortex mask")
    centered = rows - rows.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Response and emotion maps must have finite nonzero variance on the cortex mask")

    unit = centered / norms[:, None]
    correlations = np.clip(unit[1:] @ unit[0], -1.0, 1.0)
    return EmotionReadout(tuple(correlations.tolist()), tuple(((correlations + 1.0) / 2.0).tolist()))
