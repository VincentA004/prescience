"""Rank sources by semantic relevance plus a learned TRIBE correction."""

from dataclasses import dataclass

import numpy as np

MAX_COMPONENTS = 7
RIDGE = 1.0


@dataclass(frozen=True)
class ResponseProjection:
    mean: np.ndarray
    basis: np.ndarray
    variance_explained: float

    @classmethod
    def fit(cls, responses: np.ndarray) -> "ResponseProjection":
        mean = responses.mean(axis=0)
        _, singular_values, vectors = np.linalg.svd(responses - mean, full_matrices=False)
        count = min(MAX_COMPONENTS, len(responses) - 1)
        if count < 1 or singular_values[0] == 0:
            raise ValueError("Direct response comparison requires variable development source features")
        variance = float(np.sum(singular_values[:count] ** 2) / np.sum(singular_values ** 2))
        return cls(mean, vectors[:count], variance)

    def project(self, responses: np.ndarray) -> np.ndarray:
        return (responses - self.mean) @ self.basis.T


@dataclass(frozen=True)
class TrainingEvent:
    grades: dict[str, int]
    brier_gains: dict[str, float]


@dataclass(frozen=True)
class ScoredSource:
    source_id: str
    grade: int
    semantic_score: float
    tribe_adjustment: float
    score: float
    readout_source_id: str | None


def _center(matrix: np.ndarray) -> np.ndarray:
    return matrix - matrix.mean(axis=0)


@dataclass(frozen=True)
class ForecastRanker:
    projection: ResponseProjection
    grade_weight: float
    tribe_weights: np.ndarray

    @classmethod
    def fit(cls, events: list[TrainingEvent], responses: dict[str, np.ndarray]) -> "ForecastRanker":
        """Fit the text score first, then explain its residual using TRIBE."""
        training_ids = sorted({source for event in events for source in event.grades})
        if len(training_ids) < 2:
            raise ValueError("Fitting requires at least two development sources")
        projection = ResponseProjection.fit(np.stack([responses[source] for source in training_ids]))
        latents = {source: projection.project(responses[source]) for source in training_ids}
        grades = np.concatenate([_center(np.array(list(event.grades.values()))) for event in events])
        gains = np.concatenate([_center(np.array([event.brier_gains[s] for s in event.grades])) for event in events])
        grade_variance = np.mean(grades ** 2)
        grade_weight = 0.0
        if grade_variance:
            covariance = np.mean(grades * gains)
            grade_weight = max(0.0, float(covariance / ((1 + RIDGE) * grade_variance)))
        residual = gains - grade_weight * grades

        design = np.concatenate([_center(np.stack([latents[s] for s in event.grades])) for event in events])
        scale = design.std(axis=0)
        scale[scale == 0] = 1.0
        design /= scale
        rows, columns = design.shape
        gram = design.T @ design / rows
        weights = np.linalg.solve(gram + RIDGE * np.eye(columns), design.T @ residual / rows) / scale
        return cls(projection, grade_weight, weights)

    def rank(self, grades: dict[str, int], responses: dict[str, np.ndarray], *, use_tribe: bool,
             readout_order: tuple[str, ...] | None = None) -> list[ScoredSource]:
        """Rank a fixed candidate set and attribute score to text and TRIBE separately."""
        sources = tuple(grades)
        if not sources:
            return []
        semantic = _center(np.array(list(grades.values()))) * self.grade_weight
        order = readout_order if readout_order is not None else sources
        if len(order) != len(sources) or set(order) != set(sources):
            raise ValueError("Readout order must be a permutation of the candidate sources")
        adjustment = np.zeros(len(sources))
        if use_tribe:
            latents = self.projection.project(np.stack([responses[source] for source in order]))
            adjustment = _center(latents) @ self.tribe_weights
        ranked = [ScoredSource(source, grades[source], float(base), float(delta), float(base + delta),
                               readout if use_tribe else None)
                  for source, readout, base, delta in zip(sources, order, semantic, adjustment, strict=True)]
        return sorted(ranked, key=lambda row: (row.score, row.grade), reverse=True)
