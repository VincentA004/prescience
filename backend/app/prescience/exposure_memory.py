"""Independent evidence update and an optional per-actor latent redundancy state."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Evidence:
    source_id: str
    origin: str
    log_likelihood_ratio: float
    vector: np.ndarray | None = None


class ExposureMemory:
    """Accumulate evidence odds from distinct origins and track both directions."""

    def __init__(self, prior: float, *, discount: float = 0.0, limit: float = 20.0):
        if not 0 <= prior <= 1 or not math.isfinite(discount) or discount < 0 or not 0 < limit <= 20:
            raise ValueError("Expected a bounded prior, finite nonnegative discount and positive odds limit")
        self.prior = prior
        clipped = min(1 - 1e-6, max(prior, 1e-6))
        self.prior_odds = math.log(clipped / (1 - clipped))
        self.limit = limit
        self.discount = discount
        self.delta = 0.0
        self.sources: set[str] = set()
        self.origins: set[str] = set()
        self.direction_memory: dict[bool, np.ndarray] = {}

    @property
    def probability(self) -> float:
        if self.delta == 0:
            return self.prior
        return 1.0 / (1.0 + math.exp(-(self.prior_odds + self.delta)))

    def observe(self, evidence: Evidence) -> dict:
        shift = evidence.log_likelihood_ratio
        if not math.isfinite(shift) or not evidence.source_id or not evidence.origin:
            raise ValueError("Evidence needs source and origin IDs and a finite log likelihood ratio")
        if evidence.source_id in self.sources:
            return {"status": "repeated-source", "similarity": 0.0, "applied": 0.0}
        if evidence.origin in self.origins:
            self.sources.add(evidence.source_id)
            return {"status": "same-origin", "similarity": 0.0, "applied": 0.0}
        if shift == 0:
            self.sources.add(evidence.source_id)
            return {"status": "neutral", "similarity": 0.0, "applied": 0.0}
        direction = shift > 0
        similarity = 0.0
        if self.discount and evidence.vector is not None:
            vector = np.asarray(evidence.vector, dtype=np.float64)
            if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                raise ValueError("Evidence vectors must be finite and one-dimensional")
            norm = np.linalg.norm(vector)
            if norm:
                vector = vector / norm
                previous = self.direction_memory.get(direction)
                if previous is None:
                    self.direction_memory[direction] = vector.copy()
                else:
                    if previous.shape != vector.shape:
                        raise ValueError("Evidence vectors must use the same representation dimension")
                    magnitude = np.linalg.norm(previous)
                    if magnitude:
                        similarity = float(np.clip(np.dot(vector, previous) / magnitude, 0.0, 1.0))
                    self.direction_memory[direction] = previous + vector
        self.sources.add(evidence.source_id)
        self.origins.add(evidence.origin)
        after = min(self.limit, max(-self.limit, self.delta + shift / (1 + self.discount * similarity)))
        applied = after - self.delta
        self.delta = after
        return {"status": "new-evidence", "similarity": similarity, "applied": applied}
