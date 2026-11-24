"""An actor's posterior over how strongly they incorporate peer advice."""

import math
from dataclasses import dataclass

PEER_WEIGHTS = tuple(i / 50 for i in range(51))
TRUST_PRIOR = 4


def peer_trust(results):
    """Update a symmetric Beta prior with resolved forecasts from one adviser."""
    correct = sum(results)
    reliability = (TRUST_PRIOR + correct) / (2 * TRUST_PRIOR + len(results))
    return {"resolved_forecasts": len(results), "correct": correct,
            "reliability": reliability, "gain": 2 * reliability}


@dataclass(frozen=True)
class AdviceHistory:
    disagreement_squared: float = 0.0
    disagreement_times_revision: float = 0.0
    revision_squared: float = 0.0
    observations: int = 0

    def observe(self, own: float, peer: float, revised: float, scale: float = 1.0) -> "AdviceHistory":
        if not all(math.isfinite(x) for x in (own, peer, revised, scale)) or scale <= 0:
            raise ValueError("Advice observations need finite estimates and positive scale")
        disagreement = (peer - own) / scale
        revision = (revised - own) / scale
        return AdviceHistory(
            self.disagreement_squared + disagreement ** 2,
            self.disagreement_times_revision + disagreement * revision,
            self.revision_squared + revision ** 2,
            self.observations + 1,
        )

    def residual_squared(self, weight: float) -> float:
        return max(0.0, self.revision_squared - 2 * weight * self.disagreement_times_revision
                   + weight ** 2 * self.disagreement_squared)


@dataclass(frozen=True)
class AdviceProfile:
    probabilities: tuple[float, ...]

    @classmethod
    def from_log_masses(cls, log_masses) -> "AdviceProfile":
        values = tuple(log_masses)
        if (len(values) != len(PEER_WEIGHTS) or any(math.isnan(x) or x == math.inf for x in values)
                or not any(math.isfinite(x) for x in values)):
            raise ValueError("An advice profile needs at least one finite log mass on the peer-weight grid")
        largest = max(values)
        masses = tuple(math.exp(item - largest) for item in values)
        total = math.fsum(masses)
        return cls(tuple(mass / total for mass in masses))

    def __post_init__(self):
        if len(self.probabilities) != len(PEER_WEIGHTS) or any(
            type(p) not in (int, float) or not 0 <= p <= 1 for p in self.probabilities
        ):
            raise ValueError("An advice profile needs a probability distribution over the peer-weight grid")
        total = math.fsum(self.probabilities)
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError("An advice profile needs a probability distribution over the peer-weight grid")
        object.__setattr__(self, "probabilities", tuple(p / total for p in self.probabilities))

    def condition(self, history: AdviceHistory, noise: float) -> tuple["AdviceProfile", float]:
        if not math.isfinite(noise) or noise <= 0:
            raise ValueError("Revision noise must be positive and finite")
        log_mass = tuple(
            math.log(mass) - history.residual_squared(weight) / (2 * noise ** 2) if mass else -math.inf
            for mass, weight in zip(self.probabilities, PEER_WEIGHTS, strict=True)
        )
        largest = max(log_mass)
        log_evidence = largest + math.log(math.fsum(math.exp(item - largest) for item in log_mass))
        log_evidence -= history.observations * math.log(noise * math.sqrt(2 * math.pi))
        return self.from_log_masses(log_mass), log_evidence

    @property
    def peer_weight(self) -> float:
        return math.fsum(p * w for p, w in zip(self.probabilities, PEER_WEIGHTS, strict=True))

class BayesianOdds:
    """Pool event probabilities across an actor's calibrated peer-weight posterior."""

    def __init__(self, profile: AdviceProfile, reference: float, prior: float, prior_log_odds: float, limit: float):
        self.profile = profile
        self.prior = prior
        self.prior_log_odds = prior_log_odds
        self.limit = limit
        self.shifts = [0.0] * len(PEER_WEIGHTS)
        self.probability = prior
        self.probability_sd = 0.0
        self.log_odds_shift = 0.0
        self.gains = {
            "direct": tuple((1 - weight) / (1 - reference) for weight in PEER_WEIGHTS),
            "peer": tuple(weight / reference for weight in PEER_WEIGHTS),
        }

    def observe(self, channel: str, log_odds_shift: float) -> float:
        gains = self.gains[channel]
        self.shifts = [
            max(-self.limit, min(self.limit, shift + gain * log_odds_shift))
            for shift, gain in zip(self.shifts, gains, strict=True)
        ]
        self._update_moments()
        return math.fsum(gain * mass for gain, mass in zip(gains, self.profile.probabilities, strict=True))

    def _update_moments(self):
        weights = self.profile.probabilities
        if not any(shift for shift, mass in zip(self.shifts, weights, strict=True) if mass):
            self.probability, self.probability_sd, self.log_odds_shift = self.prior, 0.0, 0.0
            return
        probabilities = [1 / (1 + math.exp(-(self.prior_log_odds + shift))) for shift in self.shifts]
        mean = math.fsum(p * mass for p, mass in zip(probabilities, weights, strict=True))
        complement = math.fsum((1 - p) * mass for p, mass in zip(probabilities, weights, strict=True))
        variance = math.fsum((p - mean) ** 2 * mass for p, mass in zip(probabilities, weights, strict=True))
        self.probability = mean / (mean + complement)
        self.probability_sd = math.sqrt(variance)
        self.log_odds_shift = math.log(mean / complement) - self.prior_log_odds
