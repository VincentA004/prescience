"""Actor-local forecast updates with source lineage and optional latent redundancy."""

import math
from dataclasses import dataclass, replace
from statistics import fmean


def _number(value, name: str, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return float(value)


def _unit_vector(values) -> tuple[float, ...]:
    if not isinstance(values, list) or not 1 <= len(values) <= 64:
        raise ValueError("A belief source must have a latent vector of 1 to 64 numbers")
    vector = tuple(_number(x, "latent coordinate", -1e6, 1e6) for x in values)
    norm = math.hypot(*vector)
    return tuple(x / norm for x in vector) if norm else vector


@dataclass(frozen=True)
class BeliefSignal:
    claim: str
    origin: str
    log_odds_shift: float
    confidence: float
    latent: tuple[float, ...]


@dataclass(frozen=True)
class BeliefSettings:
    signals: dict[str, BeliefSignal]
    strength: float
    neural_weight: float
    max_log_odds_shift: float

    @classmethod
    def from_config(cls, config: dict, known_sources: set[str], readout_sources: dict | None = None) -> "BeliefSettings":
        required = {"strength", "neural_weight", "max_log_odds_shift", "sources"}
        if not isinstance(config, dict) or set(config) != required or not isinstance(config["sources"], dict):
            raise ValueError("belief requires strength, neural_weight, max_log_odds_shift, and sources")
        sources = config["sources"]
        if not sources or sources.keys() != known_sources:
            raise ValueError("Belief signals must cover the tagged initial sources")
        parsed = {}
        for source, row in sources.items():
            if (not isinstance(row, dict) or set(row) != {"claim", "origin", "log_odds_shift", "confidence", "latent"}
                    or any(not isinstance(row[k], str) or not row[k].strip() for k in ("claim", "origin"))):
                raise ValueError(f"Invalid evidence provenance for {source}")
            parsed[source] = BeliefSignal(row["claim"], row["origin"],
                                          _number(row["log_odds_shift"], "log_odds_shift", -20, 20),
                                          _number(row["confidence"], "confidence", 0, 1), _unit_vector(row["latent"]))
        if len({len(signal.latent) for signal in parsed.values()}) != 1:
            raise ValueError("Belief latents must all have the same dimension")
        if readout_sources:
            parsed = {source: replace(signal, latent=parsed[readout_sources[source]].latent)
                      for source, signal in parsed.items()}
        return cls(parsed, _number(config["strength"], "strength", 0, 1),
                   _number(config["neural_weight"], "neural_weight", 0, 1),
                   _number(config["max_log_odds_shift"], "max_log_odds_shift", 0, 20))


class ActorBelief:
    def __init__(self, settings: BeliefSettings, prior: float, baseline_sources=()):
        self.settings = settings
        self.prior = _number(prior, "starting probability", 0, 1)
        self.seen = dict.fromkeys(baseline_sources)
        if not self.seen.keys() <= settings.signals.keys():
            raise ValueError("The starting ballot references an unscored source")
        self.used = list(self.seen)
        clipped = max(1e-6, min(1 - 1e-6, prior))
        self.prior_log_odds = math.log(clipped / (1 - clipped))
        self.shift = 0.0

    @property
    def probability(self) -> float:
        if self.shift == 0:
            return self.prior
        return 1 / (1 + math.exp(-(self.prior_log_odds + self.shift)))

    def snapshot(self) -> dict:
        return {"prior": self.prior, "probability_yes": self.probability, "log_odds_shift": self.shift,
                "seen_sources": list(self.seen), "used_sources": list(self.used)}

    def observe(self, observations) -> dict:
        sources = tuple(observations)
        if any(source not in self.settings.signals for source in sources):
            raise ValueError("Cannot update a belief from an unscored source")
        before = self.probability
        effects = []
        for source in sources:
            if source in self.seen:
                effects.append({"source_id": source, "reason": "repeated_source", "applied_shift": 0.0})
                continue
            self.seen[source] = None
            signal = self.settings.signals[source]
            peers = [self.settings.signals[key] for key in self.used if self.settings.signals[key].claim == signal.claim]
            if any(peer.origin == signal.origin for peer in peers):
                effects.append({"source_id": source, "reason": "same_claim_origin", "applied_shift": 0.0})
                continue
            same_direction = [peer for peer in peers if peer.log_odds_shift * signal.log_odds_shift > 0]
            similar_sources = (self.settings.signals[key] for key in self.used)
            similarity = math.fsum(max(0.0, math.fsum(x * y for x, y in zip(signal.latent, peer.latent, strict=True)))
                                   for peer in similar_sources if peer.log_odds_shift * signal.log_odds_shift > 0)
            penalty = 1 + len(same_direction) + self.settings.neural_weight * similarity
            delta = self.settings.strength * signal.confidence * signal.log_odds_shift / penalty
            limit = self.settings.max_log_odds_shift
            updated = max(-limit, min(limit, self.shift + delta))
            effects.append({"source_id": source, "reason": "new_origin", "claim": signal.claim, "origin": signal.origin,
                            "latent_redundancy": similarity, "applied_shift": updated - self.shift})
            if delta:
                self.used.append(source)
            self.shift = updated
        return {"probability_before": before, "effects": effects, "state": self.snapshot()}


def beliefs_from_ballots(settings: BeliefSettings, phase: dict) -> dict[int, ActorBelief]:
    return {b["actor_id"]: ActorBelief(settings, b["probability_yes"],
                                       (s["observation_id"] for s in b["observed_sources"]))
            for b in phase["ballots"]}


def pooled_beliefs(beliefs: dict[int, ActorBelief]) -> dict:
    return {"pre_discussion": fmean(b.prior for b in beliefs.values()),
            "post_discussion": fmean(b.probability for b in beliefs.values()),
            "actor_count": len(beliefs)}
