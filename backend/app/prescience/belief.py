"""Actor-local forecast updates with source lineage and optional latent redundancy."""

import math
from dataclasses import dataclass, replace
from statistics import fmean

from .actor_encoder import ActorEncoderSettings
from .bayesian_belief import AdviceProfile, BayesianOdds, peer_trust
from .forecast_update import ForecastBelief, ForecastUpdateSettings, calibrated_pool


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
class BayesianBeliefSettings:
    reference_peer_weight: float
    source_channels: dict[str, str]
    actor_profiles: dict[int, AdviceProfile]
    encoder: ActorEncoderSettings | None = None
    dynamic_trust: dict[int, dict[str, tuple[int, ...]]] | None = None

    @classmethod
    def from_config(cls, config: dict, sources: set[str]) -> "BayesianBeliefSettings":
        required = {"reference_peer_weight", "source_channels", "actor_profiles"}
        if not isinstance(config, dict) or config.keys() - {"encoder", "dynamic_trust"} != required:
            raise ValueError("bayesian requires reference_peer_weight, source_channels, and actor_profiles")
        reference = _number(config["reference_peer_weight"], "reference_peer_weight", 0.01, 0.99)
        channels = config["source_channels"]
        if (not isinstance(channels, dict) or channels.keys() != sources
                or any(channel not in ("direct", "peer") for channel in channels.values())):
            raise ValueError("Bayesian evidence needs a direct or peer channel for each source")
        rows = config["actor_profiles"]
        if (not isinstance(rows, dict) or not rows
                or any(not isinstance(actor, str) or not actor.isascii() or not actor.isdecimal()
                       or str(int(actor)) != actor or not isinstance(masses, list) for actor, masses in rows.items())):
            raise ValueError("Bayesian actor profiles must map canonical actor IDs to posterior masses")
        encoder = ActorEncoderSettings.from_config(config["encoder"], rows.keys()) if "encoder" in config else None
        trust = None
        if "dynamic_trust" in config:
            histories = config["dynamic_trust"]
            if not isinstance(histories, dict) or histories.keys() != rows.keys():
                raise ValueError("Dynamic trust histories must match the Bayesian actor profiles")
            trust = {}
            for actor, origin_results in histories.items():
                if not isinstance(origin_results, dict) or any(
                    not isinstance(origin, str) or not origin.strip() or not isinstance(results, list)
                    or any(type(result) is not int or result not in (0, 1) for result in results)
                    for origin, results in origin_results.items()
                ):
                    raise ValueError("Dynamic trust needs resolved binary feedback per peer origin")
                trust[int(actor)] = {origin: tuple(results) for origin, results in origin_results.items()}
        return cls(reference, dict(channels), {int(actor): AdviceProfile(tuple(masses)) for actor, masses in rows.items()},
                   encoder, trust)


@dataclass(frozen=True)
class BeliefSettings:
    signals: dict[str, BeliefSignal]
    strength: float
    neural_weight: float
    max_log_odds_shift: float
    bayesian: BayesianBeliefSettings | None = None
    forecast_update: ForecastUpdateSettings | None = None

    @classmethod
    def from_config(cls, config: dict, known_sources: set[str], readout_sources: dict | None = None) -> "BeliefSettings":
        required = {"strength", "neural_weight", "max_log_odds_shift", "sources"}
        if (not isinstance(config, dict) or set(config) - {"bayesian", "forecast_update"} != required
                or not isinstance(config["sources"], dict)):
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
        bayesian = BayesianBeliefSettings.from_config(config["bayesian"], known_sources) if "bayesian" in config else None
        forecast_update = None
        if "forecast_update" in config:
            if bayesian is not None:
                raise ValueError("Choose one belief update policy")
            provenance = {source: (signal.claim, signal.origin) for source, signal in parsed.items()}
            forecast_update = ForecastUpdateSettings.from_config(config["forecast_update"], provenance)
        return cls(parsed, _number(config["strength"], "strength", 0, 1),
                   _number(config["neural_weight"], "neural_weight", 0, 1),
                   _number(config["max_log_odds_shift"], "max_log_odds_shift", 0, 20), bayesian, forecast_update)


class ActorBelief:
    def __init__(self, settings: BeliefSettings, prior: float, baseline_sources=(), *, actor_id=None):
        self.settings = settings
        self.prior = _number(prior, "starting probability", 0, 1)
        self.seen = dict.fromkeys(baseline_sources)
        if not self.seen.keys() <= settings.signals.keys():
            raise ValueError("The starting ballot references an unscored source")
        self.used = list(self.seen)
        clipped = max(1e-6, min(1 - 1e-6, prior))
        self.prior_log_odds = math.log(clipped / (1 - clipped))
        self.shift = 0.0
        self.bayesian = None
        self.encoded_sources = None
        self.trusted_sources = None
        if settings.bayesian is not None:
            policy = settings.bayesian
            if actor_id not in policy.actor_profiles:
                raise ValueError("Missing Bayesian profile for the starting actor")
            self.bayesian = BayesianOdds(policy.actor_profiles[actor_id], policy.reference_peer_weight, self.prior,
                                         self.prior_log_odds, settings.max_log_odds_shift)
            if policy.encoder is not None:
                self.encoded_sources = {origin: policy.encoder.model.encode_history(history)
                                        for origin, history in policy.encoder.histories[actor_id].items()}
            if policy.dynamic_trust is not None:
                self.trusted_sources = {origin: peer_trust(history)
                                        for origin, history in policy.dynamic_trust[actor_id].items()}

    @property
    def probability(self) -> float:
        if self.bayesian is not None:
            return self.bayesian.probability
        if self.shift == 0:
            return self.prior
        return 1 / (1 + math.exp(-(self.prior_log_odds + self.shift)))

    def snapshot(self) -> dict:
        state = {"prior": self.prior, "probability_yes": self.probability, "log_odds_shift": self.shift,
                 "seen_sources": list(self.seen), "used_sources": list(self.used)}
        if self.bayesian is not None:
            state["bayesian"] = {
                "peer_weight": self.bayesian.profile.peer_weight,
                "probability_sd": self.bayesian.probability_sd,
            }
        if self.encoded_sources is not None:
            state["actor_encoder"] = self.encoded_sources
        if self.trusted_sources is not None:
            state["dynamic_trust"] = self.trusted_sources
        return state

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
            effect = {"source_id": source, "reason": "new_origin", "claim": signal.claim, "origin": signal.origin,
                      "latent_redundancy": similarity}
            gain = 1.0
            if self.bayesian is None:
                limit = self.settings.max_log_odds_shift
                updated = max(-limit, min(limit, self.shift + delta))
            else:
                channel = self.settings.bayesian.source_channels[source]
                adaptive_gain = 1.0
                if self.encoded_sources is not None and channel == "peer":
                    encoding = self.encoded_sources.get(signal.origin)
                    if encoding is not None:
                        adaptive_gain = encoding["gain"]
                    effect["encoder_gain"] = adaptive_gain
                if self.trusted_sources is not None and channel == "peer":
                    trust_gain = self.trusted_sources.get(signal.origin, {"gain": 1.0})["gain"]
                    adaptive_gain *= trust_gain
                    effect["trust_gain"] = trust_gain
                gain = adaptive_gain * self.bayesian.observe(channel, delta * adaptive_gain)
                updated = self.bayesian.log_odds_shift
                effect.update(channel=channel, expected_gain=gain)
            effects.append({**effect, "applied_shift": updated - self.shift})
            if delta and gain:
                self.used.append(source)
            self.shift = updated
        return {"probability_before": before, "effects": effects, "state": self.snapshot()}


def beliefs_from_ballots(settings: BeliefSettings, phase: dict) -> dict[int, ActorBelief | ForecastBelief]:
    if settings.forecast_update is not None:
        if settings.forecast_update.peer_weights.keys() != {str(ballot["actor_id"]) for ballot in phase["ballots"]}:
            raise ValueError("Forecast update peer weights must match the starting ballot actor IDs")
        return {b["actor_id"]: ForecastBelief(settings.forecast_update, b["probability_yes"],
                                             (s["observation_id"] for s in b["observed_sources"]),
                                             actor_id=b["actor_id"]) for b in phase["ballots"]}
    if settings.bayesian is not None and settings.bayesian.actor_profiles.keys() != {
        ballot["actor_id"] for ballot in phase["ballots"]
    }:
        raise ValueError("Bayesian profiles must match the starting ballot actor IDs")
    return {b["actor_id"]: ActorBelief(settings, b["probability_yes"],
                                       (s["observation_id"] for s in b["observed_sources"]), actor_id=b["actor_id"])
            for b in phase["ballots"]}


def pooled_beliefs(beliefs: dict[int, ActorBelief | ForecastBelief]) -> dict:
    report = {"pre_discussion": fmean(b.prior for b in beliefs.values()),
              "post_discussion": fmean(b.probability for b in beliefs.values()),
              "actor_count": len(beliefs)}
    if isinstance(next(iter(beliefs.values())), ForecastBelief):
        report["calibrated_pre_discussion"] = calibrated_pool(beliefs)
    return report
