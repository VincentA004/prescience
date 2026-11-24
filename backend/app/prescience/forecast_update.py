"""Bounded belief revision from observed primary evidence and peer forecasts."""

from dataclasses import dataclass
from math import fsum
from statistics import fmean


def probability(value, label: str) -> float:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a finite number in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class SourceForecast:
    lineage: tuple[str, str]
    probability_yes: float
    confidence: float
    reference_probability_yes: float | None
    channel: str

    @property
    def is_peer(self) -> bool:
        return self.channel == "peer"

    def direction(self, prior: float) -> float:
        if self.reference_probability_yes is None:
            return self.probability_yes - prior
        change = self.probability_yes - self.reference_probability_yes
        return max(-prior, min(1 - prior, change))


@dataclass(frozen=True)
class ForecastUpdateSettings:
    prior_floor: float
    update_rate: float
    peer_weights: dict[str, float]
    sources: dict[str, SourceForecast]

    @classmethod
    def from_config(cls, config: dict, provenance: dict) -> "ForecastUpdateSettings":
        if not isinstance(config, dict) or config.keys() != {"prior_floor", "update_rate", "peer_weights", "sources"}:
            raise ValueError("forecast_update needs prior_floor, update_rate, peer_weights, and sources")
        floor = probability(config["prior_floor"], "prior_floor")
        if floor >= 0.5:
            raise ValueError("prior_floor must be below 0.5")
        weights = config["peer_weights"]
        if not isinstance(weights, dict):
            raise ValueError("peer_weights must map starting actor IDs to weights")
        sources = config["sources"]
        if not isinstance(sources, dict) or sources.keys() != provenance.keys():
            raise ValueError("forecast_update must cover the tagged initial sources")
        parsed = {}
        for source, row in sources.items():
            required = {"probability_yes", "confidence", "reference_probability_yes"}
            if not isinstance(row, dict) or row.keys() - {"channel"} != required:
                raise ValueError(f"Invalid forecast update inputs for {source}")
            claim, origin = provenance[source]
            reference = row["reference_probability_yes"]
            channel = row.get("channel", "peer" if reference is None else "direct")
            if channel not in ("direct", "peer") or (channel == "peer" and reference is not None):
                raise ValueError(f"Invalid forecast update channel for {source}")
            parsed[source] = SourceForecast(
                (claim, origin), probability(row["probability_yes"], "source probability"),
                probability(row["confidence"], "source confidence"),
                None if reference is None else probability(reference, "reference probability"), channel,
            )
        return cls(floor, probability(config["update_rate"], "update_rate"),
                   {actor: probability(weight, "peer weight") for actor, weight in weights.items()}, parsed)


class ForecastBelief:
    """Compute each revision from the same anchor and the current set of unique evidence."""

    def __init__(self, settings: ForecastUpdateSettings, prior: float, baseline_sources, *, actor_id: int):
        self.settings = settings
        self.prior = probability(prior, "starting probability")
        self.calibrated_prior = max(settings.prior_floor, min(1 - settings.prior_floor, self.prior))
        self.probability = self.calibrated_prior
        self.peer_weight = settings.peer_weights[str(actor_id)]
        self.seen = dict.fromkeys(baseline_sources)
        if not self.seen.keys() <= settings.sources.keys():
            raise ValueError("The starting ballot references an unscored source")
        self._prior_lineages = {settings.sources[source].lineage for source in self.seen}
        self._proposals: dict[tuple[str, str], str] = {}

    def snapshot(self) -> dict:
        used = sorted(source for source in self._proposals.values()
                      if self.settings.update_rate and (self.peer_weight or not self.settings.sources[source].is_peer))
        return {
            "prior": self.prior, "calibrated_prior": self.calibrated_prior, "probability_yes": self.probability,
            "peer_weight": self.peer_weight, "seen_sources": list(self.seen), "used_sources": used,
        }

    def observe(self, observations) -> dict:
        observations = tuple(observations)
        sources = self.settings.sources
        if any(source not in sources for source in observations):
            raise ValueError("Cannot update a belief from an unscored source")
        before = self.probability
        effects = []
        for source in observations:
            proposal = sources[source]
            previous = self._proposals.get(proposal.lineage)
            if source in self.seen:
                reason = "repeated_source"
            elif proposal.lineage in self._prior_lineages:
                reason = "in_starting_ballot"
            elif not proposal.confidence or (not proposal.is_peer and
                                              proposal.probability_yes == proposal.reference_probability_yes):
                reason = "no_signal"
            elif previous is not None and (-sources[previous].confidence, previous) <= (-proposal.confidence, source):
                reason = "same_lineage"
            else:
                self._proposals[proposal.lineage] = source
                reason = "stronger_lineage_proposal" if previous is not None else "new_lineage"
            effects.append({"source_id": source, "reason": reason})
            self.seen[source] = None
        self.probability = self._forecast()
        return {"probability_before": before, "effects": effects, "state": self.snapshot()}

    def _forecast(self) -> float:
        direct, peer = [], []
        for source_id in sorted(self._proposals.values()):
            source = self.settings.sources[source_id]
            channel = peer if source.is_peer else direct
            channel.append((source.confidence, source.direction(self.calibrated_prior)))
        contributions = []
        for channel, willingness in ((direct, 1.0), (peer, self.peer_weight)):
            total = fsum(weight for weight, _ in channel)
            if total:
                mass = min(1.0, total) * willingness
                average = fsum(weight * change for weight, change in channel) / total
                contributions.append((mass, average))
        denominator = max(1.0, fsum(mass for mass, _ in contributions))
        change = fsum(mass * direction for mass, direction in contributions) / denominator
        return max(0.0, min(1.0, self.calibrated_prior + self.settings.update_rate * change))


def calibrated_pool(beliefs: dict[int, ForecastBelief]) -> float:
    return fmean(belief.calibrated_prior for belief in beliefs.values())
