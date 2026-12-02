"""Persistent private actor state for a Prescience world."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from .forecast_update import SourceForecast, probability
from .state_engine import EMOTIONS, HALF_LIFE_ROUNDS, UPDATE_GAIN, EmotionVector, validate_emotion_vector

NEUTRAL_AFFECT = tuple(float(emotion == "neutral") for emotion in EMOTIONS)
_AFFECT_INDICES = tuple(i for i, emotion in enumerate(EMOTIONS) if emotion != "neutral")
_TRUST_PRIOR_STRENGTH = 4


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


@dataclass(frozen=True, slots=True)
class BrainProfile:
    actor_id: str
    attention_slots: int = 2
    openness: float = 0.8
    affect_sensitivity: float = 0.5
    share_threshold: float = 0.35
    default_trust: float = 0.65
    source_trust: Mapping[str, float] = field(default_factory=dict)
    baseline_affect: EmotionVector = NEUTRAL_AFFECT

    def __post_init__(self) -> None:
        _identifier(self.actor_id, "actor_id")
        if type(self.attention_slots) is not int or self.attention_slots < 0:
            raise ValueError("attention_slots must be a nonnegative integer")
        for name in ("openness", "affect_sensitivity", "share_threshold", "default_trust"):
            object.__setattr__(self, name, probability(getattr(self, name), name))
        if not isinstance(self.source_trust, Mapping):
            raise ValueError("source_trust must map sources or peers to trust estimates")
        trust = {
            _identifier(source, "source or peer ID"): probability(value, "source trust")
            for source, value in self.source_trust.items()
        }
        object.__setattr__(self, "source_trust", MappingProxyType(trust))
        object.__setattr__(self, "baseline_affect", validate_emotion_vector(self.baseline_affect, "baseline affect"))

    def snapshot(self) -> dict:
        return {
            "actor_id": self.actor_id, "attention_slots": self.attention_slots,
            "openness": self.openness, "affect_sensitivity": self.affect_sensitivity,
            "share_threshold": self.share_threshold, "default_trust": self.default_trust,
            "source_trust": dict(self.source_trust), "baseline_affect": list(self.baseline_affect),
        }


class EvidenceView(Protocol):
    """Only the fields available in an actor's inbox."""

    @property
    def id(self) -> str: ...

    @property
    def claim(self) -> str: ...

    @property
    def origin(self) -> str: ...

    @property
    def content(self) -> str: ...

    @property
    def probability_yes(self) -> float | None: ...

    @property
    def reference_probability_yes(self) -> float | None: ...


@dataclass(frozen=True, slots=True)
class Observation:
    evidence: EvidenceView
    via: str | None = None


@dataclass(frozen=True, slots=True)
class _Evidence:
    id: str
    claim: str
    origin: str
    content: str
    probability_yes: float | None
    reference_probability_yes: float | None
    confidence: float
    salience: float
    affect: EmotionVector

    def __post_init__(self) -> None:
        for name in ("id", "claim", "origin", "content"):
            _identifier(getattr(self, name), name)
        for name in ("probability_yes", "reference_probability_yes"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, probability(value, name))
        if self.probability_yes is None and self.reference_probability_yes is not None:
            raise ValueError("A reference probability requires a source forecast")
        object.__setattr__(self, "confidence", probability(self.confidence, "evidence confidence"))
        object.__setattr__(self, "salience", probability(self.salience, "evidence salience"))
        object.__setattr__(self, "affect", validate_emotion_vector(self.affect, "evidence affect"))

    @classmethod
    def observed(cls, item: EvidenceView) -> "_Evidence":
        affect = getattr(item, "affect", None)
        return cls(
            item.id, item.claim, item.origin, item.content, item.probability_yes, item.reference_probability_yes,
            getattr(item, "confidence", 1.0), getattr(item, "salience", 0.5),
            NEUTRAL_AFFECT if affect is None else affect,
        )

    @property
    def lineage(self) -> tuple[str, str]:
        return self.claim, self.origin

    def snapshot(self) -> dict:
        return {
            "id": self.id, "claim": self.claim, "origin": self.origin, "content": self.content,
            "probability_yes": self.probability_yes, "reference_probability_yes": self.reference_probability_yes,
            "confidence": self.confidence, "salience": self.salience, "affect": list(self.affect),
        }


@dataclass(slots=True)
class _Memory:
    evidence: _Evidence
    via: str | None
    observed_tick: int
    attended_tick: int | None = None

    def snapshot(self) -> dict:
        return {"evidence": self.evidence.snapshot(), "via": self.via,
                "observed_tick": self.observed_tick, "attended_tick": self.attended_tick}


class ActorBrain:
    """Update beliefs from attended evidence and select actions from private memory."""

    def __init__(self, profile: BrainProfile, prior_yes: float):
        self.profile = profile
        self.prior_yes = probability(prior_yes, "starting probability")
        self._probability_yes = self.prior_yes
        self._affect = profile.baseline_affect
        self._last_tick = -1
        self._memory: dict[str, _Memory] = {}
        self._considered: set[tuple[str, str]] = set()
        self._shared: list[str] = []
        self._feedback: dict[str, bool] = {}

    @property
    def probability_yes(self) -> float:
        return self._probability_yes

    @property
    def affect(self) -> EmotionVector:
        return self._affect

    def trust_for(self, origin: str) -> float:
        prior = self.profile.source_trust.get(origin, self.profile.default_trust)
        ratings = [value for source_id, value in self._feedback.items()
                   if self._memory[source_id].evidence.origin == origin]
        return (_TRUST_PRIOR_STRENGTH * prior + sum(ratings)) / (_TRUST_PRIOR_STRENGTH + len(ratings))

    def _delivery_trust(self, origin, via):
        trust = self.trust_for(origin)
        return trust * self.trust_for(via) if via is not None and via != origin else trust

    def forecast_observations(self, through_tick: int):
        """Yield only scored sources the actor attended by the forecast tick."""
        for entry in self._memory.values():
            evidence = entry.evidence
            if (entry.attended_tick is not None and entry.attended_tick <= through_tick
                    and evidence.probability_yes is not None and evidence.confidence):
                trust = self._delivery_trust(evidence.origin, entry.via)
                yield evidence.id, self.profile.openness * trust * evidence.confidence

    def attended_sources(self, *, through_tick: int | None = None) -> tuple[str, ...]:
        return tuple(source_id for source_id, entry in self._memory.items() if entry.attended_tick is not None
                     and (through_tick is None or entry.attended_tick <= through_tick))

    def advance(self, tick: int, observations: Iterable[EvidenceView | Observation] = (), *,
                priority_sources: frozenset[str] | None = None,
                information_gain: Callable[[str, tuple[str, ...]], float] | None = None,
                attention_slots: int | None = None, reaction_intensity: float = 1.0) -> dict:
        if type(tick) is not int or tick <= self._last_tick:
            raise ValueError("Actor ticks must strictly increase from zero")

        # Validate the whole inbox before changing the actor's state.
        observed_ids = []
        arrivals: dict[str, _Memory] = {}
        for item in observations:
            obs = item if isinstance(item, Observation) else Observation(item)
            source = _Evidence.observed(obs.evidence)
            if obs.via is not None:
                _identifier(obs.via, "messenger ID")
            prior_sighting = self._memory.get(source.id) or arrivals.get(source.id)
            if prior_sighting is not None and source != prior_sighting.evidence:
                raise ValueError(f"Observed source {source.id} changed content")
            if prior_sighting is None:
                arrivals[source.id] = _Memory(source, obs.via, tick)
            observed_ids.append(source.id)

        before, affect_before = self.probability_yes, self.affect
        decay = 2.0 ** (-(tick - max(self._last_tick, 0)) / HALF_LIFE_ROUNDS)
        self._affect = tuple(
            baseline + decay * (value - baseline)
            for value, baseline in zip(self._affect, self.profile.baseline_affect, strict=True)
        )
        self._last_tick = tick
        self._memory.update(arrivals)
        pending = self._rank(
            (entry for entry in self._memory.values() if entry.attended_tick is None), priority_sources
        )
        gain = {}
        slots = self.profile.attention_slots if attention_slots is None else attention_slots
        if information_gain is not None and pending:
            pending, gain = self._rank_by_information_gain(pending, information_gain, slots)
        attended, deferred = pending[:slots], pending[slots:]
        attention = [
            {"source_id": entry.evidence.id, "priority": self._engagement(entry),
             "reason": "attended" if index < slots else "attention_limit"}
            for index, entry in enumerate(pending)
        ]
        if priority_sources is not None:
            for row in attention:
                row["novel_forecast_evidence"] = row["source_id"] in priority_sources
        if gain:
            for row in attention:
                row["information_gain_bits"] = gain[row["source_id"]]
        effects = []
        for entry in attended:
            entry.attended_tick = tick
            self._affect = tuple(
                current + UPDATE_GAIN * reaction_intensity * (stimulus - current)
                for current, stimulus in zip(self._affect, entry.evidence.affect, strict=True)
            )
            effects.append(self._revise(entry))
        return {
            "tick": tick, "actor_id": self.profile.actor_id,
            "observed_source_ids": observed_ids,
            "attended_source_ids": [entry.evidence.id for entry in attended],
            "deferred_source_ids": [entry.evidence.id for entry in deferred],
            "probability_before": before, "probability_after": self.probability_yes,
            "affect_before": list(affect_before), "affect_after": list(self.affect),
            "attention": attention, "effects": effects,
        }

    def _rank_by_information_gain(self, pending, information_gain, slots):
        """Choose greedily and condition each slot on what earlier slots will reveal."""
        known = self.attended_sources()
        chosen = []
        gains = {}
        for slot in range(min(slots, len(pending))):
            scores = {entry.evidence.id: information_gain(entry.evidence.id, known) for entry in pending}
            # Preserve engagement order for equal information gain.
            best = max(range(len(pending)), key=lambda index: scores[pending[index].evidence.id])
            entry = pending.pop(best)
            source_id = entry.evidence.id
            chosen.append(entry)
            if slot == 0:
                gains.update(scores)
            gains[source_id] = scores[source_id]
            known += (source_id,)
        if not gains:
            gains = {entry.evidence.id: information_gain(entry.evidence.id, known) for entry in pending}
        return chosen + pending, gains

    def _revise(self, entry: _Memory) -> dict:
        evidence = entry.evidence
        before = self.probability_yes
        trust = self._delivery_trust(evidence.origin, entry.via)
        weight = 0.0
        if evidence.probability_yes is None or not evidence.confidence:
            reason = "no_probability_signal"
        elif evidence.lineage in self._considered:
            reason = "repeated_lineage"
        else:
            self._considered.add(evidence.lineage)
            weight = self.profile.openness * trust * evidence.confidence
            signal = SourceForecast(
                evidence.lineage, evidence.probability_yes, evidence.confidence,
                evidence.reference_probability_yes, "direct",
            )
            self._probability_yes = min(1.0, max(0.0, before + weight * signal.direction(before)))
            reason = "evidence_considered" if weight else "no_weight"
        return {
            "source_id": evidence.id, "claim": evidence.claim, "origin": evidence.origin, "via": entry.via,
            "reason": reason, "trust": trust, "weight": weight,
            "probability_before": before, "probability_after": self.probability_yes,
        }

    def _engagement(self, entry: _Memory) -> float:
        evidence = entry.evidence
        resonance = max(evidence.affect[i] * (0.5 + 0.5 * self.affect[i]) for i in _AFFECT_INDICES)
        interest = evidence.salience + (1.0 - evidence.salience) * self.profile.affect_sensitivity * resonance
        age = self._last_tick - entry.observed_tick
        return interest / (1.0 + age)

    def _rank(self, entries: Iterable[_Memory], priority_sources: frozenset[str] | None) -> list[_Memory]:
        preferred = priority_sources or frozenset()
        return sorted(entries, key=lambda item: (
            item.evidence.id not in preferred, -self._engagement(item), item.observed_tick, item.evidence.id,
        ))

    def suggest_share(self, *, priority_sources: frozenset[str] | None = None,
                      information_gain: Callable[[str], float] | None = None) -> str | None:
        shared_lineages = {self._memory[source_id].evidence.lineage for source_id in self._shared}
        candidates = self._rank(
            (entry for entry in self._memory.values() if entry.attended_tick is not None
             and entry.evidence.lineage not in shared_lineages
             and (information_gain is not None or self._engagement(entry) >= self.profile.share_threshold)), priority_sources,
        )
        if information_gain is not None and candidates:
            scores = [(information_gain(entry.evidence.id), entry.evidence.id) for entry in candidates]
            gain, source_id = max(scores, key=lambda score: score[0])
            return source_id if gain > 1e-12 else None
        return candidates[0].evidence.id if candidates else None

    def record_share(self, source_id: str) -> None:
        entry = self._attended(source_id)
        if any(self._memory[shared].evidence.lineage == entry.evidence.lineage for shared in self._shared):
            raise ValueError("Actor already shared this evidence lineage")
        self._shared.append(source_id)

    def record_feedback(self, source_id: str, accurate: bool) -> None:
        """Learn source reliability when an external check of an attended source is observed."""
        entry = self._attended(source_id)
        if type(accurate) is not bool:
            raise ValueError("Source feedback must be boolean")
        for verified, result in self._feedback.items():
            if self._memory[verified].evidence.lineage == entry.evidence.lineage:
                if result != accurate:
                    raise ValueError("Conflicting feedback for this evidence lineage")
                return
        self._feedback[source_id] = accurate

    def _attended(self, source_id: str) -> _Memory:
        entry = self._memory.get(source_id)
        if entry is None or entry.attended_tick is None:
            raise ValueError("Actor has not attended this source")
        return entry

    def snapshot(self) -> dict:
        return {
            "version": 1, "profile": self.profile.snapshot(), "prior_yes": self.prior_yes,
            "probability_yes": self.probability_yes, "affect": list(self.affect), "last_tick": self._last_tick,
            "memory": [entry.snapshot() for entry in self._memory.values()],
            "shared": self._shared.copy(), "feedback": self._feedback.copy(),
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "ActorBrain":
        if snapshot["version"] != 1:
            raise ValueError("Unsupported actor brain snapshot")
        brain = cls(BrainProfile(**snapshot["profile"]), snapshot["prior_yes"])
        brain._probability_yes = probability(snapshot["probability_yes"], "snapshot probability")
        brain._affect = validate_emotion_vector(snapshot["affect"], "snapshot affect")
        brain._last_tick = snapshot["last_tick"]
        if type(brain._last_tick) is not int or brain._last_tick < -1:
            raise ValueError("Invalid actor snapshot tick")
        for row in snapshot["memory"]:
            evidence = _Evidence(**row["evidence"])
            observed, attended = row["observed_tick"], row["attended_tick"]
            if (type(observed) is not int or not 0 <= observed <= brain._last_tick
                    or (attended is not None and (
                        type(attended) is not int or not observed <= attended <= brain._last_tick))
                    or evidence.id in brain._memory):
                raise ValueError("Invalid actor memory snapshot")
            via = None if row["via"] is None else _identifier(row["via"], "messenger ID")
            brain._memory[evidence.id] = _Memory(evidence, via, observed, attended)
            if attended is not None and evidence.probability_yes is not None and evidence.confidence:
                brain._considered.add(evidence.lineage)
        for source_id in snapshot["shared"]:
            brain.record_share(source_id)
        for source_id, accurate in snapshot["feedback"].items():
            brain.record_feedback(source_id, accurate)
        return brain
