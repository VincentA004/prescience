"""Allocate repost opportunities independently of the evidence used to choose a target."""

import math
import re
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from random import Random

from .action_controller import ObservedPost, RepostDecision
from .state_engine import EmotionVector

RANKING_ARMS = {"text-only": "text", "tribe-ranked": "tribe", "tribe-shuffled": "shuffled"}
DEFAULT_NEURAL_WEIGHT = 0.50
_WORDS = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.IGNORECASE)
_STOPWORDS = frozenset(
    "a an and are at be before by contract do does for from had has have how if in is it of on or "
    "outcome resolves settlement that the then this to was were what when which will with yes no".split()
)


def _terms(text: str) -> set[str]:
    return {
        word for word in _WORDS.findall(text.lower())
        if word not in _STOPWORDS and not (word.isdigit() and len(word) == 4)
    }


def text_relevance(question: str, sources: Mapping[str, str]) -> dict[str, float]:
    """Score each source against the frozen question using unique term coverage."""
    query = _terms(question)
    return {
        source_id: len(query & _terms(text.split(" • ", maxsplit=2)[-1])) / len(query) if query else 0.0
        for source_id, text in sources.items()
    }


def permute_readouts(readouts: Mapping[str, EmotionVector], seed: int) -> dict[str, str]:
    """Return a reproducible reassignment with no source mapped to itself."""
    source_ids = sorted(readouts)
    if len(source_ids) < 2:
        raise ValueError("The shuffled control needs at least two source readouts")
    Random(f"prescience-source-permutation:{seed}").shuffle(source_ids)
    return dict(zip(source_ids, source_ids[1:] + source_ids[:1], strict=True))


def root_mean_square_distance(left: EmotionVector, right: EmotionVector) -> float:
    return math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(left, right, strict=True)) / len(left))


@dataclass(frozen=True, slots=True)
class EvidenceCandidate:
    source_id: str
    post: ObservedPost


def eligible_evidence(
    actor_id: int, observed_posts: Iterable[ObservedPost], source_roots: Mapping[int, str],
    own_source: str | None, reposted_targets: Set[int],
) -> tuple[EvidenceCandidate, ...]:
    """Allow the original source or its native copies, keeping one observed copy per source."""
    candidates = {}
    for post in observed_posts:
        root = post.native_target_id
        source_id = source_roots.get(root)
        if source_id is None or source_id == own_source or post.author_id == actor_id or root in reposted_targets:
            continue
        previous = candidates.get(source_id)
        if previous is None or previous.post.post_id < post.post_id:
            candidates[source_id] = EvidenceCandidate(source_id, post)
    return tuple(candidates[key] for key in sorted(candidates))


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    source_id: str
    post_id: int
    text_relevance: float
    neural_novelty: float
    score: float


@dataclass(frozen=True, slots=True)
class EvidenceDecision:
    opportunity: bool
    selected_source_id: str | None
    candidates: tuple[RankedCandidate, ...]


@dataclass(frozen=True)
class EvidenceRanker:
    variant: str
    opportunities: Mapping[int, frozenset[int]]
    relevance: Mapping[str, float]
    readouts: Mapping[str, EmotionVector]
    readout_sources: Mapping[str, str]
    neural_weight: float
    neutral_scale: float

    @classmethod
    def build(
        cls, settings: dict, *, seed: int, schedule: list[list[int]], question: str,
        sources: Mapping[str, str], readouts: Mapping[str, EmotionVector],
    ) -> "EvidenceRanker":
        variant = settings.get("variant")
        if variant not in RANKING_ARMS.values():
            raise ValueError("Evidence ranking requires the text, tribe, or shuffled variant")
        if set(settings) - {"variant", "reposts_per_actor", "neural_weight", "neutral_scale"}:
            raise ValueError("Unexpected evidence-ranking setting")
        budget = settings.get("reposts_per_actor", 1)
        weight = settings.get("neural_weight", DEFAULT_NEURAL_WEIGHT)
        scale = settings.get("neutral_scale")
        if type(budget) is not int or budget < 0:
            raise ValueError("reposts_per_actor must be a nonnegative integer")
        if (type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1
                or type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0):
            raise ValueError("Evidence ranking needs a weight in [0, 1] and a positive neutral scale")
        if not isinstance(schedule, list) or not schedule or not any(schedule):
            raise ValueError("Evidence ranking requires an explicit activation schedule")
        if len(sources) < 2 or not sources.keys() <= readouts.keys():
            raise ValueError("Evidence ranking needs at least two archived sources with readouts")
        actor_rounds: dict[int, list[int]] = {}
        for round_number, actors in enumerate(schedule):
            if not isinstance(actors, list) or any(type(actor) is not int or actor < 0 for actor in actors):
                raise ValueError("Evidence ranking requires valid actor IDs for each round")
            if len(set(actors)) != len(actors):
                raise ValueError("Evidence ranking requires unique actor IDs per round")
            for actor_id in actors:
                actor_rounds.setdefault(actor_id, []).append(round_number)
        if any(len(rounds) < budget for rounds in actor_rounds.values()):
            raise ValueError("The repost budget exceeds an actor's scheduled activations")
        opportunities = {
            actor_id: frozenset(Random(f"prescience-evidence-budget:{seed}:{actor_id}").sample(rounds, budget))
            for actor_id, rounds in actor_rounds.items()
        }
        event_readouts = {key: readouts[key] for key in sources}
        assignment = permute_readouts(event_readouts, seed) if variant == "shuffled" else {key: key for key in sources}
        return cls(variant, opportunities, text_relevance(question, sources),
                   {key: event_readouts[value] for key, value in assignment.items()}, assignment, weight, scale)

    def decide(
        self, actor_id: int, round_number: int, state: EmotionVector, candidates: tuple[EvidenceCandidate, ...],
    ) -> tuple[RepostDecision, EvidenceDecision]:
        opportunity = round_number in self.opportunities.get(actor_id, ())
        scores = []
        for candidate in candidates:
            source_id = candidate.source_id
            relevance = self.relevance[source_id]
            novelty = 0.0
            if self.variant != "text":
                distance = root_mean_square_distance(self.readouts[source_id], state)
                novelty = max(0.0, distance - self.neutral_scale) / (distance + self.neutral_scale)
            score = relevance * (1 + self.neural_weight * novelty)
            scores.append((RankedCandidate(source_id, candidate.post.post_id, relevance, novelty, score), candidate.post))
        scores.sort(key=lambda pair: (pair[0].score, pair[0].text_relevance, pair[1].post_id), reverse=True)
        winner = scores[0] if opportunity and scores else None
        decision = RepostDecision(actor_id, 0.0, float(opportunity), winner[1] if winner else None, 0.0 if winner else None)
        evidence = EvidenceDecision(opportunity, winner[0].source_id if winner else None, tuple(row for row, _ in scores))
        return decision, evidence
