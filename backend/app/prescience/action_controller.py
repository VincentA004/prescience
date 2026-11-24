"""Decide whether a Prescience actor should natively repost an observed post."""

import math
from collections.abc import Iterable, Set
from dataclasses import dataclass
from random import Random

from .state_engine import EMOTIONS, validate_emotion_vector

BASE_REPOST_PROBABILITY = 0.20
_BASE_LOGIT = math.log(BASE_REPOST_PROBABILITY / (1.0 - BASE_REPOST_PROBABILITY))
_ACTIVATION_INDICES = tuple(EMOTIONS.index(name) for name in ("fear", "anger", "amusement"))


def repost_probability(activation: float, beta: float) -> float:
    logit = _BASE_LOGIT + beta * activation
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    odds = math.exp(logit)
    return odds / (1.0 + odds)


@dataclass(frozen=True, slots=True)
class ObservedPost:
    """An observed OASIS post, with the root ID supplied for native reposts.

    Original posts and quote posts use their own post IDs as native targets.
    """

    post_id: int
    author_id: int
    native_repost_of: int | None = None

    @property
    def native_target_id(self) -> int:
        if self.native_repost_of is None:
            return self.post_id
        return self.native_repost_of


@dataclass(frozen=True, slots=True)
class RepostDecision:
    actor_id: int
    activation: float
    probability: float
    target: ObservedPost | None
    draw: float | None

    @property
    def should_repost(self) -> bool:
        return self.draw is not None and self.draw < self.probability


class ActionController:
    """Evaluate the native repost gate for one actor over a single run."""

    def __init__(
        self,
        actor_id: int,
        baseline: Iterable[float],
        *,
        seed: int,
        beta: float = 1.0,
    ) -> None:
        if not math.isfinite(beta):
            raise ValueError("beta must be finite")
        self._actor_id = actor_id
        self._baseline = validate_emotion_vector(baseline, "baseline")
        self._beta = beta
        self._rng = Random(f"prescience-repost:{actor_id}:{seed}")

    def decide(
        self,
        state: Iterable[float],
        *,
        observed_posts: Iterable[ObservedPost],
        reposted_target_ids: Set[int],
    ) -> RepostDecision:
        """Use this actor's observation history and successful native reposts.

        OASIS assigns increasing post IDs, so the largest eligible ID is the
        newest. Supply root IDs for successful native reposts. A winning draw
        gives the runner the observed post ID to submit to OASIS.
        """
        state = validate_emotion_vector(state, "actor state")
        deviations = (state[index] - self._baseline[index] for index in _ACTIVATION_INDICES)
        activation = sum(deviations) / len(_ACTIVATION_INDICES)
        probability = repost_probability(activation, self._beta)

        target = max(
            (
                post
                for post in observed_posts
                if post.author_id != self._actor_id
                and post.native_target_id not in reposted_target_ids
            ),
            key=lambda post: post.post_id,
            default=None,
        )
        draw = self._rng.random() if target is not None else None
        return RepostDecision(self._actor_id, activation, probability, target, draw)
