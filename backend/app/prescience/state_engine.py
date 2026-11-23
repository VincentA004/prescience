"""Actor-local emotion state for Prescience simulations."""

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from random import Random

EMOTIONS = (
    "amusement",
    "anger",
    "contentment",
    "fear",
    "neutral",
    "sadness",
    "surprise",
)
HALF_LIFE_ROUNDS = 2
UPDATE_GAIN = 0.25
DEFAULT_NOISE_SCALE = 0.05

EmotionVector = tuple[float, ...]
SourceObservation = tuple[str, Iterable[float]]


@dataclass(frozen=True, slots=True)
class StateUpdate:
    """The observations and arithmetic for one actor activation."""

    round_number: int
    elapsed_rounds: int
    observed_source_ids: tuple[str, ...]
    applied_source_id: str | None
    source_input: EmotionVector | None
    state_before: EmotionVector
    decayed_state: EmotionVector
    state_after: EmotionVector


def validate_emotion_vector(values: Iterable[float], name: str) -> EmotionVector:
    """Return seven bounded scores in EMOTIONS order."""
    vector = tuple(float(value) for value in values)
    if len(vector) != len(EMOTIONS) or not all(0.0 <= value <= 1.0 for value in vector):
        raise ValueError(f"{name} must contain seven finite scores between 0 and 1")
    return vector


class ActorState:
    """Keep one actor's state and observed sources for a single run.

    The baseline is the mean readout of development neutral texts, in EMOTIONS
    order. Callers supply a seed for each actor and pass sources in observation
    order, with the same ID for every copy of a source.
    """

    def __init__(
        self,
        baseline: Iterable[float],
        *,
        seed: int,
        noise_scale: float = DEFAULT_NOISE_SCALE,
    ) -> None:
        self._baseline = validate_emotion_vector(baseline, "baseline")
        if not math.isfinite(noise_scale) or noise_scale < 0.0:
            raise ValueError("noise_scale must be finite and nonnegative")

        rng = Random(seed)
        self._offset = tuple(rng.gauss(0.0, noise_scale) for _ in EMOTIONS)
        self._state = self._baseline
        self._last_round = 0
        self._seen_source_ids: set[str] = set()
        self._pending_sources: deque[tuple[str, EmotionVector]] = deque()

    @property
    def state(self) -> EmotionVector:
        return self._state

    def activate(
        self,
        round_number: int,
        observations: Iterable[SourceObservation] = (),
    ) -> StateUpdate:
        """Queue first sightings, decay by elapsed rounds, and use one queued source.

        Rounds start at zero and may repeat. Initial observations can be passed
        ahead of the first feed observations on the first activation.
        """
        if type(round_number) is not int or round_number < self._last_round:
            raise ValueError("round_number must be an integer at or after the last round")

        observed_source_ids = []
        new_sources: dict[str, EmotionVector] = {}
        for source_id, readout in observations:
            if not isinstance(source_id, str) or not source_id:
                raise ValueError("source_id must be a nonempty string")
            observed_source_ids.append(source_id)
            if source_id not in self._seen_source_ids and source_id not in new_sources:
                new_sources[source_id] = validate_emotion_vector(readout, "source readout")

        elapsed_rounds = round_number - self._last_round
        state_before = self._state
        decayed_state = state_before
        if elapsed_rounds:
            decay = 2.0 ** (-elapsed_rounds / HALF_LIFE_ROUNDS)
            decayed_state = tuple(
                baseline + decay * (value - baseline)
                for value, baseline in zip(state_before, self._baseline, strict=True)
            )

        self._seen_source_ids.update(new_sources)
        self._pending_sources.extend(new_sources.items())

        applied_source_id = None
        source_input = None
        state_after = decayed_state
        if self._pending_sources:
            applied_source_id, readout = self._pending_sources.popleft()
            source_input = tuple(
                min(1.0, max(0.0, score + offset))
                for score, offset in zip(readout, self._offset, strict=True)
            )
            state_after = tuple(
                (1.0 - UPDATE_GAIN) * value + UPDATE_GAIN * score
                for value, score in zip(decayed_state, source_input, strict=True)
            )

        self._state = state_after
        self._last_round = round_number
        return StateUpdate(
            round_number=round_number,
            elapsed_rounds=elapsed_rounds,
            observed_source_ids=tuple(observed_source_ids),
            applied_source_id=applied_source_id,
            source_input=source_input,
            state_before=state_before,
            decayed_state=decayed_state,
            state_after=state_after,
        )
