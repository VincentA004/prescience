"""Deterministic event clock and observation ledger for a Prescience world."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Literal

from .round_journal import fingerprint
from .state_engine import EMOTIONS, EmotionVector, validate_emotion_vector

EventKind = Literal["release", "archive_delivery", "intervention", "share", "evidence_reply", "settlement"]
EVENT_PRIORITY = {"release": 0, "archive_delivery": 0, "intervention": 0, "share": 1,
                  "evidence_reply": 1, "settlement": 2}
FORWARDED_EVIDENCE = frozenset({"share", "evidence_reply"})
NEUTRAL_AFFECT = tuple(float(emotion == "neutral") for emotion in EMOTIONS)


def _identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be nonempty text without surrounding whitespace")


def _tick(value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Tick must be an integer at or above {minimum}")


@dataclass(frozen=True, slots=True)
class Evidence:
    id: str
    claim: str
    origin: str
    content: str
    probability_yes: float | None = None
    reference_probability_yes: float | None = None
    available_tick: int = 0
    confidence: float = 1.0
    salience: float = 0.5
    affect: EmotionVector = NEUTRAL_AFFECT

    def __post_init__(self):
        for value, label in ((self.id, "Evidence ID"), (self.claim, "Claim"), (self.origin, "Origin")):
            _identifier(value, label)
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Evidence content must be nonempty text")
        _tick(self.available_tick)
        for value in (self.confidence, self.salience):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Confidence and salience must be between 0 and 1")
        probability = self.probability_yes
        if probability is not None and (type(probability) not in (int, float) or not 0 <= probability <= 1):
            raise ValueError("Probability must be between 0 and 1")
        reference = self.reference_probability_yes
        if reference is not None and (type(reference) not in (int, float) or not 0 <= reference <= 1):
            raise ValueError("Reference probability must be between 0 and 1")
        if reference is not None and probability is None:
            raise ValueError("A reference probability requires a forecast proposal")
        object.__setattr__(self, "affect", validate_emotion_vector(self.affect, "evidence affect"))


@dataclass(frozen=True, slots=True)
class WorldEvent:
    tick: int
    kind: EventKind
    source_id: str | None = None
    audience: tuple[str, ...] = ()
    actor_id: str | None = None
    outcome: int | None = None

    def __post_init__(self):
        _tick(self.tick)
        if self.kind not in EVENT_PRIORITY:
            raise ValueError(f"Unknown world event type {self.kind!r}")
        if isinstance(self.audience, str):
            raise ValueError("Audience must contain actor or group IDs")
        audience = tuple(self.audience)
        for target in audience:
            _identifier(target, "Audience ID")
        object.__setattr__(self, "audience", tuple(sorted(set(audience))))

        if self.kind == "settlement":
            if type(self.outcome) is not int or self.outcome not in (0, 1):
                raise ValueError("Settlement outcome must be 0 or 1")
            if self.source_id is not None or self.actor_id is not None or audience:
                raise ValueError("Settlement has only a tick and a public outcome")
            return
        _identifier(self.source_id, "Evidence ID")
        if self.outcome is not None:
            raise ValueError("Only settlement events may carry an outcome")
        if self.kind in FORWARDED_EVIDENCE:
            _identifier(self.actor_id, "Forwarding actor ID")
        elif self.actor_id is not None:
            raise ValueError("Only forwarded evidence may identify a transmitting actor")

    @property
    def event_id(self) -> str:
        return fingerprint(asdict(self))


@dataclass(frozen=True, slots=True)
class Delivery:
    actor_id: str
    tick: int
    evidence: Evidence
    kind: EventKind
    from_actor: str | None
    event_id: str


@dataclass(frozen=True, slots=True)
class WorldStep:
    tick: int
    events: tuple[WorldEvent, ...]
    observations: dict[str, tuple[Evidence, ...]]
    deliveries: dict[str, tuple[Delivery, ...]]
    outcome: int | None


class WorldRuntime:
    """Route evidence from world events to actor-specific observation histories.

    The world begins before tick zero. Each step commits one tick. Releases and
    interventions arrive before shares, with settlement last. Within each phase,
    a seed and event fingerprint determine order independently of other events.
    A share requires an observation in an earlier tick. Once initialized, callers
    pass only an actor's visible evidence to its decision policy.
    """

    def __init__(self, seed: int, groups: Mapping[str, str], sources: Iterable[Evidence],
                 events: Iterable[WorldEvent] = (), *, followers: Mapping[str, Iterable[str]] | None = None):
        if type(seed) is not int:
            raise ValueError("World seed must be an integer")
        self.seed = seed
        self._seed_epochs: tuple[tuple[int, int], ...] = ()
        groups = dict(groups)
        if not groups:
            raise ValueError("World requires at least one actor")
        for actor, group in groups.items():
            _identifier(actor, "Actor ID")
            _identifier(group, "Group ID")
        if groups.keys() & set(groups.values()):
            raise ValueError("Actor and group IDs must be distinct")
        self.groups = MappingProxyType(dict(sorted(groups.items())))

        followers = {} if followers is None else followers
        if followers.keys() - groups.keys():
            raise ValueError("Follower graph has an unknown actor")
        graph = {}
        for actor in self.groups:
            targets = followers.get(actor, ())
            if isinstance(targets, str):
                raise ValueError("Follower graph must contain actor ID lists")
            targets = set(targets)
            if targets - groups.keys() or actor in targets:
                raise ValueError("Follower graph requires distinct known actors")
            graph[actor] = tuple(sorted(targets))
        self.followers = MappingProxyType(graph)

        catalog = {}
        for source in sources:
            if source.id in catalog:
                raise ValueError(f"Duplicate evidence ID {source.id!r}")
            catalog[source.id] = source
        self.sources = MappingProxyType(dict(sorted(catalog.items())))
        self._tick = -1
        self._outcome = None
        self._has_settlement = False
        self._pending: dict[int, list[WorldEvent]] = {}
        self._timeline: list[WorldEvent] = []
        self._observed: dict[str, dict[str, Delivery]] = {actor: {} for actor in self.groups}
        self._shares: set[tuple[str, str, str]] = set()
        for event in events:
            self.schedule(event)

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def outcome(self) -> int | None:
        return self._outcome

    @property
    def timeline(self) -> tuple[WorldEvent, ...]:
        return tuple(self._timeline)

    @property
    def pending_events(self) -> tuple[WorldEvent, ...]:
        return tuple(event for tick in sorted(self._pending) for event in self._ordered(self._pending[tick]))

    def visible_evidence(self, actor_id: str) -> tuple[Evidence, ...]:
        """Return the first-observed sources in the actor's local order."""
        return tuple(delivery.evidence for delivery in self._observed[actor_id].values())

    def scheduled_arrivals(self, actor_id: str, through_tick: int) -> dict[str, int]:
        """Report committed deliveries, with settlement excluded from the reading horizon."""
        arrivals = {}
        for event in self.pending_events:
            if event.tick > through_tick:
                break
            if event.kind == "settlement":
                return {source: tick for source, tick in arrivals.items() if tick < event.tick}
            if actor_id in self._recipients(event):
                arrivals.setdefault(event.source_id, event.tick)
        return arrivals

    def seed_at(self, tick: int) -> int:
        """Select the latest seed whose branch starts strictly before this tick."""
        for after_tick, seed in reversed(self._seed_epochs):
            if after_tick < tick:
                return seed
        return self.seed

    def fork_future(self, seed: int) -> None:
        if type(seed) is not int:
            raise ValueError("Future seed must be an integer")
        if self.outcome is not None:
            raise ValueError("A settled world has no future to branch")
        self._seed_epochs = tuple(epoch for epoch in self._seed_epochs if epoch[0] < self.tick) + ((self.tick, seed),)

    def _ordered(self, events: Iterable[WorldEvent]) -> list[WorldEvent]:
        return sorted(events, key=lambda event: (
            EVENT_PRIORITY[event.kind], fingerprint([self.seed_at(event.tick), event.event_id]),
        ))

    def _recipients(self, event: WorldEvent) -> tuple[str, ...]:
        if event.kind == "settlement":
            return ()
        if event.kind == "evidence_reply":
            if len(event.audience) != 1 or event.audience[0] not in self.groups or event.audience[0] == event.actor_id:
                raise ValueError("An evidence reply requires exactly one other actor")
            return event.audience
        if event.kind == "archive_delivery":
            if len(event.audience) != 1 or event.audience[0] not in self.groups:
                raise ValueError("An archive delivery requires exactly one known recipient")
            return event.audience
        allowed = self.followers[event.actor_id] if event.kind == "share" else tuple(self.groups)
        if not event.audience:
            return allowed
        unknown = set(event.audience) - self.groups.keys() - set(self.groups.values())
        if unknown:
            raise ValueError(f"Unknown audience IDs: {sorted(unknown)}")
        audience = tuple(actor for actor, group in self.groups.items() if actor in event.audience or group in event.audience)
        if set(audience) - set(allowed):
            raise ValueError("Actors can share only with their followers")
        return audience

    def schedule(self, event: WorldEvent) -> None:
        if event.tick <= self.tick:
            raise ValueError("World events must target a future tick")
        scheduled = self._pending.get(event.tick, ())
        if event in scheduled:
            return
        if event.kind == "settlement":
            if self._has_settlement:
                raise ValueError("A world can have only one settlement event")
            self._has_settlement = True
        else:
            source = self.sources.get(event.source_id)
            if source is None or event.tick < source.available_tick:
                raise ValueError("Evidence must exist and be available by its event tick")
            if event.kind in FORWARDED_EVIDENCE and event.actor_id not in self.groups:
                raise ValueError("Forwarding actor must exist in the world")
            self._recipients(event)
            if event.kind == "share":
                lineage = (event.actor_id, source.claim, source.origin)
                if lineage in self._shares:
                    raise ValueError("An actor can share each source lineage once")
                self._shares.add(lineage)
        self._pending.setdefault(event.tick, []).append(event)

    def step(self) -> WorldStep:
        tick = self.tick + 1
        events = tuple(self._ordered(self._pending.get(tick, ())))
        for event in events:
            if event.kind in FORWARDED_EVIDENCE and event.source_id not in self._observed[event.actor_id]:
                raise ValueError(f"{event.actor_id} cannot share evidence unseen before tick {tick}")

        deliveries = {actor: [] for actor in self.groups}
        observations = {actor: [] for actor in self.groups}
        for event in events:
            if event.kind == "settlement":
                self._outcome = event.outcome
                continue
            source = self.sources[event.source_id]
            event_id = event.event_id
            for actor in self._recipients(event):
                delivery = Delivery(actor, tick, source, event.kind, event.actor_id, event_id)
                deliveries[actor].append(delivery)
                if source.id not in self._observed[actor]:
                    self._observed[actor][source.id] = delivery
                    observations[actor].append(source)

        self._pending.pop(tick, None)
        self._timeline.extend(events)
        self._tick = tick
        return WorldStep(tick, events, {actor: tuple(items) for actor, items in observations.items()},
                         {actor: tuple(items) for actor, items in deliveries.items()}, self.outcome)

    def snapshot(self) -> dict:
        """Return a JSON checkpoint for the runner, including pending hidden events."""
        snapshot = {
            "version": 1, "seed": self.seed, "tick": self.tick,
            "groups": dict(self.groups), "followers": {actor: list(ids) for actor, ids in self.followers.items()},
            "sources": [{**asdict(source), "affect": list(source.affect)} for source in self.sources.values()],
            "events": [{**asdict(event), "audience": list(event.audience)}
                       for event in (*self.timeline, *self.pending_events)],
        }
        if self._seed_epochs:
            snapshot["seed_epochs"] = [{"after_tick": tick, "seed": seed} for tick, seed in self._seed_epochs]
        return snapshot

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "WorldRuntime":
        if snapshot["version"] != 1:
            raise ValueError("Unsupported world checkpoint version")
        last_tick = snapshot["tick"]
        _tick(last_tick, -1)
        runtime = cls(snapshot["seed"], snapshot["groups"], (Evidence(**row) for row in snapshot["sources"]),
                      (WorldEvent(**row) for row in snapshot["events"]), followers=snapshot["followers"])
        epochs = tuple((row["after_tick"], row["seed"]) for row in snapshot.get("seed_epochs", ()))
        if (any(type(tick) is not int or not -1 <= tick <= last_tick or type(seed) is not int for tick, seed in epochs)
                or any(before[0] >= after[0] for before, after in zip(epochs, epochs[1:]))):
            raise ValueError("Invalid future seed epochs in world checkpoint")
        runtime._seed_epochs = epochs
        for tick in sorted(runtime._pending):
            if tick > last_tick:
                break
            # Empty ticks do not change the world's observation ledger.
            runtime._tick = tick - 1
            runtime.step()
        runtime._tick = last_tick
        return runtime

    def branch(self) -> "WorldRuntime":
        return self.from_snapshot(self.snapshot())
