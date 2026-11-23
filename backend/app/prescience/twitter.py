"""Prescience integration with the OASIS Twitter action lifecycle."""

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random

from camel.messages import BaseMessage
from camel.types import OpenAIBackendRole
from oasis import ActionType
from oasis.environment.env import OasisEnv
from oasis.social_agent.agent_environment import SocialEnvironment

from .action_controller import ActionController, ObservedPost
from .state_engine import (
    DEFAULT_NOISE_SCALE,
    ActorState,
    EmotionVector,
    SourceObservation,
    validate_emotion_vector,
)


@dataclass(frozen=True)
class PrescienceTwitterConfig:
    seed: int
    baseline: EmotionVector
    source_readouts: dict[str, EmotionVector]
    source_assignments: dict[int, str]
    beta: float
    noise_scale: float

    @classmethod
    def from_simulation_config(cls, config: dict) -> "PrescienceTwitterConfig":
        settings = config["prescience"]
        if not isinstance(settings, dict) or type(settings.get("seed")) is not int:
            raise ValueError("prescience must be an object with an integer seed")
        if not isinstance(settings.get("baseline"), list):
            raise ValueError("prescience.baseline must be an array of seven scores")
        baseline = validate_emotion_vector(settings["baseline"], "prescience.baseline")
        readouts = settings.get("source_readouts")
        if not isinstance(readouts, dict):
            raise ValueError("prescience.source_readouts must map source IDs to readouts")
        source_readouts = {}
        for source_id, readout in readouts.items():
            if not source_id or not isinstance(readout, list):
                raise ValueError("prescience.source_readouts needs nonempty IDs and array values")
            source_readouts[source_id] = validate_emotion_vector(readout, f"readout for source {source_id!r}")
        beta = settings.get("beta", 1.0)
        noise_scale = settings.get("noise_scale", DEFAULT_NOISE_SCALE)
        if not isinstance(beta, (int, float)) or not math.isfinite(beta):
            raise ValueError("prescience.beta must be finite")
        if (
            not isinstance(noise_scale, (int, float))
            or not math.isfinite(noise_scale)
            or noise_scale < 0.0
        ):
            raise ValueError("prescience.noise_scale must be finite and nonnegative")

        initial_posts = config.get("event_config", {}).get("initial_posts", [])
        posts_per_actor = Counter(post.get("poster_agent_id", 0) for post in initial_posts)
        source_assignments = {}
        for post in initial_posts:
            if "source_id" not in post:
                continue
            actor_id = post.get("poster_agent_id", 0)
            source_id = post["source_id"]
            if not isinstance(source_id, str) or not source_id or source_id not in source_readouts:
                raise ValueError(f"Initial post for actor {actor_id} needs a known source_id")
            if type(actor_id) is not int or actor_id < 0 or posts_per_actor[actor_id] != 1:
                raise ValueError(f"Source {source_id!r} needs an actor with exactly one initial post")
            source_assignments[actor_id] = source_id
        return cls(settings["seed"], baseline, source_readouts, source_assignments, beta, noise_scale)


@dataclass
class _Actor:
    state: ActorState
    controller: ActionController
    observed_posts: dict[int, ObservedPost] = field(default_factory=dict)
    reposted_targets: set[int] = field(default_factory=set)
    initial_sources: list[SourceObservation] = field(default_factory=list)


class _FeedSnapshot(SocialEnvironment):
    """Render the same feed that the controller observed during this activation."""

    def __init__(self, action, posts):
        super().__init__(action)
        self._posts = posts

    async def get_posts_env(self) -> str:
        if not self._posts:
            return "After refreshing, there are no existing posts."
        return self.posts_env_template.substitute(posts=json.dumps(self._posts, indent=4))


class PrescienceTwitterEnv(OasisEnv):
    """Keep OASIS recommendation, dispatch, memory, and clock behavior."""

    def __init__(self, *, settings: PrescienceTwitterConfig, trace_path: Path, **env_args):
        super().__init__(**env_args)
        self._settings = settings
        self._trace_path = trace_path
        self._trace_path.write_text("", encoding="utf-8")
        self._round_number = None
        self._activation_errors: list[Exception] = []
        self._source_posts: dict[int, str] = {}
        self._actors = {
            actor_id: _Actor(
                ActorState(
                    settings.baseline,
                    seed=Random(f"prescience-state:{actor_id}:{settings.seed}").getrandbits(64),
                    noise_scale=settings.noise_scale,
                ),
                ActionController(actor_id, settings.baseline, seed=settings.seed, beta=settings.beta),
            )
            for actor_id, _ in self.agent_graph.get_agents()
        }

    def _trace(self, event: str, actor_id: int, **record) -> None:
        entry = {"event": event, "actor_id": actor_id, "round_number": self._round_number, **record}
        with self._trace_path.open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(entry, allow_nan=False) + "\n")

    def record_initial_sources(self) -> None:
        """Bind source IDs to posts published by the existing initial-post step."""
        for actor_id, source_id in self._settings.source_assignments.items():
            rows = self.platform.db.execute(
                "SELECT post_id FROM post WHERE user_id = ? AND original_post_id IS NULL",
                (actor_id,),
            ).fetchall()
            if len(rows) != 1:
                raise RuntimeError(f"Initial post for actor {actor_id} and source {source_id!r} missing")
            post_id = rows[0][0]
            self._source_posts[post_id] = source_id
            actor = self._actors[actor_id]
            actor.observed_posts[post_id] = ObservedPost(post_id, actor_id)
            actor.initial_sources.append((source_id, self._settings.source_readouts[source_id]))
            self._trace("initial_observation", actor_id, post_id=post_id, source_id=source_id)

    def _observe(self, actor: _Actor, post_ids: list[int]) -> list[SourceObservation]:
        if not post_ids:
            return []
        placeholders = ", ".join("?" for _ in post_ids)
        rows = self.platform.db.execute(
            f"""SELECT post.post_id, post.user_id, post.original_post_id,
                       post.quote_content IS NULL, parent.original_post_id
                FROM post LEFT JOIN post AS parent ON parent.post_id = post.original_post_id
                WHERE post.post_id IN ({placeholders})""",
            post_ids,
        ).fetchall()
        metadata = {row[0]: row[1:] for row in rows}
        sources = []
        for post_id in post_ids:
            author_id, original_id, no_quote, parent_original_id = metadata[post_id]
            actor.observed_posts[post_id] = ObservedPost(
                post_id, author_id, original_id if no_quote else None
            )
            # OASIS flattens reposts and quotes. A repost of a quote can carry
            # the source article through the quote's original post.
            source_id = (
                self._source_posts.get(post_id)
                or self._source_posts.get(original_id)
                or self._source_posts.get(parent_original_id)
            )
            if source_id is not None:
                sources.append((source_id, self._settings.source_readouts[source_id]))
        return sources

    async def step(self, actions, *, round_number: int | None = None) -> None:
        self._round_number = round_number
        self._activation_errors.clear()
        try:
            await super().step(actions)
            if self._activation_errors:
                raise self._activation_errors[0]
        finally:
            self._round_number = None

    async def _perform_llm_action(self, agent):
        try:
            return await self._activate_actor(agent)
        except Exception as error:
            # Let the other actions in OASIS's gather finish before closing
            # the platform. The enclosing step will still fail the run.
            self._activation_errors.append(error)
            self._trace("error", agent.social_agent_id, error=str(error))

    async def _activate_actor(self, agent):
        if self._round_number is None:
            raise RuntimeError("Prescience activations require a simulation round number")
        actor_id = agent.social_agent_id
        actor = self._actors[actor_id]
        feed = await agent.env.action.refresh()
        if not feed["success"] and "error" in feed:
            raise RuntimeError(f"OASIS feed refresh failed for actor {actor_id}: {feed['error']}")
        posts = feed["posts"] if feed["success"] else []
        post_ids = [post["post_id"] for post in posts]
        feed_sources = self._observe(actor, post_ids)
        self._trace(
            "feed_observation", actor_id, post_ids=post_ids,
            source_ids=[source_id for source_id, _ in feed_sources],
        )
        update = actor.state.activate(self._round_number, actor.initial_sources + feed_sources)
        actor.initial_sources.clear()
        decision = actor.controller.decide(
            update.state_after,
            observed_posts=actor.observed_posts.values(),
            reposted_target_ids=actor.reposted_targets,
        )
        self._trace("decision", actor_id, state=asdict(update), repost=asdict(decision))

        original_env = agent.env
        agent.env = _FeedSnapshot(original_env.action, posts)
        try:
            if not decision.should_repost:
                result = await super()._perform_llm_action(agent)
                self._trace("result", actor_id, action="llm_fallback")
                return result

            target = decision.target
            if (
                decision.actor_id != actor_id
                or target is None
                or actor.observed_posts.get(target.post_id) != target
                or target.author_id == actor_id
                or target.native_target_id in actor.reposted_targets
            ):
                raise RuntimeError(f"Invalid native repost target for actor {actor_id}")

            # The native OASIS action records the action and result in memory.
            # Also save the feed that would normally be sent to the LLM.
            agent.update_memory(
                BaseMessage.make_user_message(role_name="User", content=await agent.env.get_posts_env()),
                role=OpenAIBackendRole.USER,
            )
            result = await agent.perform_action_by_data(ActionType.REPOST, post_id=target.post_id)
            if result["success"]:
                actor.reposted_targets.add(target.native_target_id)
            self._trace("result", actor_id, action="repost", post_id=target.post_id, result=result)
            return result
        finally:
            agent.env = original_env
