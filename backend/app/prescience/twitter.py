"""Prescience integration with the OASIS Twitter action lifecycle."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from camel.messages import BaseMessage
from camel.types import OpenAIBackendRole
from oasis import ActionType
from oasis.environment.env import OasisEnv
from oasis.social_agent.agent_environment import SocialEnvironment

from .action_controller import ActionController, ObservedPost
from .belief import beliefs_from_ballots
from .evidence_ranking import eligible_evidence
from .round_journal import JOURNAL_DIR, RoundJournal
from .state_engine import ActorState, SourceObservation
from .twitter_config import PrescienceTwitterConfig


@dataclass
class _Actor:
    state: ActorState
    controller: ActionController | None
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
        self._beliefs = {}
        self._journal = None
        self._round_events: list[dict] = []
        self._actors = {
            actor_id: _Actor(
                settings.create_actor_state(actor_id),
                (ActionController(actor_id, settings.baseline, seed=settings.seed, beta=settings.beta)
                 if settings.ranking is None else None),
            )
            for actor_id, _ in self.agent_graph.get_agents()
        }

    def _trace(self, event: str, actor_id: int, **record) -> None:
        entry = {"event": event, "actor_id": actor_id, "round_number": self._round_number, **record}
        if self._journal is not None and self._round_number is not None:
            self._round_events.append(entry)
        with self._trace_path.open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(entry, allow_nan=False) + "\n")

    def start_beliefs(self, phase: dict) -> None:
        self._beliefs = beliefs_from_ballots(self._settings.belief, phase)
        if self._beliefs.keys() != self._actors.keys():
            raise ValueError("Belief checkpoints require one starting ballot for each actor")
        self._journal = RoundJournal(self._trace_path.parent / JOURNAL_DIR, self._belief_checkpoint())

    def _belief_checkpoint(self) -> dict:
        return {str(actor): state for actor, state in self.forecast_snapshots().items()}

    def forecast_snapshots(self) -> dict[int, dict]:
        return {actor: belief.snapshot() for actor, belief in sorted(self._beliefs.items())}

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
        self._round_events.clear()
        try:
            await super().step(actions)
            if self._activation_errors:
                raise self._activation_errors[0]
            if self._journal is not None and round_number is not None:
                self._journal.append(round_number, self._round_events, self._belief_checkpoint())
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
        belief_trace = {}
        if actor_id in self._beliefs:
            belief_trace["belief"] = self._beliefs[actor_id].observe(update.observed_source_ids)
        ranking = self._settings.ranking
        if ranking is None:
            decision = actor.controller.decide(
                update.state_after,
                observed_posts=actor.observed_posts.values(),
                reposted_target_ids=actor.reposted_targets,
            )
            self._trace("decision", actor_id, state=asdict(update), repost=asdict(decision))
        else:
            quoted_targets = frozenset()
            if ranking.forecast_scores is not None:
                quoted_targets = {post_id for (post_id,) in self.platform.db.execute(
                    "SELECT original_post_id FROM post WHERE user_id = ? AND quote_content IS NOT NULL",
                    (actor_id,),
                )}
            candidates = eligible_evidence(
                actor_id, actor.observed_posts.values(), self._source_posts,
                self._settings.source_assignments.get(actor_id), actor.reposted_targets, quoted_targets=quoted_targets,
            )
            decision, evidence = ranking.decide(actor_id, self._round_number, update.decayed_state, candidates)
            if belief_trace:
                belief_trace["fork_candidates"] = [asdict(candidate) for candidate in candidates]
            self._trace("decision", actor_id, state=asdict(update), repost=asdict(decision), evidence=asdict(evidence),
                        **belief_trace)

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
