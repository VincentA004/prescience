"""Settings and random streams shared by the Twitter runner and offline audit."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from random import Random

from .evidence_ranking import EvidenceRanker
from .belief import BeliefSettings
from .state_engine import DEFAULT_NOISE_SCALE, ActorState, EmotionVector, validate_emotion_vector


@dataclass(frozen=True)
class PrescienceTwitterConfig:
    seed: int
    baseline: EmotionVector
    source_readouts: dict[str, EmotionVector]
    source_assignments: dict[int, str]
    beta: float
    noise_scale: float
    ranking: EvidenceRanker | None = None
    belief: BeliefSettings | None = None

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
        ranking = None
        if "evidence_ranking" in settings:
            rank_settings = settings["evidence_ranking"]
            if not isinstance(rank_settings, dict):
                raise ValueError("prescience.evidence_ranking must be an object")
            question = config.get("forecast", {}).get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Evidence ranking requires a forecast question")
            evidence = {post["source_id"]: post.get("content") for post in initial_posts if "source_id" in post}
            if len(evidence) != len(source_assignments) or any(
                not isinstance(content, str) or not content.strip() for content in evidence.values()
            ):
                raise ValueError("Ranked initial posts need distinct source IDs and text")
            ranking = EvidenceRanker.build(
                rank_settings, seed=settings["seed"], schedule=config.get("activation_schedule"),
                question=question, sources=evidence, readouts=source_readouts,
                settlement_rule=config["forecast"].get("settlement_rule"),
            )
            source_readouts = dict(ranking.readouts)
        belief = None
        if "belief" in settings:
            if "forecast" not in config or ranking is None:
                raise ValueError("Actor belief requires forecast ballots and a fixed-budget evidence ranker")
            belief_config = settings["belief"]
            belief = BeliefSettings.from_config(belief_config, set(source_assignments.values()), ranking.readout_sources)
            if ranking.variant == "text":
                belief = replace(belief, neural_weight=0.0)
        return cls(settings["seed"], baseline, source_readouts, source_assignments, beta, noise_scale, ranking, belief)

    def create_actor_state(self, actor_id: int) -> ActorState:
        return ActorState(
            self.baseline,
            seed=Random(f"prescience-state:{actor_id}:{self.seed}").getrandbits(64),
            noise_scale=self.noise_scale,
        )
