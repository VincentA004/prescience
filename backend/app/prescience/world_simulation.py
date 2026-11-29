"""Run persistent actor brains against a branchable world and its social platform."""

import asyncio
from copy import deepcopy
from dataclasses import asdict
from statistics import fmean

from .actor_brain import ActorBrain, BrainProfile, Observation
from .actor_revision import RevisionForecaster
from .bank_world import BankWorld
from .information_forecast import InformationForecaster
from .round_journal import fingerprint
from .state_engine import EMOTIONS
from .world import Evidence, WorldEvent, WorldRuntime
from .world_attention import MediaAttention
from .world_forecast import WorldForecaster

PUBLISHER = "world-publisher"
OPERATOR = "world-operator"


class WorldSimulation:
    """The world authorizes delivery, the platform receipts record it, and actors decide what to attend."""

    @classmethod
    def from_scenario(cls, scenario: dict) -> "WorldSimulation":
        if scenario["version"] != 1:
            raise ValueError("Unsupported world scenario version")
        if {PUBLISHER, OPERATOR} & scenario["actors"].keys():
            raise ValueError("The scenario uses reserved actor IDs")
        if scenario.get("bank") is not None and any(row["kind"] == "settlement" for row in scenario["events"]):
            raise ValueError("Bank outcomes are set by the withdrawal ledger")
        world = WorldRuntime(
            seed=scenario["seed"], groups={key: row["group"] for key, row in scenario["actors"].items()},
            sources=[Evidence(**row) for row in scenario["evidence"]],
            events=[WorldEvent(**row) for row in scenario["events"]], followers=scenario["followers"],
        )
        brains = {key: ActorBrain(BrainProfile(actor_id=key, **row["profile"]), row["prior_yes"])
                  for key, row in scenario["actors"].items()}
        return cls(scenario, world, brains)

    def __init__(self, scenario, world, brains):
        self.scenario = deepcopy(scenario)
        self.world = world
        self.brains = brains
        self.starting_probability = self.probability_yes
        budgets = {key: row.get("share_budget", 1) for key, row in scenario["actors"].items()}
        if any(type(value) is not int or value < 0 for value in budgets.values()):
            raise ValueError("Share budgets must be nonnegative integers")
        self.budgets = budgets
        self.known_posts = {key: {} for key in brains}
        self.platform_operations = []
        self.last_forecast = self.starting_probability
        self.forecast_tick = world.tick
        self._in_progress = False
        self._failed = False
        settings = self.scenario.get("event_forecast")
        self.forecaster = WorldForecaster.from_config(settings, world, scenario["forecast"]) if settings is not None else None
        revisions = self.scenario.get("revision_forecast")
        if revisions is not None:
            if self.forecaster is not None:
                raise ValueError("A world uses one event forecasting model")
            self.forecaster = RevisionForecaster.from_config(revisions, world)
        information = self.scenario.get("information_forecast")
        if information is not None:
            if self.forecaster is not None:
                raise ValueError("A world uses one event forecasting model")
            self.forecaster = InformationForecaster.from_config(information, world, scenario["forecast"])
            self.set_attention_policy(information["attention_policy"])
            if "sharing_policy" in information:
                self.set_sharing_policy(information["sharing_policy"])
            self.starting_probability = self.last_forecast = self.forecaster.prior_probability
        prioritize_novel = settings.get("prioritize_novel_evidence", False) if settings is not None else False
        if type(prioritize_novel) is not bool:
            raise ValueError("Novel evidence priority must be a boolean")
        self.priority_sources = None
        if prioritize_novel:
            self.priority_sources = frozenset(
                source_id for source_id, group in self.forecaster.source_groups.items()
                if group not in self.forecaster.covered_groups and world.sources[source_id].confidence
                and world.sources[source_id].probability_yes is not None
                and world.sources[source_id].probability_yes != world.sources[source_id].reference_probability_yes
            )
        attention = self.scenario.get("media_attention")
        self.media_attention = MediaAttention(attention, world.sources, world.groups) if attention is not None else None
        bank = self.scenario.get("bank")
        self.bank = BankWorld(bank, world) if bank is not None else None

    @property
    def probability_yes(self):
        return fmean(brain.probability_yes for brain in self.brains.values())

    def _event_forecast_fields(self):
        if self.forecaster is None:
            return {}
        forecast = self.forecaster.forecast(
            self.world, self.brains, starting_probability=self.starting_probability, forecast_tick=self.forecast_tick,
        )
        return {"population_probability_yes": self.probability_yes, "event_forecast": forecast}

    @property
    def platform_actors(self):
        return (*sorted(self.brains), PUBLISHER, OPERATOR)

    def intervene(self, source_id: str, audience: tuple[str, ...], tick: int):
        self._require_checkpoint_boundary()
        event = WorldEvent(tick=tick, kind="intervention", source_id=source_id, audience=audience)
        self.world.schedule(event)
        return event

    def fork_future(self, seed: int) -> None:
        self._require_checkpoint_boundary()
        self.world.fork_future(seed)

    def set_attention_policy(self, policy: str) -> None:
        self._require_checkpoint_boundary()
        if not isinstance(self.forecaster, InformationForecaster) or policy not in ("engagement", "information_gain"):
            raise ValueError("Attention policy needs a joint release forecaster and a supported policy")
        self.scenario["information_forecast"]["attention_policy"] = policy

    def set_sharing_policy(self, policy: str) -> None:
        self._require_checkpoint_boundary()
        if not isinstance(self.forecaster, InformationForecaster) or policy not in ("engagement", "information_gain"):
            raise ValueError("Sharing policy needs a joint release forecaster and a supported policy")
        self.scenario["information_forecast"]["sharing_policy"] = policy

    def apply_future_intervention(self, intervention, through):
        if isinstance(intervention, dict) and intervention.keys() == {"attention_policy"}:
            self.set_attention_policy(intervention["attention_policy"])
            return dict(intervention)
        if isinstance(intervention, dict) and intervention.keys() == {"sharing_policy"}:
            self.set_sharing_policy(intervention["sharing_policy"])
            return dict(intervention)
        if (not isinstance(intervention, dict) or intervention.keys() != {"source_id", "audience", "tick"}
                or not isinstance(intervention["audience"], list) or type(intervention["tick"]) is not int
                or not self.world.tick < intervention["tick"] <= through):
            raise ValueError("A future intervention requires a source, audience, and tick inside the horizon")
        event = self.intervene(intervention["source_id"], tuple(intervention["audience"]), intervention["tick"])
        return {"source_id": event.source_id, "audience": list(event.audience), "tick": event.tick,
                "event_id": event.event_id}

    def snapshot(self):
        self._require_checkpoint_boundary()
        state = {
            "version": 1, "scenario": deepcopy(self.scenario), "world": self.world.snapshot(),
            "brains": {actor: brain.snapshot() for actor, brain in sorted(self.brains.items())},
            "starting_probability": self.starting_probability, "last_forecast": self.last_forecast,
            "forecast_tick": self.forecast_tick, "budgets": self.budgets.copy(),
            "known_posts": {actor: posts.copy() for actor, posts in sorted(self.known_posts.items())},
            "platform_operations": deepcopy(self.platform_operations),
        }
        if self.bank is not None:
            state["bank"] = self.bank.snapshot()
        return state

    @classmethod
    def from_snapshot(cls, snapshot):
        if snapshot["version"] != 1:
            raise ValueError("Unsupported world checkpoint version")
        world = WorldRuntime.from_snapshot(snapshot["world"])
        brains = {key: ActorBrain.from_snapshot(value) for key, value in snapshot["brains"].items()}
        simulation = cls(snapshot["scenario"], world, brains)
        simulation.starting_probability = snapshot["starting_probability"]
        simulation.last_forecast = snapshot["last_forecast"]
        simulation.forecast_tick = snapshot["forecast_tick"]
        simulation.budgets = dict(snapshot["budgets"])
        simulation.known_posts = {actor: posts.copy() for actor, posts in snapshot["known_posts"].items()}
        simulation.platform_operations = deepcopy(snapshot["platform_operations"])
        if simulation.bank is not None:
            simulation.bank.restore(snapshot["bank"])
        return simulation

    async def replay_platform(self, platform):
        """Restore the historical platform receipts into a clean database before continuing."""
        for operation in self.platform_operations:
            await self._platform_operation(operation, platform, verify=True)

    async def _platform_operation(self, operation, platform, *, verify=False):
        method, actor, tick = operation["method"], operation["actor_id"], operation["tick"]
        if method == "publish":
            if platform is not None:
                await platform.publish(actor, operation["message"], operation["text"], tick=tick)
            return None
        if method == "repost":
            if platform is not None:
                await platform.repost(actor, operation["message"], operation["target"], tick=tick)
            return None
        if method != "refresh":
            raise ValueError("Unsupported social platform operation")
        allowed = operation["allowed"]
        receipt = list(await platform.refresh(actor, allowed, tick=tick)) if platform is not None else list(allowed)
        if len(set(receipt)) != len(receipt) or set(receipt) != set(allowed):
            raise ValueError(f"Unexpected evidence receipt for actor {actor} at tick {tick}")
        if verify and set(receipt) != set(operation["seen"]):
            raise ValueError(f"Restored receipts differ for actor {actor} at tick {tick}")
        return receipt

    async def _deliver(self, step, platform):
        catalog = {row["id"]: row for row in self.scenario["evidence"]}
        for event in step.events:
            if event.source_id is None:
                continue
            common = {"tick": step.tick, "message": event.event_id}
            if event.kind == "share":
                target = self.known_posts[event.actor_id].get(event.source_id)
                if target is None:
                    raise ValueError("A native share requires a previously observed publication")
                operation = {**common, "method": "repost", "actor_id": event.actor_id, "target": target}
            else:
                author = OPERATOR if event.kind == "intervention" else PUBLISHER
                operation = {**common, "method": "publish", "actor_id": author,
                             "text": catalog[event.source_id]["content"]}
            await self._platform_operation(operation, platform)
            self.platform_operations.append(operation)

        observations = {}
        for actor, deliveries in sorted(step.deliveries.items()):
            by_message = {delivery.event_id: delivery for delivery in deliveries}
            operation = {"method": "refresh", "tick": step.tick, "actor_id": actor,
                         "allowed": list(by_message)}
            seen = await self._platform_operation(operation, platform)
            self.platform_operations.append({**operation, "seen": seen})
            observations[actor] = []
            # Use world event order after verifying the platform's receipt set.
            for message, delivery in by_message.items():
                self.known_posts[actor].setdefault(delivery.evidence.id, message)
                via = delivery.from_actor if delivery.kind == "share" else None
                source = delivery.evidence
                if self.media_attention is not None:
                    source = self.media_attention.deliver(actor, source)
                observations[actor].append(Observation(source, via=via))
        return observations

    def _require_checkpoint_boundary(self):
        if self._in_progress or self._failed:
            raise RuntimeError("The world needs a committed tick boundary. Restore the last checkpoint after failure.")

    async def step(self, platform=None, choose=None) -> dict:
        self._require_checkpoint_boundary()
        if self.world.outcome is not None:
            raise ValueError("This world has settled")
        self._in_progress = True
        try:
            return await self._advance(platform, choose)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._in_progress = False

    async def _advance(self, platform, choose) -> dict:
        step = self.world.step()
        observed = await self._deliver(step, platform)
        reports = {}
        actions = []
        bank = {}
        if step.outcome is None:
            offers = {}
            information = self.scenario.get("information_forecast")
            gain_sharing = information is not None and information.get("sharing_policy") == "information_gain"
            gain_actor = (self.forecaster.actor if information is not None
                          and information["attention_policy"] == "information_gain" else None)
            for actor, brain in sorted(self.brains.items()):
                reports[actor] = brain.advance(
                    step.tick, observed.get(actor, ()), priority_sources=self.priority_sources,
                    information_gain=self.forecaster.gain_bits if actor == gain_actor else None,
                )
                if self.media_attention is not None:
                    for row in reports[actor]["attention"]:
                        explanation = self.media_attention.explain(actor, self.world.sources[row["source_id"]])
                        if explanation is not None:
                            row["media_attention"] = explanation
                if gain_sharing:
                    reports[actor]["local_forecast"] = self.forecaster.actor_forecast(brain, step.tick)
            share_scores = {}
            for actor, brain in sorted(self.brains.items()):
                followers = self.world.followers[actor]
                if not self.budgets[actor] or not followers:
                    continue
                if gain_sharing:
                    source_id, scores = self._information_offer(brain, followers)
                    if source_id is not None:
                        share_scores[actor] = scores
                else:
                    source_id = brain.suggest_share(priority_sources=self.priority_sources)
                if source_id is not None:
                    offers[actor] = source_id
            actions = await self._decide(step.tick, offers, choose, share_scores, reports)
            if self.bank is not None:
                beliefs = {actor: brain.probability_yes for actor, brain in self.brains.items()}
                bank["bank"] = self.bank.advance(step.tick, beliefs)
            self.forecast_tick = step.tick
        forecasts = self._event_forecast_fields()
        if step.outcome is None:
            self.last_forecast = forecasts["event_forecast"]["probability_yes"] if forecasts else self.probability_yes
        return {
            "tick": step.tick, "events": [asdict(event) | {"id": event.event_id} for event in step.events],
            "actors": reports, "actions": actions, "probability_yes": self.last_forecast,
            "outcome": step.outcome, **forecasts, **bank,
        }

    def _information_offer(self, brain, followers):
        # Model read receipts for the sender's own evidence as visible to that sender.
        # Score every candidate after all actors have read for this tick.
        known_to_sender = set(brain.attended_sources())
        receipt_sets = {peer: known_to_sender.intersection(self.brains[peer].attended_sources()) for peer in followers}
        scores = {}

        def audience_gain(source_id):
            by_peer = {peer: self.forecaster.gain_bits(source_id, known) for peer, known in receipt_sets.items()}
            scores[source_id] = {"expected_information_gain_bits": fmean(by_peer.values()),
                                 "recipient_information_gain_bits": by_peer}
            return scores[source_id]["expected_information_gain_bits"]

        selected = brain.suggest_share(information_gain=audience_gain)
        return selected, scores.get(selected)

    async def _decide(self, tick, offers, choose, share_scores, reports):
        catalog = {row["id"]: row for row in self.scenario["evidence"]}
        if choose is None:
            choices = [{"action": "share", "policy": "information_gain" if actor in share_scores else "actor_state"}
                       for actor in offers]
        else:
            contexts = [{
                "actor_id": actor, "tick": tick, "question": self.scenario["forecast"]["question"],
                "role": self.scenario["actors"][actor].get("role"), "remaining_share_budget": self.budgets[actor],
                "probability_yes": (reports[actor]["local_forecast"]["probability_after"] if actor in share_scores
                                    else self.brains[actor].probability_yes),
                "affect": dict(zip(EMOTIONS, self.brains[actor].affect, strict=True)),
                "offered_source": {"id": source, "content": catalog[source]["content"]},
            } for actor, source in offers.items()]
            responses = await asyncio.gather(*(choose(context) for context in contexts))
            choices = [{**response, "context_sha256": fingerprint(context)}
                       for context, response in zip(contexts, responses, strict=True)]
        if any(choice.get("action") not in ("share", "wait") for choice in choices):
            raise ValueError("Actor policy must choose between sharing its offered item and waiting")
        results = []
        for (actor, source), choice in zip(offers.items(), choices, strict=True):
            if choice["action"] == "share":
                self.world.schedule(WorldEvent(tick=tick + 1, kind="share", actor_id=actor, source_id=source))
                self.brains[actor].record_share(source)
                self.budgets[actor] -= 1
            results.append({**choice, "actor_id": actor, "offered_source": source, **share_scores.get(actor, {})})
        return results

    def report(self):
        self._require_checkpoint_boundary()
        result = {
            "scenario_sha256": fingerprint(self.scenario), "forecast": deepcopy(self.scenario["forecast"]),
            "through_tick": self.world.tick, "forecast_tick": self.forecast_tick,
            "starting_probability_yes": self.starting_probability, "probability_yes": self.last_forecast,
            "world_outcome": self.world.outcome,
            "actors": {key: brain.snapshot() for key, brain in sorted(self.brains.items())},
            **self._event_forecast_fields(),
        }
        if (self.scenario.get("information_forecast") or {}).get("sharing_policy") == "information_gain":
            result["actor_forecasts"] = {actor: self.forecaster.actor_forecast(brain, self.forecast_tick)
                                         for actor, brain in sorted(self.brains.items())}
        if self.bank is not None:
            result["bank"] = self.bank.report()
        return result
