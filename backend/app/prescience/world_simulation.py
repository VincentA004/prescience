"""Run persistent actor brains against a branchable world and its social platform."""

import asyncio
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from statistics import fmean

from .actor_brain import ActorBrain, BrainProfile, Observation
from .actor_revision import RevisionForecaster
from .bank_world import BankWorld
from .information_forecast import InformationForecaster
from .kalshi_benchmark import utc_time
from .persona import attention_slots, future_traits, seeded_rng
from .round_journal import fingerprint
from .state_engine import EMOTIONS
from .world import Evidence, WorldEvent, WorldRuntime
from .world_attention import MediaAttention
from .world_forecast import WorldForecaster

PUBLISHER = "world-publisher"
OPERATOR = "world-operator"
SEARCH_POLICIES = frozenset({"push_only", "random_search", "information_gain", "coordinated_gain"})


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
        self.personas = self.scenario.get("persona_layer")
        if self.personas is not None:
            self._initialize_personas()
        self.archive = self.scenario.get("investigation")
        if self.archive is not None:
            self._validate_investigation()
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
        population = self.probability_yes
        if self.personas is not None:
            population = fmean(self.forecaster.estimate(brain.attended_sources(through_tick=self.forecast_tick),
                                                       shift=self.persona_shifts[actor])
                               for actor, brain in self.brains.items())
        return {"population_probability_yes": population, "event_forecast": forecast}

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

    def _initialize_personas(self):
        if (not isinstance(self.forecaster, InformationForecaster)
                or not isinstance(self.personas, dict) or self.personas.keys() != {"briefing_at", "use_priors"}
                or type(self.personas["use_priors"]) is not bool):
            raise ValueError("Persona layers need a joint release forecast, briefing time and prior mode")
        self.persona_briefing = utc_time(self.personas["briefing_at"])
        self.persona_shifts = {}
        for actor, brain in self.brains.items():
            persona = self.scenario["actors"][actor]["persona"]
            delay = persona.get("repost_delay", 1)
            if (type(delay) is not int or delay < 1 or type(persona["shift_start"]) is not int
                    or not 0 <= persona["shift_start"] < 24 or not 0 <= persona["sharing_probability"] <= 1
                    or not 0 < brain.prior_yes < 1):
                raise ValueError(f"Invalid persona settings for {actor}")
            self.persona_shifts[actor] = (self.forecaster.subjective_shift(brain.prior_yes)
                                          if self.personas["use_priors"] else 0.0)

    def _actor_information_gain(self, actor, source_id, attended):
        return self.forecaster.gain_bits(source_id, attended, shift=self.persona_shifts[actor])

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

    def _validate_investigation(self):
        settings = self.archive
        if (not isinstance(self.forecaster, InformationForecaster) or not isinstance(settings, dict)
                or settings.keys() != {"policy", "through_tick", "catalog"}
                or not isinstance(settings["policy"], str) or settings["policy"] not in SEARCH_POLICIES
                or type(settings["through_tick"]) is not int or settings["through_tick"] < 2
                or not isinstance(settings["catalog"], dict) or not settings["catalog"]
                or settings["catalog"].keys() - self.world.sources.keys()):
            raise ValueError("Investigation requires a joint forecast, search policy, horizon and source catalog")
        cutoff = utc_time(self.scenario["forecast"]["source_cutoff_at"])
        if any(utc_time(published) >= cutoff for published in settings["catalog"].values()):
            raise ValueError("Investigation catalog sources must strictly precede the forecast cutoff")

    def apply_future_intervention(self, intervention, through):
        if isinstance(intervention, dict) and intervention.keys() == {"attention_policy"}:
            self.set_attention_policy(intervention["attention_policy"])
            return dict(intervention)
        if isinstance(intervention, dict) and intervention.keys() == {"sharing_policy"}:
            self.set_sharing_policy(intervention["sharing_policy"])
            return dict(intervention)
        if isinstance(intervention, dict) and intervention.keys() == {"search_policy"}:
            self._require_checkpoint_boundary()
            policy = intervention["search_policy"]
            if self.archive is None or not isinstance(policy, str) or policy not in SEARCH_POLICIES:
                raise ValueError("Search policy requires a configured investigation catalog and a supported policy")
            self.archive["policy"] = policy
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
        requests = []
        bank = {}
        if step.outcome is None:
            offers = {}
            information = self.scenario.get("information_forecast")
            gain_sharing = information is not None and information.get("sharing_policy") == "information_gain"
            gain_actor = (self.forecaster.actor if information is not None
                          and information["attention_policy"] == "information_gain" else None)
            traits = {}
            for actor, brain in sorted(self.brains.items()):
                options = {}
                gain = self.forecaster.gain_bits if actor == gain_actor else None
                if self.personas is not None:
                    persona = self.scenario["actors"][actor]["persona"]
                    traits[actor] = future_traits(persona, self.world.seed_at(step.tick), actor)
                    options = {"attention_slots": attention_slots(persona, traits[actor], self.persona_briefing,
                                                                 step.tick, brain.profile.attention_slots),
                               "reaction_intensity": traits[actor]["reaction_intensity"]}
                    if gain_actor is not None:
                        def gain(source_id, attended, actor=actor):
                            return self._actor_information_gain(actor, source_id, attended)
                reports[actor] = brain.advance(
                    step.tick, observed.get(actor, ()), priority_sources=self.priority_sources,
                    information_gain=gain, **options,
                )
                if self.media_attention is not None:
                    for row in reports[actor]["attention"]:
                        explanation = self.media_attention.explain(actor, self.world.sources[row["source_id"]])
                        if explanation is not None:
                            row["media_attention"] = explanation
                if gain_sharing or self.personas is not None:
                    shift = self.persona_shifts[actor] if self.personas is not None else 0.0
                    local = self.forecaster.actor_forecast(brain, step.tick, shift=shift)
                    reports[actor]["local_forecast"] = local
                    if self.personas is not None:
                        reports[actor]["probability_before"] = local["probability_before"]
                        reports[actor]["probability_after"] = local["probability_after"]
                        reports[actor]["persona_traits"] = traits[actor] | options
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
            actions = await self._decide(step.tick, offers, choose, share_scores, reports, traits)
            if self.archive is not None:
                requests = self._investigate(step.tick, reports, traits)
            if self.bank is not None:
                beliefs = {actor: brain.probability_yes for actor, brain in self.brains.items()}
                bank["bank"] = self.bank.advance(step.tick, beliefs)
            self.forecast_tick = step.tick
        forecasts = self._event_forecast_fields()
        if step.outcome is None:
            self.last_forecast = forecasts["event_forecast"]["probability_yes"] if forecasts else self.probability_yes
        investigation = {"archive_requests": requests} if self.archive is not None else {}
        return {
            "tick": step.tick, "events": [asdict(event) | {"id": event.event_id} for event in step.events],
            "actors": reports, "actions": actions, "probability_yes": self.last_forecast,
            "outcome": step.outcome, **forecasts, **bank, **investigation,
        }

    def _investigate(self, tick, reports, traits):
        policy = self.archive["policy"]
        if policy == "push_only" or not 1 <= tick < self.archive["through_tick"]:
            return []
        # A delivery event is also the durable receipt for its one-slot request.
        previous = [event for event in (*self.world.timeline, *self.world.pending_events)
                    if event.kind == "archive_delivery"]
        used = {event.audience[0] for event in previous}
        coordinated = policy == "coordinated_gain"
        reservations = Counter(event.source_id for event in previous) if coordinated else Counter()
        actors = sorted(self.brains)
        if coordinated:
            seeded_rng("archive-allocation-order", self.world.seed_at(tick), tick).shuffle(actors)
        available = {source for source in self.archive["catalog"] if self.world.sources[source].available_tick <= tick}
        requests = []
        for actor in actors:
            brain = self.brains[actor]
            slots = reports[actor].get("persona_traits", {}).get("attention_slots", brain.profile.attention_slots)
            if actor in used or len(reports[actor]["attended_source_ids"]) >= slots:
                continue
            seen = {source.id for source in self.world.visible_evidence(actor)}
            candidates = sorted(available - seen)
            if not candidates:
                continue
            if policy in ("information_gain", "coordinated_gain"):
                shift = self.persona_shifts[actor] if self.personas is not None else 0.0
                known = brain.attended_sources()
                scores = {source: self.forecaster.gain_bits(source, known, shift=shift) for source in candidates}
                # Relays discount duplicate requests. The official reader can still
                # fetch directly when a relay might miss the deadline.
                ranking = ({source: gain * 0.5 ** reservations[source] for source, gain in scores.items()}
                           if coordinated and actor != self.forecaster.actor else scores)
                best = max(ranking.values())
                choices = [source for source in candidates if ranking[source] == best]
            else:
                scores = {}
                choices = candidates
            rng = seeded_rng("archive-search", self.world.seed_at(tick), actor, tick)
            source = rng.choice(choices)
            event = WorldEvent(tick + 1, "archive_delivery", source, (actor,))
            self.world.schedule(event)
            request = {"actor_id": actor, "source_id": source, "delivery_tick": event.tick,
                       "delivery_id": event.event_id, "reading_slots_used": 1,
                       "candidate_ids": candidates, "expected_gain_bits": scores.get(source)}
            if coordinated:
                request.update(prior_reservations=reservations[source], allocation_gain_bits=ranking[source])
                reservations[source] += 1
            requests.append(request)
        return requests

    def _information_offer(self, brain, followers):
        # Model read receipts for the sender's own evidence as visible to that sender.
        # Score every candidate after all actors have read for this tick.
        known_to_sender = set(brain.attended_sources())
        receipt_sets = {peer: known_to_sender.intersection(self.brains[peer].attended_sources()) for peer in followers}
        scores = {}

        def audience_gain(source_id):
            by_peer = {peer: (self.forecaster.gain_bits(source_id, known) if self.personas is None
                              else self._actor_information_gain(peer, source_id, known))
                       for peer, known in receipt_sets.items()}
            scores[source_id] = {"expected_information_gain_bits": fmean(by_peer.values()),
                                 "recipient_information_gain_bits": by_peer}
            return scores[source_id]["expected_information_gain_bits"]

        selected = brain.suggest_share(information_gain=audience_gain)
        return selected, scores.get(selected)

    async def _decide(self, tick, offers, choose, share_scores, reports, traits):
        catalog = {row["id"]: row for row in self.scenario["evidence"]}
        if choose is None:
            choices = [{"action": "share", "policy": "information_gain" if actor in share_scores else "actor_state"}
                       for actor in offers]
        else:
            contexts = [{
                "actor_id": actor, "tick": tick, "question": self.scenario["forecast"]["question"],
                "role": self.scenario["actors"][actor].get("role"), "remaining_share_budget": self.budgets[actor],
                "probability_yes": (reports[actor]["local_forecast"]["probability_after"]
                                    if actor in share_scores or self.personas is not None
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
            delay = 1
            if actor in traits:
                delay = traits[actor]["delay"]
                if choose is None:
                    draw = seeded_rng("persona-share", self.world.seed_at(tick), actor, tick, source).random()
                    attended = self.brains[actor].attended_sources(through_tick=tick)
                    shift = self.persona_shifts[actor]
                    without = self.forecaster.estimate(tuple(key for key in attended if key != source), shift=shift)
                    with_source = reports[actor]["local_forecast"]["probability_after"]
                    belief_change = abs(with_source - without)
                    willingness = min(1.0, traits[actor]["sharing_probability"]
                                      + .15 * belief_change * traits[actor]["reaction_intensity"])
                    choice = {**choice, "personal_probability_change": with_source - without,
                              "sharing_probability": willingness}
                    if draw >= willingness:
                        choice = {**choice, "action": "wait", "reason": "persona_sharing_propensity"}
                if choice["action"] == "share":
                    choice["delivery_tick"] = tick + delay
            if choice["action"] == "share":
                self.world.schedule(WorldEvent(tick=tick + delay, kind="share", actor_id=actor, source_id=source))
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
        if self.personas is not None or (self.scenario.get("information_forecast") or {}).get("sharing_policy") == "information_gain":
            result["actor_forecasts"] = {actor: self.forecaster.actor_forecast(
                brain, self.forecast_tick, shift=self.persona_shifts[actor] if self.personas is not None else 0.0)
                                         for actor, brain in sorted(self.brains.items())}
        if self.bank is not None:
            result["bank"] = self.bank.report()
        return result
