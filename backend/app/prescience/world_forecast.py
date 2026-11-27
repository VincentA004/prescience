"""Pool attended evidence around a direct forecast and learn strategy skill after settlement."""

from collections import defaultdict
from dataclasses import dataclass
from math import exp, fsum
from statistics import fmean

from .forecast_report import binary_brier
from .forecast_update import SourceForecast, probability
from .kalshi_benchmark import utc_time

PRIOR_EVENTS = 8
SKILL_SCALE = 4


@dataclass(frozen=True)
class WorldForecaster:
    anchor_source_id: str | None
    source_groups: dict[str, str]
    covered_groups: frozenset[str]
    strategies: dict[str, str]
    scope: str
    strength: float
    skills: dict[str, dict]
    anchor_requires_attention: bool = False

    @classmethod
    def from_config(cls, config, world, event, *, requestable_sources=()):
        anchor = config["baseline_source_id"]
        groups = dict(config["source_groups"])
        strategies = dict(config["strategies"])
        if strategies.keys() != world.groups.keys():
            raise ValueError("Forecast strategies must cover all actors")
        if groups.keys() - world.sources.keys() or any(
            source.probability_yes is not None and source.confidence and source.id not in groups
            for source in world.sources.values()
        ):
            raise ValueError("Every scored source needs a declared evidence group")
        scope = config["scope"]
        if any(not isinstance(value, str) or not value.strip() for value in (*groups.values(), *strategies.values(), scope)):
            raise ValueError("Evidence groups, strategies, and scope must be nonempty text")
        by_lineage = {}
        for source_id, group in groups.items():
            source = world.sources[source_id]
            key = source.claim, source.origin
            if by_lineage.setdefault(key, group) != group:
                raise ValueError("One source lineage cannot be assigned to multiple evidence groups")
        covered = frozenset(config.get("baseline_groups", ()))
        if covered - set(groups.values()):
            raise ValueError("The baseline names an unknown evidence group")
        if anchor is not None:
            scheduled = any(row.kind == "release" and row.source_id == anchor
                            for row in (*world.timeline, *world.pending_events))
            if (anchor not in groups or world.sources[anchor].probability_yes is None
                    or not (scheduled or (anchor in requestable_sources and config.get("anchor_requires_attention")))):
                raise ValueError("The direct baseline needs a scored scheduled or requestable release")
            covered |= {groups[anchor]}
        history = config.get("history", ())
        skills = _strategy_skills(history, set(strategies.values()), scope, event)
        requires_attention = config.get("anchor_requires_attention", False)
        if type(requires_attention) is not bool or (requires_attention and anchor is None):
            raise ValueError("Attended forecast anchors require a declared source")
        return cls(anchor, groups, covered, strategies, scope, probability(config["strength"], "forecast strength"), skills,
                   requires_attention)

    def forecast(self, world, brains, *, starting_probability, forecast_tick):
        available = any(
            event.tick <= forecast_tick and event.kind == "release" and event.source_id == self.anchor_source_id
            for event in world.timeline
        )
        if available and self.anchor_requires_attention:
            available = any(
                source_id == self.anchor_source_id and acceptance > 0 for brain in brains.values()
                for source_id, acceptance in brain.forecast_observations(forecast_tick)
            )
        baseline = world.sources[self.anchor_source_id].probability_yes if available else starting_probability
        candidates = defaultdict(dict)
        for actor, brain in sorted(brains.items()):
            strategy = self.strategies[actor]
            for source_id, acceptance in brain.forecast_observations(forecast_tick):
                group = self.source_groups[source_id]
                if group in self.covered_groups:
                    continue
                source = world.sources[source_id]
                if not acceptance:
                    continue
                signal = SourceForecast((source.claim, source.origin), source.probability_yes, source.confidence,
                                        source.reference_probability_yes, "direct")
                row = {"actor_id": actor, "strategy": strategy, "source_id": source_id,
                       "acceptance": acceptance, "direction": signal.direction(baseline)}
                previous = candidates[group].get(strategy)
                # Each strategy gets one proposal per underlying evidence group.
                if previous is None or _priority(row) < _priority(previous):
                    candidates[group][strategy] = row

        groups, fixed = [], []
        by_strategy = defaultdict(list)
        for group, strategies in sorted(candidates.items()):
            rows = []
            for strategy, row in sorted(strategies.items()):
                delta = row["acceptance"] * row["direction"]
                rows.append({**row, "delta": delta, "skill_weight": self.skills[strategy]["weight"]})
                by_strategy[strategy].append(delta)
            direction = fsum(row["delta"] * row["skill_weight"] for row in rows) / fsum(
                row["skill_weight"] for row in rows
            )
            groups.append({"group": group, "delta": direction, "proposals": rows})
            fixed.append(fmean(row["delta"] for row in rows))
        return {
            "scope": self.scope, "direct_probability_yes": baseline,
            "direct_source_id": self.anchor_source_id if available else None,
            "covered_groups": sorted(self.covered_groups),
            "probability_yes": self._combine(baseline, [row["delta"] for row in groups]),
            "fixed_weight_probability_yes": self._combine(baseline, fixed),
            "strategy_probabilities_yes": {key: self._combine(baseline, values) for key, values in sorted(by_strategy.items())},
            "strategy_skills": {key: values.copy() for key, values in self.skills.items()}, "contributions": groups,
        }

    def _combine(self, baseline, deltas):
        return max(0.0, min(1.0, baseline + self.strength * fmean(deltas))) if deltas else baseline


def _priority(row):
    return -row["acceptance"], row["source_id"], row["actor_id"]


def _strategy_skills(history, strategies, scope, event):
    scores = defaultdict(list)
    seen = set()
    for entry in sorted(history, key=lambda row: row["event_id"]):
        key = entry["event_id"]
        if key in seen or key == event["event_id"]:
            raise ValueError("Skill history needs unique earlier events")
        seen.add(key)
        forecast_at = utc_time(entry["forecast_at"])
        available_at = utc_time(entry["available_at"])
        if forecast_at >= available_at or available_at > utc_time(event["source_cutoff_at"]):
            raise ValueError("Skill history must contain outcomes available by the new evidence cutoff")
        if entry["scope"] != scope:
            continue
        outcome = entry["outcome"]
        if type(outcome) is not int or outcome not in (0, 1):
            raise ValueError("Skill feedback needs a binary outcome")
        baseline_loss = binary_brier(probability(entry["direct_probability_yes"], "direct forecast"), outcome)
        for strategy, estimate in entry["strategy_probabilities_yes"].items():
            scores[strategy].append(baseline_loss - binary_brier(probability(estimate, "strategy forecast"), outcome))
    result = {}
    for key in sorted(strategies):
        gains = scores[key]
        skill = fsum(gains) / (PRIOR_EVENTS + len(gains))
        result[key] = {"resolved_events": len(gains), "brier_improvement": skill, "weight": exp(SKILL_SCALE * skill)}
    return result
