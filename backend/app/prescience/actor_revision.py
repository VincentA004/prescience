"""Pool paired actor revisions and distinct, observed outside forecasts."""

from dataclasses import dataclass
from math import exp, isfinite, log
from statistics import fmean

from .forecast_update import probability

FLOOR = 0.025


def log_odds(p):
    bounded = max(FLOOR, min(1 - FLOOR, probability(p, "Actor forecast")))
    return log(bounded / (1 - bounded))


def features(initial, latest, independent):
    starting = fmean(initial)
    paired = fmean(log_odds(after) - log_odds(before) for before, after in zip(initial, latest, strict=True))
    external = log_odds(fmean(independent)) - log_odds(starting) if independent else 0.0
    return log_odds(starting), paired, external


def logistic(score):
    exponent = exp(-abs(score))
    return 1 / (1 + exponent) if score >= 0 else exponent / (1 + exponent)


@dataclass(frozen=True)
class RevisionForecaster:
    prior_weights: tuple[float, float]
    revision_weights: tuple[float, float, float]
    weights: tuple[float, float, float, float]
    revision_sources: dict[str, str]
    independent_sources: frozenset[str]

    @classmethod
    def from_config(cls, config, world):
        if config.keys() != {"prior_weights", "revision_weights", "weights", "revision_sources", "independent_sources"}:
            raise ValueError("Revision forecasts need fitted weights and typed source IDs")
        prior = tuple(config["prior_weights"])
        revision = tuple(config["revision_weights"])
        weights = tuple(config["weights"])
        if tuple(map(len, (prior, revision, weights))) != (2, 3, 4) or any(
            type(value) not in (int, float) or not isfinite(value) for value in (*prior, *revision, *weights)
        ) or min(*prior[1:], *revision[1:], *weights[1:]) < 0:
            raise ValueError("Invalid revision coefficients")
        revisions = dict(config["revision_sources"])
        independent = frozenset(config["independent_sources"])
        used = revisions.keys() | independent
        if (not independent or used - world.sources.keys() or revisions.keys() & independent
                or set(revisions.values()) - world.groups.keys() or len(set(revisions.values())) != len(revisions)
                or any(world.sources[key].probability_yes is None or world.sources[key].reference_probability_yes is not None
                       for key in used)):
            raise ValueError("Invalid paired or independent forecast sources")
        lineages = {(world.sources[key].claim, world.sources[key].origin) for key in used}
        if len(lineages) != len(used):
            raise ValueError("A forecast lineage may enter the revision model only once")
        return cls(prior, revision, weights, revisions, independent)

    def forecast(self, world, brains, *, starting_probability, forecast_tick):
        observed = {actor: {source_id for source_id, acceptance in brain.forecast_observations(forecast_tick)
                            if acceptance > 0} for actor, brain in brains.items()}
        initial = {actor: brain.prior_yes for actor, brain in brains.items()}
        latest = initial.copy()
        contributions = []
        for source_id, actor in sorted(self.revision_sources.items()):
            if source_id in observed[actor]:
                latest[actor] = world.sources[source_id].probability_yes
                contributions.append({"channel": "same_actor_revision", "actor_id": actor, "source_id": source_id})
        panel = []
        for source_id in sorted(self.independent_sources):
            recipients = sorted(actor for actor, sources in observed.items() if source_id in sources)
            if recipients:
                panel.append(world.sources[source_id].probability_yes)
                contributions.append({"channel": "independent_forecast", "actors": recipients, "source_id": source_id})

        prior_log_odds, revision, independent = features(list(initial.values()), list(latest.values()), panel)
        prior = logistic(self.prior_weights[0] + self.prior_weights[1] * prior_log_odds)
        revised = prior
        if latest != initial:
            intercept, starting, personal = self.revision_weights
            revised = logistic(intercept + starting * prior_log_odds + personal * revision)
        coverage = len(panel) / len(self.independent_sources)
        estimate = revised
        if panel:
            intercept, starting, personal, outside = self.weights
            full = logistic(intercept + starting * prior_log_odds + personal * revision + outside * independent)
            estimate = revised + coverage * (full - revised)
        return {"scope": "matched-actor-revisions", "direct_probability_yes": prior, "direct_source_id": None,
                "probability_yes": estimate, "fixed_weight_probability_yes": fmean([*latest.values(), *panel]),
                "strategy_probabilities_yes": {}, "strategy_skills": {}, "covered_groups": [],
                "contributions": contributions, "revision_log_odds": revision,
                "independent_log_odds": independent, "independent_coverage": coverage}
