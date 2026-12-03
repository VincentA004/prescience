"""Joint release forecasts and outcome-specific expected information gain."""

from dataclasses import dataclass
from decimal import Decimal
from math import erfc, fsum, isfinite, log2, sqrt
from statistics import NormalDist

import numpy as np

from .kalshi_benchmark import utc_time
from .macro_forecast import rounded
from .round_journal import fingerprint

TARGET = "target"
QUADRATURE = tuple(zip(*np.polynomial.hermite.hermgauss(32), strict=True))


def binary_entropy(p):
    return -p * log2(p) - (1 - p) * log2(1 - p) if 0 < p < 1 else 0.0


@dataclass(frozen=True)
class JointReleaseModel:
    features: tuple[str, ...]
    mean: np.ndarray
    covariance: np.ndarray

    @classmethod
    def fit(cls, features, rows):
        """Fit a joint Gaussian with fixed diagonal shrinkage for correlated releases."""
        values = np.asarray(rows, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(features) + 1 or len(values) < 60:
            raise ValueError("Joint forecast calibration needs at least 60 complete monthly releases")
        covariance = np.cov(values, rowvar=False)
        shrunk = 0.95 * covariance + 0.05 * np.diag(np.diag(covariance))
        return cls(tuple(features), values.mean(axis=0), shrunk)

    def __post_init__(self):
        labels = (TARGET, *self.features)
        size = len(labels)
        if (not self.features or any(not isinstance(key, str) or not key for key in labels)
                or len(set(labels)) != size or self.mean.shape != (size,)
                or self.covariance.shape != (size, size) or not np.isfinite(self.mean).all()
                or not np.isfinite(self.covariance).all()
                or not np.array_equal(self.covariance, self.covariance.T)):
            raise ValueError("Invalid joint release model")
        try:
            np.linalg.cholesky(self.covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError("Joint release model needs positive-definite covariance") from error

    def snapshot(self):
        return {"features": list(self.features), "mean": self.mean.tolist(),
                "covariance": self.covariance.tolist()}

    def conditional(self, fields, observed):
        labels = (TARGET, *self.features)
        wanted = [labels.index(field) for field in fields]
        known = [labels.index(field) for field in self.features if field in observed]
        mean = self.mean[wanted]
        covariance = self.covariance[np.ix_(wanted, wanted)]
        if known:
            cross = self.covariance[np.ix_(wanted, known)]
            weights = np.linalg.solve(self.covariance[np.ix_(known, known)], cross.T).T
            innovations = [observed[labels[index]] - self.mean[index] for index in known]
            mean = mean + weights @ innovations
            covariance = covariance - weights @ cross.T
        return mean, covariance

    def estimate(self, observed, boundary, *, shift=0.0):
        mean, covariance = self.conditional((TARGET,), observed)
        return _tail(boundary, mean[0] + shift, covariance[0, 0])

    def gain_bits(self, feature, observed, boundary, *, shift=0.0):
        if feature is None or feature in observed:
            return 0.0
        mean, covariance = self.conditional((TARGET, feature), observed)
        target_variance, report_variance = covariance[0, 0], covariance[1, 1]
        cross = covariance[0, 1]
        if cross == 0:
            return 0.0
        posterior_variance = target_variance - cross ** 2 / report_variance
        target_mean = mean[0] + shift
        # Integrate over the report's predictive distribution without reading its realized value.
        scale = cross * sqrt(2 / report_variance)
        expected_entropy = fsum(
            weight * binary_entropy(_tail(boundary, target_mean + scale * node, posterior_variance))
            for node, weight in QUADRATURE
        ) / sqrt(np.pi)
        return max(0.0, binary_entropy(_tail(boundary, target_mean, target_variance)) - expected_entropy)

    def portfolio_gain_bits(self, features, observed, boundary):
        """Expected gain of jointly reading a set of reports at unknown values."""
        if not features:
            return 0.0
        mean, covariance = self.conditional((TARGET, *features), observed)
        cross = covariance[0, 1:]
        explained = max(0.0, cross @ np.linalg.solve(covariance[1:, 1:], cross))
        variance = covariance[0, 0]
        remaining = max(np.finfo(float).tiny, variance - explained)
        expected_entropy = fsum(
            weight * binary_entropy(_tail(boundary, mean[0] + sqrt(2 * explained) * node, remaining))
            for node, weight in QUADRATURE
        ) / sqrt(np.pi)
        return max(0.0, binary_entropy(_tail(boundary, mean[0], variance)) - expected_entropy)


def _tail(boundary, mean, variance):
    return 0.5 * erfc((boundary - mean) / sqrt(2 * variance))


@dataclass(frozen=True)
class InformationForecaster:
    actor: str
    model: JointReleaseModel
    observations: dict
    boundary: float
    model_sha256: str

    @classmethod
    def from_config(cls, config, world, event):
        actor = config["actor"]
        parameters = config["model"]
        model = JointReleaseModel(tuple(parameters["features"]), np.array(parameters["mean"], dtype=float),
                                  np.array(parameters["covariance"], dtype=float))
        threshold = Decimal(str(config["threshold"]))
        if not threshold.is_finite() or rounded(threshold) != threshold or actor not in world.groups:
            raise ValueError("Information forecast needs a known actor and single-decimal strike")
        cutoff = utc_time(event["source_cutoff_at"])
        observations = {}
        lineages = set()
        used_features = set()
        for source_id, row in config["observations"].items():
            source = world.sources.get(source_id)
            feature, value = row["feature"], row["value"]
            if (source is None or feature not in model.features or feature in used_features
                    or (source.claim, source.origin) in lineages or type(value) not in (int, float)
                    or not isfinite(value) or utc_time(row["published_at"]) >= cutoff):
                raise ValueError("Forecast features need distinct, finite pre-cutoff observations")
            observations[source_id] = (feature, value)
            used_features.add(feature)
            lineages.add((source.claim, source.origin))
        if used_features != set(model.features):
            raise ValueError("Every forecast feature needs a source")
        # A continuous target exceeds a single-decimal strike after rounding above its midpoint.
        return cls(actor, model, observations, float(threshold + Decimal("0.05")), fingerprint(parameters))

    def _observed(self, source_ids):
        return dict(self.observations[key] for key in source_ids if key in self.observations)

    def gain_bits(self, source_id, attended_source_ids, *, shift=0.0):
        feature, _ = self.observations.get(source_id, (None, None))
        return self.model.gain_bits(feature, self._observed(attended_source_ids), self.boundary, shift=shift)

    def portfolio_gain_bits(self, source_ids, attended_source_ids):
        observed = self._observed(attended_source_ids)
        features = tuple(sorted({self.observations[key][0] for key in source_ids if key in self.observations}
                                - observed.keys()))
        return self.model.portfolio_gain_bits(features, observed, self.boundary)

    def subjective_shift(self, prior):
        """Align the actor's model with their elicited threshold probability."""
        mean, covariance = self.model.conditional((TARGET,), {})
        return self.boundary + sqrt(covariance[0, 0]) * NormalDist().inv_cdf(prior) - mean[0]

    @property
    def prior_probability(self):
        return self.estimate(())

    def estimate(self, source_ids, *, shift=0.0):
        return self.model.estimate(self._observed(source_ids), self.boundary, shift=shift)

    def actor_forecast(self, brain, tick, *, shift=0.0):
        sources = sorted(set(brain.attended_sources(through_tick=tick)) & self.observations.keys())
        return {
            "probability_before": self.estimate(brain.attended_sources(through_tick=tick - 1), shift=shift),
            "probability_after": self.estimate(sources, shift=shift),
            "attended_source_ids": sources,
        }

    def forecast(self, world, brains, *, starting_probability, forecast_tick):
        attended = brains[self.actor].attended_sources(through_tick=forecast_tick)
        sources = sorted(key for key in attended if key in self.observations)
        p_yes = self.estimate(sources)
        return {
            "scope": "joint-release", "forecaster_actor_id": self.actor, "attended_source_ids": sources,
            "model_sha256": self.model_sha256, "probability_yes": p_yes,
            "direct_probability_yes": self.prior_probability, "direct_source_id": None,
            "fixed_weight_probability_yes": p_yes, "strategy_probabilities_yes": {}, "contributions": [],
        }
