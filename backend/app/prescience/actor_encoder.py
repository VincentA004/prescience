"""Runtime inference for the trust-task recurrent encoder's exported weights."""

import math
from dataclasses import dataclass

PARTNERS = ("computer", "stranger", "friend")
HIDDEN = 12
CONTEXT_WIDTH = 5
FEEDBACK_WIDTH = 7


def context_features(partner, low, high):
    return (*[float(i == partner) for i in range(len(PARTNERS))], low, high)


def feedback_features(partner, choice, investment, reciprocated):
    return (*[float(i == partner) for i in range(len(PARTNERS))], choice, investment,
            float(reciprocated is not None), float(reciprocated == 1))


def _weights(values, length):
    if not isinstance(values, list) or len(values) != length or any(
        type(item) not in (int, float) or not math.isfinite(item) or abs(item) > 100
        for item in values
    ):
        raise ValueError("Invalid actor encoder weights")
    return tuple(values)


def _matrix(values, columns):
    if not isinstance(values, list) or len(values) != HIDDEN:
        raise ValueError("Invalid actor encoder matrix shape")
    return tuple(_weights(row, columns) for row in values)


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class ActorEncoder:
    feedback_weights: tuple
    state_weights: tuple
    state_bias: tuple
    decision_weights: tuple
    decision_bias: float

    @classmethod
    def from_export(cls, export):
        if (not isinstance(export, dict) or export.get("schema_version") != 1
                or export.get("variant") not in ("behavior", "fmri")):
            raise ValueError("Expected version 1 actor encoder weights")
        weights = export.get("weights")
        required = {"feedback", "state", "bias", "decision", "decision_bias"}
        if not isinstance(weights, dict) or weights.keys() != required:
            raise ValueError("Incomplete actor encoder weights")
        return cls(
            _matrix(weights["feedback"], FEEDBACK_WIDTH), _matrix(weights["state"], HIDDEN),
            _weights(weights["bias"], HIDDEN), _weights(weights["decision"], HIDDEN + CONTEXT_WIDTH),
            _weights([weights["decision_bias"]], 1)[0],
        )

    def advance(self, state, feedback):
        return tuple(math.tanh(_dot(a, feedback) + _dot(b, state) + bias)
                     for a, b, bias in zip(self.feedback_weights, self.state_weights, self.state_bias, strict=True))

    def predict(self, state, context):
        logit = _dot(self.decision_weights, (*state, *context)) + self.decision_bias
        odds = math.exp(-abs(logit))
        return 1 / (1 + odds) if logit >= 0 else odds / (1 + odds)

    def encode_history(self, feedback_history):
        """Isolate feedback by replaying the same choices with balanced outcomes."""
        state = reference = (0.0,) * HIDDEN
        partner = PARTNERS.index("stranger")
        probe = context_features(partner, 0.25, 1.0)
        for choice, investment, reciprocated in feedback_history:
            state = self.advance(state, feedback_features(partner, choice, investment, reciprocated))
            failed = self.advance(reference, feedback_features(partner, choice, investment, 0))
            succeeded = self.advance(reference, feedback_features(partner, choice, investment, 1))
            reference = tuple((a + b) / 2 for a, b in zip(failed, succeeded, strict=True))
        prediction = self.predict(state, probe)
        baseline = self.predict(reference, probe)
        return {"state": list(state), "high_investment_probability": prediction,
                "balanced_feedback_probability": baseline, "gain": 1 + (prediction - baseline) / 2,
                "feedback_count": len(feedback_history)}


@dataclass(frozen=True)
class ActorEncoderSettings:
    model: ActorEncoder
    histories: dict

    @classmethod
    def from_config(cls, config, actors):
        if not isinstance(config, dict) or config.keys() != {"checkpoint", "histories"}:
            raise ValueError("Actor encoder requires a checkpoint and actor feedback histories")
        model = ActorEncoder.from_export(config["checkpoint"])
        histories = config["histories"]
        if not isinstance(histories, dict) or histories.keys() != actors:
            raise ValueError("Actor encoder histories must cover the Bayesian actor profiles")
        parsed = {}
        for actor, sources in histories.items():
            if not isinstance(sources, dict):
                raise ValueError("Actor histories must map peer origins to ordered feedback")
            parsed[int(actor)] = {}
            for origin, trials in sources.items():
                if not isinstance(origin, str) or not origin.strip() or not isinstance(trials, list):
                    raise ValueError("Actor histories need a peer origin and feedback records")
                history = []
                for trial in trials:
                    if not isinstance(trial, dict) or trial.keys() != {"high_stake", "investment", "reciprocated"}:
                        raise ValueError("Feedback requires high_stake, investment and reciprocated")
                    choice, investment, outcome = (trial[key] for key in ("high_stake", "investment", "reciprocated"))
                    if (type(choice) is not int or choice not in (0, 1) or type(outcome) is not int
                            or outcome not in (0, 1) or type(investment) not in (int, float)
                            or not 0 <= investment <= 1):
                        raise ValueError("Feedback requires a verified binary result and investment on the 0–1 scale")
                    history.append((choice, investment, outcome))
                parsed[int(actor)][origin] = tuple(history)
        return cls(model, parsed)
