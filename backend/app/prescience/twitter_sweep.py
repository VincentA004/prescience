"""Compare repost gates on a fixed, verified Twitter history."""

import math
from collections.abc import Iterable, Sequence

from .action_controller import BASE_REPOST_PROBABILITY, repost_probability
from .twitter_audit import ReplayedActivation

DEFAULT_BETAS = (0.0, 1.0, 2.0)


def sweep_repost_gates(
    decisions: Iterable[tuple[str, ReplayedActivation]], betas: Sequence[float] = DEFAULT_BETAS,
) -> dict:
    """Reuse each factual target and draw, comparing each beta against zero."""
    if not betas or any(not math.isfinite(beta) for beta in betas) or len(set(betas)) != len(betas):
        raise ValueError("Choose one or more distinct, finite beta values")
    eligible = [(run, row) for run, row in decisions if row.repost.target is not None]
    variants = []
    for beta in betas:
        probabilities = []
        flips = []
        gates_opened = 0
        for run, row in eligible:
            repost = row.repost
            probability = repost_probability(repost.activation, beta)
            probabilities.append(probability)
            beta_zero_gate = repost.draw < BASE_REPOST_PROBABILITY
            gate = repost.draw < probability
            gates_opened += gate
            if gate != beta_zero_gate:
                flips.append({
                    "run_dir": run, "actor_id": repost.actor_id, "round_number": row.state.round_number,
                    "target_post_id": repost.target.post_id, "applied_source_id": row.state.applied_source_id,
                    "activation": repost.activation, "draw": repost.draw, "probability": probability,
                    "gate_opens": gate,
                })
        deltas = [probability - BASE_REPOST_PROBABILITY for probability in probabilities]
        to_repost = sum(flip["gate_opens"] for flip in flips)
        variants.append({
            "beta": beta, "gates_opened": gates_opened,
            "flips": len(flips), "fallback_to_repost": to_repost, "repost_to_fallback": len(flips) - to_repost,
            "mean_probability_change": math.fsum(deltas) / len(deltas) if deltas else None,
            "max_absolute_probability_change": max(map(abs, deltas), default=None),
            "flipped_decisions": flips,
        })
    return {"eligible_decisions": len(eligible), "reference_beta": 0.0, "variants": variants}
