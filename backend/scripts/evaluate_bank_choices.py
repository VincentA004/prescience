"""Score an appraisal feature on held-out human withdrawal decisions."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.bank_world import perceived_liquidity_risk, update_fear
from scripts.run_tribe_clips import sha256_file, write_json

SOURCE = "https://doi.org/10.11588/DATA/10074/PTD43I"
SOURCE_SHA256 = "f308af9a3df91b0b6f0e7a3ed0665191a105a11657e155e9ded4c9352eab39f9"
TREATMENTS = ("base", "nolink", "link")


def read_choices(path):
    if sha256_file(path) != SOURCE_SHA256:
        raise ValueError("Use the archived Brown, Trautmann and Vlahu choice table")
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["leader"] != "0":
                continue
            treatment, = [treatment for treatment in TREATMENTS if row[treatment] == "1"]
            fear = 0.0
            for round_number in (1, 2):
                strong = row[f"beliefbankprofitable_7max_r{round_number}"]
                other_withdraws = row[f"beliefotherwithdraws_7max_r{round_number}"]
                if strong in ("", ".") or other_withdraws in ("", "."):
                    continue
                p, q = ((int(value) - 1) / 6 for value in (strong, other_withdraws))
                expected_withdraw = (1 - q) * 40 + q * 20
                expected_wait = (1 - q) * (p * 60 + (1 - p) * 50)
                risk = perceived_liquidity_risk(1 - p, q)
                fear = update_fear(fear, risk)
                rows.append({"group": row["groupid"], "treatment": treatment, "outcome": int(row[f"withdrawr{round_number}"]),
                             "base": [1 - p, q, (expected_withdraw - expected_wait) / 40, round_number - 1],
                             "current_threat": risk, "fear_memory": fear})
    return rows


def evaluate(rows, splits):
    outcome = np.array([row["outcome"] for row in rows])
    groups = np.array([row["group"] for row in rows])
    base = np.array([row["base"] for row in rows])
    features = {
        "beliefs_and_payoffs": base,
        "current_threat": np.column_stack((base, [row["current_threat"] for row in rows])),
        "appraisal_memory": np.column_stack((base, [row["current_threat"] for row in rows],
                                              [row["fear_memory"] for row in rows])),
    }
    predictions = {name: np.full(len(rows), np.nan) for name in ("training_base_rate", *features)}
    for fit, test in splits:
        if set(groups[fit]) & set(groups[test]) or np.isfinite(predictions["training_base_rate"][test]).any():
            raise ValueError("A lab group must be held out together and scored once")
        predictions["training_base_rate"][test] = outcome[fit].mean()
        for name, matrix in features.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            predictions[name][test] = model.fit(matrix[fit], outcome[fit]).predict_proba(matrix[test])[:, 1]
    losses = {key: np.square(value - outcome) for key, value in predictions.items()}
    if any(not np.isfinite(loss).all() for loss in losses.values()):
        raise ValueError("Every decision must have one held-out prediction")
    unique = np.unique(groups)
    sampled = np.random.default_rng(1904).integers(len(unique), size=(4000, len(unique)))
    sizes = np.array([sum(groups == group) for group in unique])
    comparisons = {}
    for control in ("beliefs_and_payoffs", "current_threat"):
        delta = losses["appraisal_memory"] - losses[control]
        sums = np.array([delta[groups == group].sum() for group in unique])
        distribution = sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
        comparisons[control] = {"delta_brier": float(delta.mean()),
                                "paired_group_bootstrap_95_interval": np.quantile(distribution, (0.025, 0.975)).tolist()}
    return {"mean_brier": {key: float(loss.mean()) for key, loss in losses.items()},
            "appraisal_memory_minus": comparisons}


def benchmark(path):
    rows = read_choices(path)
    groups = np.array([row["group"] for row in rows])
    treatments = np.array([row["treatment"] for row in rows])
    block_splits = StratifiedGroupKFold(5, shuffle=True, random_state=1904).split(rows, treatments, groups=groups)
    cohort_splits = [(np.flatnonzero(treatments != key), np.flatnonzero(treatments == key)) for key in TREATMENTS]
    return {
        "source": SOURCE, "source_sha256": SOURCE_SHA256, "decisions": len(rows), "groups": len(set(groups)),
        "decisions_by_treatment": dict(sorted(Counter(treatments).items())),
        "design": "Participant-reported bank and partner beliefs are recorded before each binary action. "
                  "The model also gets the study's payoff table. Missing belief rows are omitted. "
                  "All rows from a group stay together. The same threat and fear-memory functions are used "
                  "by the fictional world, with experiment-specific inputs. Fear is a computed feature. "
                  "This predicts lab choices conditional on stated beliefs.",
        "held_out_groups": evaluate(rows, block_splits),
        "held_out_treatments": evaluate(rows, cohort_splits),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    report = benchmark(args.choices)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
