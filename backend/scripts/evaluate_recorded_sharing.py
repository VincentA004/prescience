"""Probe pooled TRIBE against measured fMRI and observed shares of the same articles."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_post_affect import read_features, standardize
from scripts.evaluate_sharing_validation import CONTENT, pooled_arousal_features
from scripts.prepare_recorded_sharing import REGIONS
from scripts.run_tribe_clips import sha256_file, write_json

PENALTY = 1.0
SHARE_ARMS = (
    "constant", "direct", "direct-plus-pooled", "direct-plus-shuffled",
    "direct-plus-source-arousal", "direct-plus-pooled-arousal",
    "direct-plus-source-roi", "direct-plus-tribe-roi", "direct-plus-measured-roi",
)


def estimate(blocks, targets, train, test):
    x, y = standardize(blocks, train, test)
    return Ridge(alpha=PENALTY, solver="cholesky").fit(x, targets[train]).predict(y)


def rank_correlation(prediction, target):
    if len(target) < 2 or np.ptp(prediction) == 0 or np.ptp(target) == 0:
        return None
    return float(spearmanr(prediction, target).statistic)


def roi_within_fold(source, cortex, measured, train, test):
    """Train against measured regions, then produce share-model inputs without in-sample ROI fits."""
    all_rows = len(measured)
    out = {name: np.full(measured.shape, np.nan) for name in ("direct", "pooled")}
    arms = {"direct": source, "pooled": [*source, cortex]}
    splits = [(train[fit], train[check]) for fit, check in KFold(4, shuffle=True, random_state=13).split(train)]
    for name, blocks in arms.items():
        for fit, hold in (*splits, (train, test)):
            out[name][hold] = estimate(blocks, measured, fit, hold)
        if len(np.concatenate((train, test))) != all_rows or not np.isfinite(out[name]).all():
            raise ValueError("ROI predictions must cover the full outer split exactly once")
    return out


def evaluate(blocks, shares, cohort1, cohort2):
    n = len(shares)
    candidates = {name: np.empty(n) for name in SHARE_ARMS}
    roi_predictions = {name: np.empty_like(cohort1) for name in ("direct", "pooled")}
    source = [blocks[name] for name in CONTENT]
    rng = np.random.default_rng(33)
    for train, test in KFold(5, shuffle=True, random_state=33).split(shares):
        shuffle = np.arange(n)
        for group in (train, test):
            ordered = rng.permutation(group)
            shuffle[ordered] = np.roll(ordered, 1)
        roi = roi_within_fold(source, blocks["cortex"], cohort1, train, test)
        for name, values in roi.items():
            roi_predictions[name][test] = values[test]
        src_roi = roi["direct"]
        src_arousal = blocks["source-arousal"]
        arms = {
            "direct": source,
            "direct-plus-pooled": [*source, blocks["cortex"]],
            "direct-plus-shuffled": [*source, blocks["cortex"][shuffle]],
            "direct-plus-source-arousal": [*source, src_arousal],
            "direct-plus-pooled-arousal": [*source, src_arousal, blocks["neural-arousal"]],
            "direct-plus-source-roi": [*source, src_roi],
            "direct-plus-tribe-roi": [*source, src_roi, roi["pooled"] - src_roi],
            "direct-plus-measured-roi": [*source, cohort1],
        }
        candidates["constant"][test] = np.median(shares[train])
        for name, inputs in arms.items():
            candidates[name][test] = estimate(inputs, shares, train, test)

    errors = {name: np.abs(guess - shares) for name, guess in candidates.items()}
    differences = (
        ("direct-plus-pooled", "direct"),
        ("direct-plus-pooled", "direct-plus-shuffled"),
        ("direct-plus-pooled-arousal", "direct-plus-source-arousal"),
        ("direct-plus-tribe-roi", "direct-plus-source-roi"),
    )
    sample = np.random.default_rng(34).integers(n, size=(4_000, n))
    comparative = {}
    for name, base in differences:
        delta = errors[name] - errors[base]
        comparative[f"{name} minus {base}"] = {
            "mae_delta": float(delta.mean()),
            "approx_95pct_interval": np.quantile(delta[sample].mean(axis=1), (0.025, 0.975)).tolist(),
        }
    paired_cohort = np.isfinite(cohort2).all(axis=1)
    return {
        "log_share_metrics": {
            name: {
                "mae": float(errors[name].mean()),
                "spearman": None if name == "constant" else rank_correlation(guess, shares),
            }
            for name, guess in candidates.items()
        },
        "log_share_comparisons": comparative,
        "measured_cohorts_roi_spearman": {
            name: rank_correlation(cohort1[paired_cohort, i], cohort2[paired_cohort, i])
            for i, name in enumerate(REGIONS)
        },
        "predicted_vs_measured_roi_spearman": {
            arm: {
                label: {
                    name: rank_correlation(guess[valid, i], reference[valid, i])
                    for i, name in enumerate(REGIONS)
                }
                for label, reference in (("cohort1", cohort1), ("cohort2", cohort2))
                for valid in [np.isfinite(reference).all(axis=1)]
            }
            for arm, guess in roi_predictions.items()
        },
    }


def run(study, pilot, maps, protocol):
    frozen, audio = study / "frozen", study / "narration"
    origin = json.loads((frozen / "protocol.json").read_bytes())
    manifest = audio / "manifest.json"
    receipt = json.loads(manifest.read_bytes())
    posts_path, labels_path = frozen / "posts.json", frozen / "ratings.json"
    if (origin["posts_sha256"] != sha256_file(posts_path) or origin["ratings_sha256"] != sha256_file(labels_path)
            or receipt["posts_sha256"] != origin["posts_sha256"]):
        raise ValueError("Original recordings, stimuli, or outcomes differ from the frozen study")
    posts, labels = json.loads(posts_path.read_bytes()), json.loads(labels_path.read_bytes())
    ids = [post["id"] for post in posts]
    if len(set(ids)) != len(ids) or set(ids) != labels.keys():
        raise ValueError("Expected one outcome record per distinct article")
    speech_path = study / "speech-scores.json"
    speech = json.loads(speech_path.read_bytes())
    if speech["manifest_sha256"] != sha256_file(manifest) or speech["scores"].keys() != labels.keys():
        raise ValueError("The speech baseline must cover the frozen original recordings")
    blocks = read_features(posts, audio, study / "inference", maps)
    blocks["speech"] = np.array([
        [speech["scores"][key][name] for name in ("arousal", "dominance", "valence")] for key in ids
    ])
    if not np.isfinite(blocks["speech"]).all():
        raise ValueError("Expected finite speech-affect records")
    new_receipt = json.loads((study / "inference/inference.json").read_bytes())
    old_receipt = json.loads((pilot / "inference/inference.json").read_bytes())
    for key in ("checkpoint_sha256", "checkpoint_config_sha256", "source_commit"):
        if new_receipt[key] != old_receipt[key]:
            raise ValueError(f"Arousal features need the same TRIBE checkpoint and source ({key})")
    blocks["source-arousal"], blocks["neural-arousal"] = pooled_arousal_features(blocks, pilot, maps)
    shares = np.array([labels[key]["logged_shares"] for key in ids])
    brain = [
        np.array([[labels[key]["measured_regions"][f"cohort{i}-{name}"] for name in REGIONS] for key in ids], dtype=float)
        for i in (1, 2)
    ]
    if np.any(shares < 0) or not np.isfinite(brain[0]).all():
        raise ValueError("Expected nonnegative share counts and a complete first fMRI cohort")
    return {
        "protocol": protocol,
        "articles": len(ids),
        "logged_shares": int(shares.sum()),
        "cohort2_covered_articles": int(np.isfinite(brain[1]).all(axis=1).sum()),
        "study_protocol_sha256": sha256_file(frozen / "protocol.json"),
        "inference_sha256": sha256_file(study / "inference/inference.json"),
        **evaluate(blocks, np.log1p(shares), *brain),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "pilot", "maps", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    plan = {
        "scope": "Exploratory article-held-out comparison on original NYT study recordings.",
        "primary": "Compare log-share error after adding pooled cortical responses to the direct controls.",
        "secondary": "Compare frozen pooled arousal, and a pooled decoder supervised on measured regions.",
        "roi": "Learn on cohort 1 in the training fold. Cross-fit neural features when training the share predictor.",
        "roi_check": "Compare held-out regional predictions to both measured cohorts using Spearman correlation.",
        "measured_roi_arm": "Cohort 1's measured responses are a diagnostic reference.",
        "regularization": PENALTY,
        "splits": "Five deterministic article-disjoint folds; shuffle controls within each fit and test partition.",
    }
    write_json(args.output / "protocol.json", plan)
    write_json(args.output / "report.json", run(args.study, args.pilot, args.maps, plan))
