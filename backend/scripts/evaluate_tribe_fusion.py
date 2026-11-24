"""Compare matched input, fused latent, and cortical TRIBE representations."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_post_affect import standardize
from scripts.evaluate_recorded_sharing import rank_correlation
from scripts.evaluate_sharing_validation import PENALTIES, outcome_errors
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.score_tribe_clips import load_emotion_maps

ARMS = ("constant", "native", "fused", "cortex", "native-plus-fused", "native-plus-shuffled-fused")
COMPARISONS = (
    ("fused", "native"), ("fused", "cortex"), ("native-plus-fused", "native"),
    ("native-plus-fused", "native-plus-shuffled-fused"),
)


def read_dataset(study, captures, maps, *, survey):
    frozen = study / "frozen"
    protocol = json.loads((frozen / "protocol.json").read_bytes())
    original_receipt = study / "inference/inference.json"
    original = json.loads(original_receipt.read_bytes())
    audio_path = study / "narration/manifest.json"
    audio = json.loads(audio_path.read_bytes())
    proof = json.loads((captures / "inference.json").read_bytes())
    data = captures / "representations.npz"
    posts_path, ratings_path = frozen / "posts.json", frozen / "ratings.json"
    if (protocol["posts_sha256"] != sha256_file(posts_path)
            or protocol["ratings_sha256"] != sha256_file(ratings_path)
            or audio["posts_sha256"] != protocol["posts_sha256"]
            or original["manifest_sha256"] != sha256_file(audio_path)
            or proof["original_receipt_sha256"] != sha256_file(original_receipt)
            or proof["original_predictions_sha256"] != original["predictions_sha256"]
            or proof["checkpoint_sha256"] != original["checkpoint_sha256"]
            or proof["representations_sha256"] != sha256_file(data)):
        raise ValueError("Capture or source files differ from the frozen study")
    posts, labels = json.loads(posts_path.read_bytes()), json.loads(ratings_path.read_bytes())
    ids = [post["id"] for post in posts]
    with np.load(data, allow_pickle=False) as bundle:
        received = bundle["source_ids"].tolist()
        if (
            len(set(ids)) != len(ids) or len(received) != len(ids) or set(received) != set(ids)
            or set(ids) != set(labels) or set(ids) != set(audio["audio_sha256"])
            or set(bundle.files) != {"source_ids", *proof["arms"]}
        ):
            raise ValueError("Representations must match the study article IDs and declared layout")
        locations = {key: i for i, key in enumerate(received)}
        order = [locations[key] for key in ids]
        features = {key: bundle[key][order] for key in proof["arms"]}
    if any(x.shape != (len(ids), proof["arms"][key]) or not np.isfinite(x).all() for key, x in features.items()):
        raise ValueError("The capture needs a finite descriptor of each declared size per article")
    native = sorted(name for name in features if name.startswith("native_"))
    if not native or not {"fused", "cortex"} <= features.keys():
        raise ValueError("The capture must cover native, fused and cortical features")
    _, mask = load_emotion_maps(maps)
    features["cortex"] = features["cortex"][:, mask]
    if survey:
        targets = np.array([
            [labels[key]["mean_sharing_intention"] / 100, labels[key]["fraction_above_midpoint"]] for key in ids
        ])
        if not np.all((0 <= targets) & (targets <= 1)):
            raise ValueError("Expected valid sharing-intention ratings")
        groups = np.array([post["topic"] for post in posts])
    else:
        targets = np.log1p(np.array([[labels[key]["logged_shares"]] for key in ids], dtype=float))
        groups = np.full(len(ids), "recorded")
    return features, targets, groups, {
        "articles": len(posts), "rated_responses": sum(labels[key].get("n_raters", 0) for key in ids),
        "native": native, "capture_receipt_sha256": sha256_file(captures / "inference.json"),
        "checkpoint_sha256": proof["checkpoint_sha256"], "max_cortical_replay_delta": proof["max_cortical_replay_delta"],
    }


def design(blocks, fit, held):
    x, y = standardize(blocks, fit, held)
    # Equal aggregate feature variance for all arms, independent of how many blocks they use.
    scale = np.sqrt(len(blocks))
    return x / scale, y / scale


def errors(answers, expected, survey):
    if survey:
        return outcome_errors(answers.clip(0, 1), expected)
    return np.abs(answers.reshape(expected.shape) - expected)


def predict(blocks, targets, train, test, groups, survey):
    names = np.unique(groups[train])
    splits = (
        [(train[groups[train] != name], train[groups[train] == name]) for name in names]
        if len(names) > 1 else
        [(train[a], train[b]) for a, b in KFold(4, shuffle=True, random_state=33).split(train)]
    )
    losses = np.zeros((len(PENALTIES), targets.shape[1]))
    for fit, hold in splits:
        x, y = design(blocks, fit, hold)
        for i, penalty in enumerate(PENALTIES):
            values = Ridge(alpha=penalty, solver="cholesky").fit(x, targets[fit]).predict(y)
            losses[i] += errors(values, targets[hold], survey).sum(axis=0)
    alpha = np.asarray(PENALTIES)[losses.argmin(axis=0)]
    x, y = design(blocks, train, test)
    return Ridge(alpha=alpha, solver="cholesky").fit(x, targets[train]).predict(y), alpha.tolist()


def shuffle_index(groups, train, test, seed):
    rng = np.random.default_rng(seed)
    index = np.arange(len(groups))
    for partition in (train, test):
        for group in sorted(set(groups[partition])):
            members = rng.permutation(partition[groups[partition] == group])
            index[members] = np.roll(members, 1)
    return index


def evaluate(features, targets, groups, splits, survey):
    native = [features[key] for key in sorted(features) if key.startswith("native_")]
    metric = ("intent_mae_points", "above_midpoint_brier") if survey else ("log_shares_mae",)
    by_arm = {name: [] for name in ARMS}
    rankings = {name: [] for name in ARMS if name != "constant"}
    penalties, assessed_groups = [], []
    for i, (train, test) in enumerate(splits):
        fused = features["fused"]
        shuffled = fused[shuffle_index(groups, train, test, 33 + i)]
        models = {
            "native": native, "fused": [fused], "cortex": [features["cortex"]],
            "native-plus-fused": [*native, fused], "native-plus-shuffled-fused": [*native, shuffled],
        }
        baseline = np.median(targets[train], axis=0)
        if survey:
            baseline[1] = targets[train, 1].mean()
        by_arm["constant"].append(errors(np.tile(baseline, (len(test), 1)), targets[test], survey))
        chosen = {}
        for name, blocks in models.items():
            guess, chosen[name] = predict(blocks, targets, train, test, groups, survey)
            by_arm[name].append(errors(guess, targets[test], survey))
            prediction = guess.reshape(len(test), targets.shape[1])
            score = rank_correlation(prediction[:, 0], targets[test, 0])
            if score is not None:
                rankings[name].append((len(test), score))
        penalties.append(chosen)
        assessed_groups.extend(groups[test])
    values = {name: np.concatenate(losses) for name, losses in by_arm.items()}
    assessed_groups = np.asarray(assessed_groups)
    rng = np.random.default_rng(34)
    indices = []
    for group in sorted(set(assessed_groups)):
        chunk = np.flatnonzero(assessed_groups == group)
        indices.append(chunk[rng.integers(len(chunk), size=(4000, len(chunk)))])
    sample = np.concatenate(indices, axis=1)
    comparisons = {}
    for name, base in COMPARISONS:
        delta = values[name] - values[base]
        bounds = np.quantile(delta[sample].mean(axis=1), (0.025, 0.975), axis=0)
        comparisons[f"{name} minus {base}"] = {
            key: {"delta": float(delta[:, j].mean()), "approx_95pct_interval": bounds[:, j].tolist()}
            for j, key in enumerate(metric)
        }
    return {
        "evaluated_articles": len(assessed_groups),
        "overall": {name: dict(zip(metric, rows.mean(axis=0).tolist(), strict=True)) for name, rows in values.items()},
        "within_test_fold_spearman": {
            name: (sum(size * score for size, score in scores) / sum(size for size, _ in scores) if scores else None)
            for name, scores in rankings.items()
        },
        "paired_differences": comparisons,
        "penalties": penalties,
    }


def run(uploads, root, maps, fresh):
    names = ("pooled-sharing-validation", "recorded-sharing-validation")
    historical = [read_dataset(uploads / name, root / name, maps, survey=i == 0) for i, name in enumerate(names)]
    (features, labels, groups, survey_metadata), (audio, shares, recorded_group, recorded_metadata) = historical
    report = {
        "input_receipts": dict(zip(names, (survey_metadata, recorded_metadata), strict=True)),
        "historical_topic_transfer": evaluate(features, labels, groups, (
            (np.flatnonzero(groups != topic), np.flatnonzero(groups == topic)) for topic in sorted(set(groups))
        ), survey=True),
        "historical_logged_shares": evaluate(
            audio, shares, recorded_group, KFold(5, shuffle=True, random_state=33).split(shares), survey=False,
        ),
    }
    if fresh is not None:
        new_x, new_y, new_groups, new_metadata = read_dataset(fresh, fresh / "representations", maps, survey=True)
        if (new_metadata["checkpoint_sha256"] != survey_metadata["checkpoint_sha256"]
                or new_x.keys() != features.keys() or set(new_groups) & set(groups)):
            raise ValueError("The independent holdout needs matched features and distinct topics")
        combined = {key: np.concatenate((block, new_x[key])) for key, block in features.items()}
        targets = np.concatenate((labels, new_y))
        all_groups = np.concatenate((groups, new_groups))
        train, test = np.arange(len(labels)), np.arange(len(labels), len(targets))
        report["input_receipts"]["fresh_survey"] = new_metadata
        report["independent_survey_transfer"] = evaluate(combined, targets, all_groups, [(train, test)], survey=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("uploads", "root", "maps", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    protocol = {
        "primary_endpoint": "Held-out fresh survey MAE; native plus fused versus native and shuffled-fused controls.",
        "other_endpoints": "Fused versus native or cortex alone, sharing threshold Brier, within-fold rank correlation, and historical log-share MAE.",
        "model": "Ridge, equal aggregate feature-block variance, regularization chosen on fit articles only.",
        "representations": "Identical captured audio/text events; all features averaged over the kept 1-second segments.",
        "raters": "Independent news studies. Human sharing judgments for our pre-resolution market clips are unavailable.",
        "fresh_transfer": "Fit the earlier climate/health survey and evaluate an unused COVID news cohort.",
        "controls": "Shuffle the fused vectors only within each topic and separately inside fit and test folds.",
    }
    write_json(args.output / "protocol.json", protocol)
    report = run(args.uploads, args.root, args.maps, args.fresh)
    write_json(args.output / "report.json", {"protocol": protocol, **report})
