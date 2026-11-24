"""Test whether pooled TRIBE improves prediction of human broadcast-share intent."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_post_affect import AXES, read_features, read_study, standardize
from scripts.run_tribe_clips import sha256_file, write_json

CONTENT = ("bert", "words", "narration", "speech")
AROUSAL_CONTENT = ("bert", "words", "narration")
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
METRICS = ("intent_mae_points", "above_midpoint_brier")
MODELS = {
    "direct": CONTENT,
    "direct-plus-source-arousal": (*CONTENT, "source-arousal"),
    "direct-plus-pooled-arousal": (*CONTENT, "source-arousal", "neural-arousal"),
    "direct-plus-shuffled-arousal": (*CONTENT, "source-arousal", "shuffled-arousal"),
    "direct-plus-pooled-cortex": (*CONTENT, "cortex"),
    "direct-plus-shuffled-cortex": (*CONTENT, "shuffled-cortex"),
}
CONTRASTS = (
    ("direct-plus-pooled-arousal", "direct-plus-source-arousal"),
    ("direct-plus-pooled-arousal", "direct-plus-shuffled-arousal"),
    ("direct-plus-pooled-cortex", "direct"),
    ("direct-plus-pooled-cortex", "direct-plus-shuffled-cortex"),
)


def outcome_errors(estimate, actual):
    intent = 100.0 * np.abs(estimate[:, 0] - actual[:, 0])
    p, positive_fraction = estimate[:, 1], actual[:, 1]
    brier = positive_fraction * (1.0 - p) ** 2 + (1.0 - positive_fraction) * p ** 2
    return np.column_stack((intent, brier))


def predict_sharing(blocks, targets, train, evaluation):
    costs = np.zeros((len(PENALTIES), targets.shape[1]))
    for fit, check in KFold(n_splits=4, shuffle=True, random_state=33).split(train):
        x, y = standardize(blocks, train[fit], train[check])
        for i, penalty in enumerate(PENALTIES):
            model = Ridge(alpha=penalty, solver="cholesky").fit(x, targets[train[fit]])
            estimate = model.predict(y).clip(0, 1)
            costs[i] += outcome_errors(estimate, targets[train[check]]).sum(axis=0)
    chosen = np.asarray(PENALTIES)[costs.argmin(axis=0)]
    x, y = standardize(blocks, train, evaluation)
    model = Ridge(alpha=chosen, solver="cholesky").fit(x, targets[train])
    return model.predict(y).clip(0, 1), chosen.tolist()


def pooled_arousal_features(share_blocks, pilot, maps):
    frozen = pilot / "frozen-reviewed"
    audio = pilot / "narration"
    inference = pilot / "inference"
    _, posts, labels = read_study(frozen, audio)
    report = json.loads((pilot / "report.json").read_bytes())
    if report["inference_sha256"] != sha256_file(inference / "inference.json"):
        raise ValueError("The original pilot report must match the frozen iNews inference receipt")
    dataset = {
        name: np.concatenate((values, share_blocks[name]))
        for name, values in read_features(posts, audio, inference, maps).items()
    }
    train = np.array([i for i, row in enumerate(posts) if labels.get(row["id"], {}).get("split") == "development"])
    test = np.arange(len(posts), len(dataset["cortex"]))
    arousal = np.array([labels[posts[i]["id"]]["arousal"] for i in train])
    predictions = []
    for model_name, names in (("source", AROUSAL_CONTENT), ("source-plus-tribe", (*AROUSAL_CONTENT, "cortex"))):
        x, y = standardize([dataset[name] for name in names], train, test)
        alpha = report["selected_penalties"][model_name][AXES.index("arousal")]
        model = Ridge(alpha=alpha, solver="cholesky").fit(x, arousal)
        predictions.append(model.predict(y).clip(1, 7))
    source, pooled = predictions
    return source.reshape(-1, 1), (pooled - source).reshape(-1, 1)


def intervals(difference, topics):
    """Bootstrap article-level errors while retaining the two directions."""
    rng = np.random.default_rng(33)
    replicates = []
    for topic in sorted(set(topics)):
        deltas = difference[topics == topic]
        choices = rng.integers(len(deltas), size=(4_000, len(deltas)))
        replicates.append(deltas[choices].mean(axis=1))
    bounds = np.quantile(np.mean(replicates, axis=0), (0.025, 0.975), axis=0)
    return {
        label: {"delta": float(difference[:, i].mean()), "approx_95pct_interval": bounds[:, i].tolist()}
        for i, label in enumerate(METRICS)
    }


def run(study, pilot, maps, protocol):
    frozen, audio = study / "frozen", study / "narration"
    origin = json.loads((frozen / "protocol.json").read_bytes())
    receipt = json.loads((audio / "manifest.json").read_bytes())
    posts_path, labels_path = frozen / "posts.json", frozen / "ratings.json"
    if (origin["posts_sha256"] != sha256_file(posts_path) or origin["ratings_sha256"] != sha256_file(labels_path)
            or receipt["posts_sha256"] != origin["posts_sha256"]):
        raise ValueError("Ratings or narrated stimuli differ from the frozen study")
    posts, labels = json.loads(posts_path.read_bytes()), json.loads(labels_path.read_bytes())
    ids = [post["id"] for post in posts]
    topics = np.array([post["topic"] for post in posts])
    if len(ids) != len(set(ids)) or set(ids) != labels.keys() or set(topics) != {"health", "climate"}:
        raise ValueError("Expected one rating aggregate per unique health or climate article")
    new_receipt = json.loads((study / "inference/inference.json").read_bytes())
    old_receipt = json.loads((pilot / "inference/inference.json").read_bytes())
    for key in ("checkpoint_sha256", "checkpoint_config_sha256", "source_commit"):
        if new_receipt[key] != old_receipt[key]:
            raise ValueError(f"iNews arousal probe and sharing study need the same TRIBE configuration ({key})")
    targets = np.array([
        [labels[key]["mean_sharing_intention"] / 100, labels[key]["fraction_above_midpoint"]] for key in ids
    ])
    if not np.all((0 <= targets) & (targets <= 1)):
        raise ValueError("Study targets must be finite and scaled to 0–1")

    speech_path = study / "speech-scores.json"
    speech = json.loads(speech_path.read_bytes())
    if (speech["manifest_sha256"] != sha256_file(audio / "manifest.json") or speech["scores"].keys() != labels.keys()):
        raise ValueError("Speech results did not score exactly the frozen waveforms")
    blocks = read_features(posts, audio, study / "inference", maps)
    blocks["speech"] = np.array([
        [speech["scores"][key][name] for name in ("arousal", "dominance", "valence")] for key in ids
    ])
    if not np.isfinite(blocks["speech"]).all():
        raise ValueError("Expected finite speech features")
    blocks["source-arousal"], blocks["neural-arousal"] = pooled_arousal_features(blocks, pilot, maps)
    rng = np.random.default_rng(33)
    shuffled = np.arange(len(ids))
    for topic in sorted(set(topics)):
        group = np.flatnonzero(topics == topic)
        order = rng.permutation(group)
        shuffled[order] = np.roll(order, 1)
    blocks["shuffled-arousal"] = blocks["neural-arousal"][shuffled]
    blocks["shuffled-cortex"] = blocks["cortex"][shuffled]

    guesses = {name: np.empty_like(targets) for name in ("constant", *MODELS)}
    fits = {}
    for topic in sorted(set(topics)):
        train, test = np.flatnonzero(topics != topic), np.flatnonzero(topics == topic)
        guesses["constant"][test] = [np.median(targets[train, 0]), targets[train, 1].mean()]
        fits[topic] = {}
        for name, features in MODELS.items():
            guesses[name][test], fits[topic][name] = predict_sharing(
                [blocks[feature] for feature in features], targets, train, test,
            )
    errors = {name: outcome_errors(guess, targets) for name, guess in guesses.items()}
    return {
        "protocol": protocol,
        "study_protocol_sha256": sha256_file(frozen / "protocol.json"),
        "inference_sha256": sha256_file(study / "inference/inference.json"),
        "speech_sha256": sha256_file(speech_path),
        "arousal_calibration_sha256": sha256_file(pilot / "report.json"),
        "counts": {
            topic: {"articles": int(sum(topics == topic)),
                    "ratings": sum(labels[key]["n_raters"] for key, row_topic in zip(ids, topics, strict=True)
                                   if row_topic == topic)}
            for topic in sorted(set(topics))
        },
        "overall": {name: dict(zip(METRICS, scores.mean(axis=0).tolist(), strict=True)) for name, scores in errors.items()},
        "by_held_out_topic": {
            topic: {
                name: dict(zip(METRICS, scores[topics == topic].mean(axis=0).tolist(), strict=True))
                for name, scores in errors.items()
            }
            for topic in sorted(set(topics))
        },
        "paired_differences": {
            f"{name} minus {base}": intervals(errors[name] - errors[base], topics) for name, base in CONTRASTS
        },
        "selected_penalties": fits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "pilot", "maps", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    plan = {
        "primary": "Test pooled TRIBE residual arousal vs the matched source-arousal condition on unseen topics.",
        "secondary": "Train directly on the pooled cortical pattern and compare with source features alone.",
        "direct_audio": "Same pinned audEERING speaker features as the prior pilot.",
        "regularization": PENALTIES,
        "tuning": "Four-fold article split entirely within the training topic.",
        "control": "One deterministic within-topic derangement, preserving source features and labels.",
        "uncertainty": "Paired article-level bootstrap within each held-out topic.",
        "models": MODELS,
    }
    write_json(args.output / "protocol.json", plan)
    write_json(args.output / "report.json", run(args.study, args.pilot, args.maps, plan))
