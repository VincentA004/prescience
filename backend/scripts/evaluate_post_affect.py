"""Evaluate reader-rated affect on unseen news posts and prepare Kalshi transfer scores."""

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_neural_memory import _text_features
from scripts.run_tribe_clips import N_VERTICES, sha256_file, write_json
from scripts.score_tribe_clips import load_emotion_maps

AXES = ("valence", "arousal")
MODELS = {
    "narration": ("narration",),
    "source": ("bert", "words", "narration"),
    "tribe": ("cortex",),
    "source-plus-tribe": ("bert", "words", "narration", "cortex"),
}


def narration_features(path, text, seconds):
    wave = np.frombuffer(subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000",
        "-f", "f32le", "-",
    ]), dtype="<f4")
    frames = wave[:len(wave) // 512 * 512].reshape(-1, 512)
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(512), axis=1)).mean(axis=0)
    return [seconds, len(text.split()), *[np.log1p(band.mean()) for band in np.array_split(spectrum, 16)]]


def read_features(posts, audio, inference, maps):
    manifest_path = audio / "manifest.json"
    frozen = json.loads(manifest_path.read_bytes())
    receipt = json.loads((inference / "inference.json").read_bytes())
    prediction_path = inference / "predictions.npz"
    ids = [item["id"] for item in posts]
    if (receipt["manifest_sha256"] != sha256_file(manifest_path)
            or receipt["predictions_sha256"] != sha256_file(prediction_path)
            or receipt["audio_sha256"] != frozen["audio_sha256"]
            or set(ids) != receipt["samples"].keys() or set(ids) != frozen["audio_sha256"].keys()):
        raise ValueError("Prediction receipt differs from the frozen audio or posts")
    with np.load(prediction_path, allow_pickle=False) as bundle:
        prediction_ids, means = bundle["source_ids"].tolist(), bundle["means"]
    if set(ids) != set(prediction_ids) or means.shape != (len(ids), N_VERTICES) or not np.isfinite(means).all():
        raise ValueError("Expected one finite cortical prediction per frozen post")
    _, mask = load_emotion_maps(maps)
    prediction_rows = dict(zip(prediction_ids, means, strict=True))
    cortex = np.stack([prediction_rows[key][mask] for key in ids])
    cortex -= cortex.mean(axis=1, keepdims=True)
    cortex /= np.maximum(np.linalg.norm(cortex, axis=1, keepdims=True), 1e-12)

    texts = {item["id"]: item["text"] for item in posts}
    vectors = _text_features(texts)
    hashes = HashingVectorizer(n_features=2048, ngram_range=(1, 2)).transform(texts.values()).toarray()
    narration = []
    for key in ids:
        path = audio / "audio" / f"{key}.flac"
        if sha256_file(path) != frozen["audio_sha256"][key]:
            raise ValueError(f"Narration changed for {key}")
        narration.append(narration_features(path, texts[key], receipt["samples"][key]["audio_seconds"]))
    return {
        "bert": np.stack([vectors[key] for key in ids]), "words": hashes,
        "narration": np.array(narration), "cortex": cortex,
    }


def standardize(blocks, train, evaluate):
    development, evaluation = [], []
    for block in blocks:
        values = block[train]
        center = values.mean(axis=0)
        delta = values - center
        scale = np.sqrt((delta ** 2).sum(axis=1).mean()) or 1.0
        development.append(delta / scale)
        evaluation.append((block[evaluate] - center) / scale)
    return np.column_stack(development), np.column_stack(evaluation)


def predict(blocks, targets, dates, train, evaluate, penalties):
    errors = np.zeros((len(penalties), len(AXES)))
    for fit, check in GroupKFold(n_splits=4).split(train, groups=dates[train]):
        x, y = standardize(blocks, train[fit], train[check])
        for i, penalty in enumerate(penalties):
            estimate = Ridge(alpha=penalty, solver="cholesky").fit(x, targets[train[fit]]).predict(y)
            errors[i] += np.abs(estimate.clip(1, 7) - targets[train[check]]).sum(axis=0)
    x, y = standardize(blocks, train, evaluate)
    selected = np.asarray(penalties)[errors.argmin(axis=0)]
    model = Ridge(alpha=selected, solver="cholesky").fit(x, targets[train])
    return model.predict(y).clip(1, 7), selected.tolist()


def paired_delta(error, reference, dates):
    delta = error - reference
    groups = np.unique(dates)
    clusters = [delta[dates == group] for group in groups]
    sampled = np.random.default_rng(33).integers(len(groups), size=(4_000, len(groups)))
    sums = np.stack([cluster.sum(axis=0) for cluster in clusters])
    sizes = np.array([len(cluster) for cluster in clusters])
    replicates = sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1, keepdims=True)
    intervals = np.quantile(replicates, (0.025, 0.975), axis=0)
    return {
        name: {"mae_delta": float(delta[:, i].mean()), "approx_95pct_interval": intervals[:, i].tolist()}
        for i, name in enumerate(AXES)
    }


def read_study(frozen, audio):
    protocol = json.loads((frozen / "protocol.json").read_bytes())
    posts_path, ratings_path = frozen / "posts.json", frozen / "ratings.json"
    if (protocol["posts_sha256"] != sha256_file(posts_path) or protocol["ratings_sha256"] != sha256_file(ratings_path)
            or json.loads((audio / "manifest.json").read_bytes())["posts_sha256"] != protocol["posts_sha256"]):
        raise ValueError("Stimuli or labels differ from the frozen protocol")
    posts = json.loads(posts_path.read_bytes())
    labels = json.loads(ratings_path.read_bytes())
    return protocol, posts, labels


def run(frozen, audio, inference, maps):
    protocol, posts, labels = read_study(frozen, audio)
    ids = [post["id"] for post in posts]
    train = np.array([i for i, key in enumerate(ids) if labels.get(key, {}).get("split") == "development"])
    test = np.array([i for i, key in enumerate(ids) if labels.get(key, {}).get("split") == "held-out"])
    transfer = np.array([i for i, key in enumerate(ids) if key not in labels])
    if not len(train) or not len(test) or not len(transfer) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique posts across development, held-out, and unlabeled transfer sets")
    targets = np.array([[labels.get(key, {}).get(axis, np.nan) for axis in AXES] for key in ids])
    dates = np.array([post["published_on"] for post in posts])
    weeks = np.array([date.fromisoformat(day).strftime("%G-W%V") for day in dates])
    blocks = read_features(posts, audio, inference, maps)
    evaluate = np.concatenate((test, transfer))
    estimates = {"constant": np.tile(np.median(targets[train], axis=0), (len(evaluate), 1))}
    penalties = {}
    for name, columns in MODELS.items():
        estimates[name], penalties[name] = predict(
            [blocks[column] for column in columns], targets, dates, train, evaluate, protocol["ridge_penalties"],
        )
    errors = {name: np.abs(values[:len(test)] - targets[test]) for name, values in estimates.items()}
    return {
        "protocol": protocol,
        "inference_sha256": sha256_file(inference / "inference.json"),
        "development_posts": len(train),
        "held_out_posts": len(test),
        "held_out_weeks": len(set(weeks[test])),
        "held_out_ratings": sum(labels[ids[i]]["n_raters"] for i in test),
        "mae": {name: dict(zip(AXES, values.mean(axis=0).tolist(), strict=True)) for name, values in errors.items()},
        "source_plus_tribe_minus_source": paired_delta(errors["source-plus-tribe"], errors["source"], weeks[test]),
        "selected_penalties": penalties,
        "unlabeled_kalshi_transfer": {
            ids[i]: {name: dict(zip(AXES, values[j].tolist(), strict=True)) for name, values in estimates.items()}
            for j, i in enumerate(transfer, start=len(test))
        },
        "status": "Exploratory news-post evaluation. Kalshi predictions have no viewer labels.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "audio", "inference", "maps", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    write_json(args.output, run(args.frozen, args.audio, args.inference, args.maps))
