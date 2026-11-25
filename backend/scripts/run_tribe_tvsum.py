"""Test the incremental value of TRIBE on ratings of original video segments."""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from cache_tribe_fusion import predict_representations
from run_tribe_clips import N_VERTICES, VISION_REPO, VISION_REVISION, sha256_file, write_json
from run_tribe_validation import configure_environment

ARCHIVE_SHA = "407d340bcd06fdc6d17374ebe6760b4a96816bcace228559c8283d9fb2520dea"
CHECKPOINT_SHA = "9c79ffff6b642b7b0c71d558c935fb3fa33f2788bfb509feead94fafbba2f321"
WINDOW = 3
WINDOWS = 4
PER_CATEGORY = 2
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
SHUFFLES = 12


def stable_key(value):
    return sha256(f"prescience-tvsum-v1:{value}".encode()).hexdigest()


def prepare(dataset: Path, output: Path, root: Path, exclude: Path | None = None):
    from imageio_ffmpeg import read_frames

    if sha256_file(dataset.parent / "tvsum50.tgz") != ARCHIVE_SHA:
        raise ValueError("Expected the pinned TVSum v1.1 archive")
    configure_environment(root)
    output.mkdir(exist_ok=False)
    clips = output / "clips"
    clips.mkdir()
    previous = json.loads(exclude.read_bytes())["videos"] if exclude else ()
    excluded = {row["video_id"] for row in previous}
    per_category = 1 if exclude else PER_CATEGORY
    groups = defaultdict(list)
    with (dataset / "data/ydata-tvsum50-info.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            groups[row["category"]].append(row["video_id"])
    picks = []
    for category, candidates in sorted(groups.items()):
        eligible = 0
        for video_id in sorted(candidates, key=stable_key):
            if video_id in excluded:
                continue
            original = dataset / "video" / f"{video_id}.mp4"
            frames = read_frames(str(original))
            try:
                info = next(frames)
            finally:
                frames.close()
            fps, seconds = info["fps"], info["duration"]
            if not info["audio_codec"] or seconds < 45:
                continue
            offset_hash = int(stable_key(f"offset:{video_id}")[:8], 16) / 2**32
            start = int((0.25 + 0.5 * offset_hash) * (seconds - WINDOW * WINDOWS))
            file = clips / f"{video_id}.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", str(start), "-i", str(original),
                "-t", str(WINDOW * WINDOWS), "-map", "0:v:0", "-map", "0:a:0",
                "-vf", "scale=-2:256", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
                "-c:a", "aac", "-ar", "32000", "-ac", "1", "-threads", "2", str(file),
            ], check=True)
            picks.append({"video_id": video_id, "category": category, "start": start, "fps": fps,
                          "sha256": sha256_file(file), "fold": eligible})
            eligible += 1
            if eligible == per_category:
                break
        if eligible != per_category:
            raise ValueError(f"Insufficient audio-video sources in {category}")
    manifest = {"archive_sha256": ARCHIVE_SHA, "window_seconds": WINDOW, "windows_per_video": WINDOWS,
                "videos": picks, "excluded_manifest_sha256": sha256_file(exclude) if exclude else None}
    write_json(output / "manifest.json", manifest)
    annotations = defaultdict(list)
    selected = {row["video_id"] for row in picks}
    with (dataset / "data/ydata-tvsum50-anno.tsv").open() as stream:
        for video_id, _, values in csv.reader(stream, delimiter="\t"):
            if video_id in selected:
                annotations[video_id].append(np.fromstring(values, dtype=int, sep=","))
    ratings = {}
    for row in picks:
        video_id, start, fps = (row[key] for key in ("video_id", "start", "fps"))
        labels = np.stack(annotations[video_id])
        ends = np.rint(fps * (start + np.arange(WINDOWS + 1) * WINDOW)).astype(int)
        if labels.shape[0] != 20 or ends[-1] > labels.shape[1] or not np.isin(labels, np.arange(1, 6)).all():
            raise ValueError(f"Expected complete 1–5 ratings aligned to video {video_id}")
        ratings[video_id] = [float(labels[:, a:b].mean()) for a, b in zip(ends[:-1], ends[1:], strict=True)]
    write_json(output / "ratings.json", ratings)
    print(f"Prepared {len(picks)} label-blind excerpts.", flush=True)


def infer(study: Path, root: Path):
    configure_environment(root)
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from tribev2 import TribeModel
    from tribev2.demo_utils import get_audio_and_text_events

    weights = root / "weights/tribev2"
    checkpoint = sha256_file(weights / "best.ckpt")
    if checkpoint != CHECKPOINT_SHA or Path(snapshot_download(VISION_REPO, local_files_only=True)).name != VISION_REVISION:
        raise ValueError("The TRIBE checkpoint or video backbone differs from the frozen experiment")
    torch.manual_seed(33)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    model = TribeModel.from_pretrained(
        weights, cache_folder=study / "features", device="cuda",
        config_update={"infra.folder": str(study / "infra"), "data.num_workers": 0,
                       "data.batch_size": 1, "data.video_feature.image.batch_size": 4},
    )
    manifest_path = study / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    tables = []
    for row in manifest["videos"]:
        video_id = row["video_id"]
        file = study / "clips" / f"{video_id}.mp4"
        if sha256_file(file) != row["sha256"]:
            raise ValueError(f"Excerpt differs from its manifest for {video_id}")
        event = {"type": "Video", "filepath": str(file), "start": 0, "timeline": video_id, "subject": "default"}
        table = get_audio_and_text_events(pd.DataFrame([event]), audio_only=True)
        if set(table["type"]) != {"Video", "Audio"}:
            raise ValueError(f"Expected original video and audio for {video_id}")
        tables.append(table)
    values, segments, layout = predict_representations(model, tables, N_VERTICES, "cortex")
    if not np.isfinite(values).all() or {"native_audio", "native_video", "cortex"} - layout.keys():
        raise ValueError(f"Expected matched audio, video, and cortical features, found {layout}")
    outputs = defaultdict(list)
    for i, segment in enumerate(segments):
        if segment.duration != 1.0 or not float(segment.start).is_integer():
            raise ValueError("The pilot expects one-second TRIBE samples")
        outputs[(segment.timeline, int(segment.start))].append(values[i])
    arrays = []
    ids = [row["video_id"] for row in manifest["videos"]]
    for video_id in ids:
        rows = [outputs[(video_id, t)] for t in range(WINDOW * WINDOWS)]
        if any(len(row) != 1 for row in rows):
            raise ValueError(f"Missing or repeated sample in {video_id}")
        arrays.append(np.stack([row[0] for row in rows]).reshape(WINDOWS, WINDOW, -1).mean(axis=1))
    blocks = np.split(np.asarray(arrays), np.cumsum(list(layout.values()))[:-1], axis=-1)
    bundle = study / "representations.npz"
    np.savez_compressed(bundle, video_ids=np.asarray(ids), **dict(zip(layout, blocks, strict=True)))
    write_json(study / "inference.json", {"checkpoint_sha256": checkpoint, "video_revision": VISION_REVISION,
                                         "manifest_sha256": sha256_file(manifest_path), "layout": layout,
                                         "representations_sha256": sha256_file(bundle)})


def kernels(arrays, fit, test):
    train, held = [], []
    for block in arrays:
        origin = block[fit].mean(axis=0)
        scale = np.sqrt(np.square(block[fit] - origin).mean())
        if not scale:
            continue
        left = (block[fit] - origin) / scale / np.sqrt(block.shape[1])
        right = (block[test] - origin) / scale / np.sqrt(block.shape[1])
        train.append(left @ left.T)
        held.append(right @ left.T)
    return np.mean(train, axis=0), np.mean(held, axis=0)


def evaluate_arm(inputs, y, splits, video):
    from scipy.stats import spearmanr
    from sklearn.model_selection import GroupKFold

    prediction = np.full(len(y), np.nan)
    penalties = []
    for train, test in splits:
        losses = np.zeros(len(PENALTIES))
        for a, b in GroupKFold(4).split(train, groups=video[train]):
            gram, cross = kernels(inputs, train[a], train[b])
            for i, penalty in enumerate(PENALTIES):
                answer = cross @ np.linalg.solve(gram + penalty * np.eye(len(a)), y[train[a]])
                losses[i] += np.abs(answer - y[train[b]]).sum()
        penalty = PENALTIES[losses.argmin()]
        penalties.append(penalty)
        gram, cross = kernels(inputs, train, test)
        prediction[test] = cross @ np.linalg.solve(gram + penalty * np.eye(len(train)), y[train])
    scored = np.isfinite(prediction)
    predicted = prediction[scored].reshape(-1, WINDOWS)
    expected_rows = y[scored].reshape(-1, WINDOWS)
    errors = np.abs(predicted - expected_rows).mean(axis=1)
    ranking = [
        float(spearmanr(expected, estimated).statistic) if np.ptp(expected) and np.ptp(estimated) else 0.0
        for expected, estimated in zip(expected_rows, predicted, strict=True)
    ]
    return {"video_mae": errors.tolist(), "video_spearman": ranking, "training_penalties": penalties,
            "held_out_predictions": predicted.tolist()}


def load_study(study: Path):
    receipt = json.loads((study / "inference.json").read_bytes())
    manifest_path = study / "manifest.json"
    bundle = study / "representations.npz"
    if (receipt["manifest_sha256"] != sha256_file(manifest_path)
            or receipt["representations_sha256"] != sha256_file(bundle)):
        raise ValueError("The cached outputs changed")
    manifest = json.loads(manifest_path.read_bytes())
    ratings_path = study / "ratings.json"
    ratings = json.loads(ratings_path.read_bytes())
    rows = manifest["videos"]
    ids = [row["video_id"] for row in rows]
    with np.load(bundle, allow_pickle=False) as cache:
        if ids != cache["video_ids"].tolist():
            raise ValueError("Feature order disagrees with the frozen video IDs")
        modalities = {name: np.asarray(cache[name], dtype=np.float64)
                      for name in ("native_audio", "native_video", "cortex", "fused")}
    ratings = np.array([ratings[key] for key in ids], dtype=float)
    if not np.isfinite(ratings).all() or ratings.shape != (len(ids), WINDOWS) or any(
        item.ndim != 3 or item.shape[:2] != ratings.shape or not np.isfinite(item).all() for item in modalities.values()
    ):
        raise ValueError("Every original video needs the same finite rating and feature windows")
    return manifest, receipt, ratings, modalities


def score(study: Path, training: Path | None = None, output: Path | None = None):
    manifest, receipt, y, modalities = load_study(study)
    rows = manifest["videos"]
    ids = [row["video_id"] for row in rows]
    training_receipt = None
    if training is None:
        fold = np.repeat([row["fold"] for row in rows], WINDOWS)
        splits = [(np.flatnonzero(fold != fold_id), np.flatnonzero(fold == fold_id)) for fold_id in sorted(set(fold))]
    else:
        previous, training_receipt, earlier_y, earlier = load_study(training)
        if (set(ids) & {row["video_id"] for row in previous["videos"]}
                or manifest["excluded_manifest_sha256"] != training_receipt["manifest_sha256"]
                or any(receipt[key] != training_receipt[key] for key in ("checkpoint_sha256", "layout", "video_revision"))):
            raise ValueError("Transfer evaluation requires disjoint clips and the same feature extractor")
        fits = earlier_y.size
        y = np.concatenate((earlier_y, y))
        modalities = {key: np.concatenate((earlier[key], item)) for key, item in modalities.items()}
        splits = [(np.arange(fits), np.arange(fits, y.size))]
    # TVSum scores are relative within the original video.
    y = (y - y.mean(axis=1, keepdims=True)).ravel()
    video = np.repeat(np.arange(len(y) // WINDOWS), WINDOWS)
    rng = np.random.default_rng(4221)
    centered = {key: block - block.mean(axis=1, keepdims=True) for key, block in modalities.items()}
    features = {key: block.reshape(len(y), -1) for key, block in centered.items()}
    position = np.tile(np.arange(WINDOWS), len(video) // WINDOWS).reshape(-1, 1)
    basic = [features["native_audio"], features["native_video"], position]
    arms = {"media": basic, "media_plus_cortex": [*basic, features["cortex"]],
            "media_plus_fusion": [*basic, features["fused"]]}
    results = {name: evaluate_arm(blocks, y, splits, video) for name, blocks in arms.items()}
    shuffles = []
    for _ in range(SHUFFLES):
        rotated = np.stack([np.roll(item, rng.integers(1, WINDOWS), axis=0) for item in centered["cortex"]])
        shuffles.append(evaluate_arm([*basic, rotated.reshape(len(y), -1)], y, splits, video))
    results["media_plus_shuffled"] = {
        key: np.mean([row[key] for row in shuffles], axis=0).tolist() for key in ("video_mae", "video_spearman")
    }
    for row in results.values():
        row.update(mae=float(np.mean(row["video_mae"])), mean_video_spearman=float(np.mean(row["video_spearman"])))
    picks = rng.integers(0, len(ids), size=(4000, len(ids)))
    differences = {}
    for base in ("media", "media_plus_shuffled"):
        differences[base] = {}
        for metric in ("video_mae", "video_spearman"):
            delta = np.asarray(results["media_plus_cortex"][metric]) - np.asarray(results[base][metric])
            differences[base][metric] = {"delta": float(delta.mean()), "paired_video_bootstrap_95_interval":
                                         np.quantile(delta[picks].mean(axis=1), (0.025, 0.975)).tolist()}
    gate = all(row["video_spearman"]["delta"] >= 0.05
               and row["video_spearman"]["paired_video_bootstrap_95_interval"][0] > 0
               for row in differences.values())
    result = {
        "design": "Exploratory comparison on original TVSum audio-video excerpts. Split by whole video, "
                  "balanced by category, with window position in every arm. The control averages "
                  "12 within-video rotations of the cortical windows.",
        "target": "Human summary importance, relative within the video. Mean of 20 annotators per segment.",
        "videos": ids, "windows": len(ids) * WINDOWS, "ratings_sha256": sha256_file(study / "ratings.json"),
        "inference": receipt, "training_inference": training_receipt, "results": results,
        "paired_cortex_delta": differences, "rank_gate_passed": gate,
        "replay_readouts": {key: dict(zip(ids, data["held_out_predictions"], strict=True)) for key, data in
                            (("media", results["media"]), ("tribe", results["media_plus_cortex"]),
                             ("shuffled", shuffles[0]))},
    }
    write_json(output if output is not None else study / "report.json", result)
    print(json.dumps({key: {metric: row[metric] for metric in ("mae", "mean_video_spearman")}
                      for key, row in results.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "infer", "score"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--tribe-root", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--exclude", type=Path, help="Earlier excerpt manifest for the fresh-video transfer test")
    parser.add_argument("--training", type=Path, help="Use this dataset only to fit scores for the study excerpts")
    parser.add_argument("--output", type=Path, help="Alternate scoring output path")
    args = parser.parse_args()
    if args.phase != "score" and args.tribe_root is None:
        parser.error("--tribe-root is required for media preparation and inference")
    if args.phase == "prepare":
        if args.dataset is None:
            parser.error("--dataset is required for preparation")
        prepare(args.dataset, args.study, args.tribe_root, args.exclude)
    elif args.phase == "infer":
        infer(args.study, args.tribe_root)
    else:
        score(args.study, args.training, args.output)
