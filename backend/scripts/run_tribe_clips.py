"""Cache timestamped TRIBE predictions from frozen clips on the 4090."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

VARIANTS = ("full", "audio_language")
VISION_REPO = "facebook/vjepa2-vitg-fpc64-256"
VISION_REVISION = "875c192b7b704b87d1e1d99345769632dd5f739a"
N_VERTICES = 20_484


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_manifest(raw: bytes) -> list[dict]:
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("clips"), list):
        raise ValueError("The clip manifest needs a clips array")
    clips = manifest["clips"]
    seen = set()
    hashes = set()
    roles = set()
    for row in clips:
        if not isinstance(row, dict):
            raise ValueError("Each clip must be an object")
        source_id, video, digest, role = (row.get(key) for key in ("source_id", "video", "sha256", "role"))
        if not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", source_id) or source_id in seen:
            raise ValueError("Each clip needs a distinct, filesystem-safe source_id")
        if not isinstance(video, str) or Path(video).is_absolute() or Path(video).suffix.lower() not in {
            ".mp4", ".avi", ".mkv", ".mov", ".webm",
        }:
            raise ValueError(f"Clip {source_id} needs a relative video filename")
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest) or digest in hashes:
            raise ValueError(f"Clip {source_id} needs a distinct SHA-256 digest")
        if role not in ("source", "neutral_baseline", "neutral_reference"):
            raise ValueError(f"Clip {source_id} needs role source, neutral_baseline, or neutral_reference")
        if role == "source" and (not isinstance(row.get("content"), str) or not row["content"].strip()):
            raise ValueError(f"Clip {source_id} needs the text actors will see in the source post")
        seen.add(source_id)
        hashes.add(digest)
        roles.add(role)
    if "source" not in roles or not roles & {"neutral_baseline", "neutral_reference"}:
        raise ValueError("Include at least one source and one separate neutral clip")
    return clips


def stage_clips(manifest: Path, expected_sha: str, output: Path) -> list[tuple[dict, Path]]:
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Clip manifest differs from the frozen SHA-256")
    clips = load_manifest(raw)
    recorded = output / "input-manifest.json"
    if recorded.exists() and recorded.read_bytes() != raw:
        raise ValueError("This output belongs to a different clip manifest")
    staged = []
    for row in clips:
        source = manifest.parent / row["video"]
        if sha256_file(source) != row["sha256"]:
            raise ValueError(f"Video differs from the manifest for {row['source_id']}")
        path = output / "assets" / row["source_id"] / (row["sha256"] + source.suffix.lower())
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            temp = path.with_suffix(".tmp")
            shutil.copyfile(source, temp)
            if sha256_file(temp) != row["sha256"]:
                raise ValueError(f"Video changed while staging {row['source_id']}")
            temp.replace(path)
        elif sha256_file(path) != row["sha256"]:
            raise ValueError(f"Cached video differs from the manifest for {row['source_id']}")
        staged.append((row, path))
    recorded.write_bytes(raw)
    return staged


def timeline_name(variant: str, source_id: str) -> str:
    return f"{variant}--{source_id}"


def run(manifest: Path, expected_sha: str, root: Path, output: Path) -> None:
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    # Absence of inference.json means there is no published prediction bundle.
    if (output / "inference.json").exists():
        raise ValueError("This output already contains a completed TRIBE inference")
    clips = stage_clips(manifest, expected_sha, output)

    os.environ["PATH"] = os.pathsep.join((str(root / "bin"), str(root / "tools/bin"), os.environ["PATH"]))
    os.environ.update(HF_HOME=str(root / "hf-cache"), TORCH_HOME=str(root / "torch-cache"),
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", MPLBACKEND="Agg",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")

    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from tribev2 import TribeModel

    if not torch.cuda.is_available():
        raise RuntimeError("Clip inference requires CUDA")
    torch.manual_seed(33)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    # NeuralSet accepts a Hub repo ID and resolves its default revision.
    vision_path = Path(snapshot_download(VISION_REPO, local_files_only=True))
    if vision_path.name != VISION_REVISION or not (vision_path / "model.safetensors").is_file():
        raise ValueError(f"Cache {VISION_REPO} at {VISION_REVISION} and set its offline main reference to that revision")
    checkpoint = root / "weights/tribev2"
    model = TribeModel.from_pretrained(
        checkpoint, cache_folder=output / "features", device="cuda",
        config_update={
            "infra.folder": str(output / "infra"), "data.num_workers": 0, "data.batch_size": 1,
            "data.video_feature.image.model_name": VISION_REPO, "data.video_feature.image.batch_size": 1,
        },
    )
    tables = []
    samples = {}
    index = {}
    for row, path in clips:
        source_id = row["source_id"]
        table = model.get_events_dataframe(video_path=str(path))
        counts = Counter(table["type"])
        if table["timeline"].nunique() != 1 or not all(counts[kind] for kind in ("Video", "Audio", "Word")):
            raise ValueError(f"Clip {source_id} must provide video, audio, and timed words")
        words = table.loc[table["type"] == "Word", ["text", "start", "duration"]]
        metadata = {"video_sha256": row["sha256"], "event_counts": dict(counts),
                    "timed_words": words.to_dict(orient="records"), "variants": {}}
        samples[source_id] = metadata
        for variant in VARIANTS:
            name = timeline_name(variant, source_id)
            selected = table if variant == "full" else table.loc[table["type"] != "Video"]
            tables.append(selected.assign(timeline=name))
            item = {"timeline": name, "segments": []}
            metadata["variants"][variant] = item
            index[name] = item["segments"]
        print(f"Prepared {source_id}: {counts['Word']} timed words", flush=True)

    predictions, segments = model.predict(pd.concat(tables, ignore_index=True), verbose=False)
    if predictions.shape != (len(segments), N_VERTICES) or not np.isfinite(predictions).all():
        raise ValueError("Expected finite TRIBE predictions aligned to fsaverage5 segments")
    timelines = np.asarray([segment.timeline for segment in segments])
    if set(timelines) != set(index):
        raise ValueError("Missing or unexpected clip prediction timelines")
    for segment in segments:
        start, duration = float(segment.start), float(segment.duration)
        if not np.isfinite([start, duration]).all() or duration <= 0:
            raise ValueError(f"Invalid prediction timestamp for {segment.timeline}")
        index[segment.timeline].append([start, duration])
    if any(len({start for start, _ in times}) != len(times) for times in index.values()):
        raise ValueError("Duplicate prediction segment timestamps")

    raw_path = output / "predictions.npz"
    with raw_path.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, timelines=timelines, predictions=predictions)
    raw_path.with_suffix(".tmp").replace(raw_path)
    write_json(output / "inference.json", {
        "manifest_sha256": expected_sha, "predictions_sha256": sha256_file(raw_path),
        "checkpoint_sha256": sha256_file(checkpoint / "best.ckpt"),
        "checkpoint_config_sha256": sha256_file(checkpoint / "config.yaml"),
        "vision_repo": VISION_REPO, "vision_revision": VISION_REVISION,
        "source_commit": subprocess.check_output(["git", "-C", str(root / "source"), "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(0), "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "elapsed_seconds": round(time.monotonic() - started, 2), "samples": samples,
    })
    print(f"Saved timestamped predictions for {len(clips)} clips in both variants", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tribe-root", type=Path, default=Path.home() / ".local/share/prescience-tribev2")
    args = parser.parse_args()
    run(args.manifest.resolve(), args.expected_sha, args.tribe_root.resolve(), args.output.resolve())
