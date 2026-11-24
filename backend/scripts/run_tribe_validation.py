"""Run one frozen readout-validation split in the RTX 4090 TRIBE environment.

English gTTS and the official WhisperX arguments match the text smoke test.
WhisperX processes a group at once to share model loading. TRIBE's standard
audio event builder consumes one transcript at a time so context starts fresh
for each text. The resulting timelines share one TRIBE prediction call.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _audio_files(rows, output):
    from gtts import gTTS
    import soundfile

    def synthesize(stimulus):
        source_id, text = stimulus
        path = output / f"{source_id}.mp3"
        if not path.exists():
            temporary = path.with_suffix(".mp3.tmp")
            for attempt in range(3):
                try:
                    gTTS(text, lang="en", timeout=30).save(str(temporary))
                    soundfile.info(temporary)
                    temporary.replace(path)
                    break
                except (OSError, RuntimeError):
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
        return path

    stimuli = [(f"{row['id']}-{kind}", row[kind]) for row in rows for kind in ("target", "neutral")]
    with ThreadPoolExecutor(max_workers=4) as workers:
        return list(workers.map(synthesize, stimuli))


def _transcribe(files, output):
    import pandas as pd

    missing = [file for file in files if not (output / f"{file.stem}.json").is_file()]
    if missing:
        subprocess.run(
            ["uvx", "whisperx", *map(str, missing), "--model", "large-v3", "--language", "en",
             "--device", "cuda", "--compute_type", "float16", "--batch_size", "16", "--align_model",
             "WAV2VEC2_ASR_LARGE_LV60K_960H", "--output_dir", str(output), "--output_format", "json"],
            check=True,
        )
    for file in files:
        transcript = json.loads((output / f"{file.stem}.json").read_text(encoding="utf-8"))
        words = [
            {"text": word["word"].replace('"', ""), "start": word["start"],
             "duration": word["end"] - word["start"], "sequence_id": number,
             "sentence": segment["text"].replace('"', "")}
            for number, segment in enumerate(transcript["segments"])
            for word in segment["words"] if "start" in word
        ]
        if not words:
            raise ValueError(f"No timed words for {file.stem}")
        pd.DataFrame(words).to_csv(file.with_suffix(".tsv"), sep="\t", index=False)


def run(manifest, expected_hash, root, output):
    content = manifest.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError("Manifest differs from the frozen inputs")
    rows = [json.loads(line) for line in content.splitlines()]
    ids = [row["id"] for row in rows]
    if len(ids) != 18 or len(set(ids)) != 18 or any(not re.fullmatch(r"[a-z]+-\d\d", item) for item in ids):
        raise ValueError("A split needs 18 distinct pair IDs")
    output.mkdir(parents=True, exist_ok=True)
    recorded_manifest = output / "input-manifest.jsonl"
    if recorded_manifest.exists() and recorded_manifest.read_bytes() != content:
        raise ValueError("The output directory belongs to a different input manifest")
    recorded_manifest.write_bytes(content)
    audio, transcripts = output / "audio", output / "transcripts"
    audio.mkdir(exist_ok=True)
    transcripts.mkdir(exist_ok=True)

    configure_environment(root)
    started = time.monotonic()
    files = _audio_files(rows, audio)
    print(f"Prepared {len(files)} audio files in {time.monotonic() - started:.1f}s", flush=True)
    predict_audio(files, transcripts, root, output, expected_hash, started)


def configure_environment(root):
    os.environ["PATH"] = os.pathsep.join((str(root / "bin"), str(root / "tools/bin"), os.environ["PATH"]))
    os.environ.update(HF_HOME=str(root / "hf-cache"), TORCH_HOME=str(root / "torch-cache"),
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", MPLBACKEND="Agg",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")


def predict_audio(files, transcripts, root, output, expected_hash, started, *, audio_hashes=None):
    _transcribe(files, transcripts)
    print(f"Prepared {len(files)} word alignments in {time.monotonic() - started:.1f}s total", flush=True)

    import numpy as np
    import pandas as pd
    import torch
    from tribev2 import TribeModel
    from soundfile import info

    if not torch.cuda.is_available():
        raise RuntimeError("TRIBE validation requires CUDA")
    torch.manual_seed(33)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    model = TribeModel.from_pretrained(
        root / "weights/tribev2", cache_folder=output / "features", device="cuda",
        config_update={"infra.folder": str(output / "infra"), "data.num_workers": 0, "data.batch_size": 1},
    )
    events = []
    metadata = {}
    for file in files:
        table = model.get_events_dataframe(audio_path=str(file))
        if len(table["timeline"].unique()) != 1 or not (table["type"] == "Word").any():
            raise ValueError(f"Expected one nonempty text timeline for {file.stem}")
        table["timeline"] = file.stem
        events.append(table)
        metadata[file.stem] = {
            "audio_seconds": info(file).duration,
            "word_events": int((table["type"] == "Word").sum()),
        }
    predictions, segments = model.predict(pd.concat(events, ignore_index=True), verbose=False)
    if predictions.shape != (len(segments), 20_484) or not np.isfinite(predictions).all():
        raise ValueError("TRIBE did not return finite, timestamp-aligned fsaverage5 predictions")
    timelines = np.array([segment.timeline for segment in segments])
    if set(timelines) != set(metadata):
        raise ValueError("Prediction timeline IDs differ from the frozen inputs")
    means = []
    for source_id in metadata:
        selection = timelines == source_id
        values = predictions[selection]
        timing = [[float(segment.start), float(segment.duration)]
                  for segment, selected in zip(segments, selection, strict=True) if selected]
        if not np.isfinite(timing).all() or any(duration <= 0 for _, duration in timing):
            raise ValueError(f"Invalid segment timing for {source_id}")
        if len({start for start, _ in timing}) != len(timing):
            raise ValueError(f"Duplicate segment start for {source_id}")
        means.append(values.mean(axis=0, dtype=np.float64))
        metadata[source_id]["segments"] = timing

    with (output / "predictions.npz.tmp").open("wb") as handle:
        np.savez_compressed(handle, source_ids=list(metadata), means=means,
                            timelines=timelines, predictions=predictions)
    (output / "predictions.npz.tmp").replace(output / "predictions.npz")
    receipt = {
        "manifest_sha256": expected_hash, "gpu": torch.cuda.get_device_name(0),
        "source_commit": subprocess.check_output(["git", "-C", str(root / "source"), "rev-parse", "HEAD"], text=True).strip(),
        "samples": metadata, "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20),
    }
    if audio_hashes is not None:
        for key, path in (
            ("predictions_sha256", output / "predictions.npz"),
            ("checkpoint_sha256", root / "weights/tribev2/best.ckpt"),
            ("checkpoint_config_sha256", root / "weights/tribev2/config.yaml"),
        ):
            with path.open("rb") as handle:
                receipt[key] = hashlib.file_digest(handle, "sha256").hexdigest()
        receipt["audio_sha256"] = audio_hashes
    _write_json(output / "inference.json", receipt)
    print(f"Saved {len(means)} predictions in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tribe-root", type=Path, default=Path.home() / ".local/share/prescience-tribev2")
    args = parser.parse_args()
    run(args.manifest, args.expected_sha, args.tribe_root.resolve(), args.output.resolve())
