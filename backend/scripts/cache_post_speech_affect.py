"""Extract fixed audEERING speech-affect scores for the same narrated posts."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import linear
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from run_tribe_clips import sha256_file, write_json

MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
OUTPUTS = ("arousal", "dominance", "valence")


def extract(audio: Path, checkpoint: Path) -> dict:
    manifest = audio / "manifest.json"
    digests = json.loads(manifest.read_bytes())["audio_sha256"]
    torch.set_num_threads(4)
    encoder, loading = Wav2Vec2Model.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("Speech encoder did not load all checkpoint parameters")
    encoder.eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
    weights = checkpoint / "model.safetensors"
    parameters = load_file(weights)
    dense = parameters["classifier.dense.weight"], parameters["classifier.dense.bias"]
    output = parameters["classifier.out_proj.weight"], parameters["classifier.out_proj.bias"]
    del parameters
    scores = {}
    with torch.inference_mode():
        for i, (key, digest) in enumerate(digests.items(), start=1):
            path = audio / "audio" / f"{key}.flac"
            if sha256_file(path) != digest:
                raise ValueError(f"Audio changed for {key}")
            waveform = np.frombuffer(subprocess.check_output([
                "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000",
                "-f", "f32le", "-",
            ]), dtype="<f4")
            values = processor(waveform, sampling_rate=16000, return_tensors="pt").input_values
            pooled = encoder(values).last_hidden_state.mean(dim=1)
            estimate = linear(torch.tanh(linear(pooled, *dense)), *output).squeeze(0)
            scores[key] = dict(zip(OUTPUTS, estimate.tolist(), strict=True))
            if i % 25 == 0:
                print(f"Scored {i}/{len(digests)} waveforms", flush=True)
    return {
        "model": MODEL, "revision": REVISION, "weights_sha256": sha256_file(weights),
        "manifest_sha256": sha256_file(manifest), "scores": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    write_json(args.output, extract(args.audio, args.checkpoint))
