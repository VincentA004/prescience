"""Capture frozen TRIBE media inputs and the latent entering its fMRI head."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from run_tribe_clips import N_VERTICES, sha256_file, write_json
from run_tribe_validation import configure_environment


def alignment_indices(reference_ids, reference_timing, sample_ids, sample_timing):
    reference = list(zip(reference_ids, map(tuple, reference_timing), strict=True))
    observed = list(zip(sample_ids, map(tuple, sample_timing), strict=True))
    if (len(set(reference)) != len(reference) or len(set(observed)) != len(observed)
            or set(reference) != set(observed)):
        raise ValueError("Captured inference must reproduce the original segment timestamps")
    lookup = {key: i for i, key in enumerate(observed)}
    return [lookup[key] for key in reference]


def predict_representations(model, events, width, response_name):
    import pandas as pd
    import torch

    encoder = model._model
    fused = []
    layout = {}

    def before_cortical_projection(module, arguments):
        fused.append(arguments[0])

    def append_representations(module, arguments, response):
        if len(fused) != 1 or response.shape[1] != width:
            raise ValueError("Unexpected TRIBE projection or output dimensions")
        batch = arguments[0].data
        parts = {response_name: response}
        for modality in sorted(encoder.projectors):
            if modality in batch:
                tensor = batch[modality]
                if tensor.ndim not in (3, 4):
                    raise ValueError(f"Unexpected native {modality} features")
                parts[f"native_{modality}"] = encoder.pooler(tensor.flatten(1, -2).to(torch.float32))
        parts["fused"] = encoder.pooler(fused.pop())
        sizes = {name: tensor.shape[1] for name, tensor in parts.items()}
        if not layout:
            layout.update(sizes)
        if sizes != layout or len(parts) < 3:
            raise ValueError("The representation layout changed within a frozen study")
        return torch.cat(tuple(parts.values()), dim=1)

    head_tap = encoder.predictor.register_forward_pre_hook(before_cortical_projection)
    output_tap = encoder.register_forward_hook(append_representations)
    try:
        features, segments = model.predict(pd.concat(events, ignore_index=True), verbose=False)
    finally:
        output_tap.remove()
        head_tap.remove()
    return features, segments, layout


def archived_audio_events(model, archive, digests):
    events = []
    for key, digest in digests.items():
        path = archive / "narration" / "audio" / f"{key}.flac"
        if sha256_file(path) != digest or not path.with_suffix(".tsv").is_file():
            raise ValueError(f"Missing verified waveform or cached word alignment for {key}")
        events.append(model.get_events_dataframe(audio_path=str(path)).assign(timeline=key))
    return events


def capture(archive: Path, root: Path, output: Path):
    # Reuse the feature cache and word alignments from the original inference.
    origin = archive / "inference"
    manifest_path = archive / "narration" / "manifest.json"
    original_receipt = origin / "inference.json"
    expected = json.loads(original_receipt.read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    original_predictions = origin / "predictions.npz"
    weights = root / "weights/tribev2"
    revision = subprocess.check_output(["git", "-C", str(root / "source"), "rev-parse", "HEAD"], text=True).strip()
    if (
        expected["manifest_sha256"] != sha256_file(manifest_path)
        or expected["audio_sha256"] != manifest["audio_sha256"]
        or expected["predictions_sha256"] != sha256_file(original_predictions)
        or expected["checkpoint_sha256"] != sha256_file(weights / "best.ckpt")
        or expected["checkpoint_config_sha256"] != sha256_file(weights / "config.yaml")
        or expected["source_commit"] != revision
    ):
        raise ValueError("The archive, source, or checkpoint differs from the original inference")
    configure_environment(root)
    import torch
    from tribev2 import TribeModel

    torch.manual_seed(33)
    torch.set_num_threads(4)
    model = TribeModel.from_pretrained(
        weights, cache_folder=origin / "features", device="cuda",
        config_update={"infra.folder": str(origin / "infra"), "data.num_workers": 0, "data.batch_size": 1},
    )
    events = archived_audio_events(model, archive, manifest["audio_sha256"])
    features, segments, layout = predict_representations(model, events, N_VERTICES, "cortex")
    sample_ids = [segment.timeline for segment in segments]
    timing = [(float(segment.start), float(segment.duration)) for segment in segments]
    with np.load(original_predictions, allow_pickle=False) as bundle:
        reference_ids = bundle["source_ids"].tolist()
        original_timeline = bundle["timelines"].tolist()
        original_cortex = bundle["predictions"]
    original_timing = iterators_for_timeline(expected, original_timeline)
    order = alignment_indices(original_timeline, original_timing, sample_ids, timing)
    if features.shape != (len(order), sum(layout.values())) or not np.isfinite(features).all():
        raise ValueError("Captured features must be one finite row per original segment")
    features = features[order]
    if not np.allclose(features[:, :N_VERTICES], original_cortex, rtol=2e-4, atol=2e-5):
        raise ValueError("Hooked prediction differs from the original cortical response")

    timeline = np.array(original_timeline)
    blocks = np.split(features, np.cumsum(list(layout.values()))[:-1], axis=1)
    means = {
        name: np.stack([values[timeline == key].mean(axis=0, dtype=np.float64) for key in reference_ids])
        for name, values in zip(layout, blocks, strict=True)
    }
    output.mkdir(exist_ok=False)
    data_path = output / "representations.npz"
    np.savez_compressed(data_path, source_ids=reference_ids, **means)
    write_json(output / "inference.json", {
        "original_receipt_sha256": sha256_file(original_receipt),
        "original_predictions_sha256": expected["predictions_sha256"],
        "checkpoint_sha256": expected["checkpoint_sha256"],
        "source_commit": revision,
        "representations_sha256": sha256_file(data_path),
        "arms": layout,
        "segments": len(segments),
        "max_cortical_replay_delta": float(np.max(np.abs(features[:, :N_VERTICES] - original_cortex))),
    })
    print(f"Captured {len(reference_ids)} posts over {len(segments)} matching segments.", flush=True)


def iterators_for_timeline(receipt, timeline):
    timings = {key: iter(value["segments"]) for key, value in receipt["samples"].items()}
    return [next(timings[key]) for key in timeline]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tribe-root", type=Path, default=Path.home() / ".local/share/prescience-tribev2")
    args = parser.parse_args()
    capture(args.archive.resolve(), args.tribe_root.resolve(), args.output.resolve())
