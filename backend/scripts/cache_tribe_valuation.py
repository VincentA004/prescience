"""Cache subcortical TRIBE features in the published human valuation mask."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cache_tribe_fusion import alignment_indices, archived_audio_events, predict_representations
from run_tribe_clips import sha256_file, write_json
from run_tribe_validation import configure_environment

CHECKPOINT_REVISION = "214a5d939573b09772fdb47415585201e94e2e15"
CHECKPOINT_SHA256 = "842e62088e8d95edffa0cba1df94152a3baf7d23baa8ad06331803be084c5b5b"
CONFIG_GIT_BLOB = "4783379ddd9761b242e414e9aa5246034fa4beb5"
SUBCORTICAL_WIDTH = 8_808


def valuation_component(image, center):
    import nibabel as nib
    from scipy.ndimage import label

    values = image.get_fdata()
    if not np.array_equal(np.unique(values), [0.0, 1.0]) or int(values.sum()) != 965:
        raise ValueError("Expected the published NeuroVault Figure 9 binary mask")
    components, count = label(values > 0)
    clusters = [np.argwhere(components == i) for i in range(1, count + 1)]
    offsets = [np.linalg.norm(nib.affines.apply_affine(image.affine, rows).mean(axis=0) - center) for rows in clusters]
    chosen = int(np.argmin(offsets))
    if len(clusters[chosen]) < 400 or offsets[chosen] > 4:
        raise ValueError("Could not identify the published valuation component by its center of mass")
    return nib.Nifti1Image((components == chosen + 1).astype(np.uint8), image.affine)


def anatomical_order(mask_path):
    import nibabel as nib
    from neuralset.extractors.neuro import MaskProjector
    from nilearn.datasets import fetch_atlas_harvard_oxford
    from nilearn.image import resample_to_img

    projector = MaskProjector(mask="subcortical", resolution=2)
    model_mask = projector.get_mask()
    volume = model_mask.get_fdata()
    inside = volume > 0
    if int(inside.sum()) != SUBCORTICAL_WIDTH:
        raise ValueError("The installed Harvard–Oxford atlas does not match the checkpoint size")
    index_img = nib.Nifti1Image(np.arange(volume.size, dtype=np.int32).reshape(volume.shape + (1,)), model_mask.affine)
    if not np.array_equal(projector.apply(index_img).ravel(), np.flatnonzero(inside)):
        raise ValueError("The installed MaskProjector does not use the documented voxel order")
    atlas = fetch_atlas_harvard_oxford("sub-maxprob-thr50-2mm")
    names = np.array(atlas.labels)[volume[inside].astype(int)]
    xyz = nib.affines.apply_affine(model_mask.affine, np.argwhere(inside))
    mask = valuation_component(nib.load(mask_path), [-3, 10, -4])
    resampled = resample_to_img(mask, model_mask, interpolation="nearest", copy_header=True)
    valuation = resampled.get_fdata()[inside] > 0
    if (not np.any(valuation) or not np.any(xyz[valuation, 0] < 0) or not np.any(xyz[valuation, 0] > 0)
            or np.linalg.norm(xyz[valuation].mean(axis=0) - [-3, 10, -4]) > 8):
        raise ValueError("The resampled mask does not intersect the expected bilateral ventral striatum")
    thalamus = np.flatnonzero(np.char.find(np.char.lower(names), "thalamus") >= 0)
    if len(thalamus) < valuation.sum() or np.any(np.isin(thalamus, np.flatnonzero(valuation))):
        raise ValueError("The thalamic control must be separate and match the valuation voxel count")
    midpoint = xyz[thalamus].mean(axis=0)
    order = np.argsort(np.linalg.norm(xyz[thalamus] - midpoint, axis=1), kind="stable")
    controls = {
        "valuation": np.flatnonzero(valuation),
        "thalamus": thalamus[order[:valuation.sum()]],
    }
    return controls, names, xyz


def load_subcortical(checkpoint, cortical_checkpoint, archive):
    import torch
    from tribev2 import TribeModel

    # The subcortical release stores weights only. The cortical release supplies
    # the shared input layout and time axis, which must agree with the weights.
    reference = torch.load(cortical_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    release = torch.load(checkpoint / "best.ckpt", map_location="cpu", weights_only=True, mmap=True)
    build_args = reference["model_build_args"]
    state = release["state_dict"]
    weights = state["model.predictor.weights"]
    projector_widths = {
        key: state[f"model.projectors.{key}.weight"].shape[1] for key in build_args["feature_dims"]
    }
    expected_widths = {
        key: layers * width for key, (layers, width) in build_args["feature_dims"].items()
    }
    if (projector_widths != expected_widths or weights.shape != (1, 2048, SUBCORTICAL_WIDTH)
            or build_args["n_output_timesteps"] != 100):
        raise ValueError("Subcortical tensors differ from the shared input and time layout")
    with tempfile.TemporaryDirectory(prefix="subcortical-release-") as temporary:
        folder = Path(temporary)
        (folder / "config.yaml").write_bytes((checkpoint / "config.yaml").read_bytes())
        torch.save({
            "state_dict": state, "model_build_args": {**build_args, "n_outputs": SUBCORTICAL_WIDTH},
        }, folder / "best.ckpt")
        return TribeModel.from_pretrained(
            folder, cache_folder=archive / "inference/features", device="cuda",
            config_update={"infra.folder": str(archive / "inference/subcortical-infra"),
                           "data.num_workers": 0, "data.batch_size": 1},
        )


def cache(archive, checkpoint, mask, expected_mask_sha256, root, output):
    receipt_path = archive / "inference/inference.json"
    original = json.loads(receipt_path.read_bytes())
    manifest_path = archive / "narration/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    revision = subprocess.check_output(["git", "-C", str(root / "source"), "rev-parse", "HEAD"], text=True).strip()
    config = (checkpoint / "config.yaml").read_bytes()
    cortical_checkpoint = root / "weights/tribev2/best.ckpt"
    if (
        original["manifest_sha256"] != sha256_file(manifest_path)
        or original["audio_sha256"] != manifest["audio_sha256"]
        or original["source_commit"] != revision
        or original["checkpoint_sha256"] != sha256_file(cortical_checkpoint)
        or sha256_file(checkpoint / "best.ckpt") != CHECKPOINT_SHA256
        or hashlib.sha1(f"blob {len(config)}\0".encode() + config).hexdigest() != CONFIG_GIT_BLOB
        or sha256_file(mask) != expected_mask_sha256
    ):
        raise ValueError("The frozen audio, source, checkpoint or valuation mask changed")
    configure_environment(root)
    os.environ.setdefault("NILEARN_DATA", str(root / "nilearn-data"))
    import torch

    positions, labels, xyz = anatomical_order(mask)
    print(f"Verified {len(positions['valuation'])} published valuation voxels inside the model mask.", flush=True)
    torch.manual_seed(33)
    torch.set_num_threads(4)
    model = load_subcortical(checkpoint, cortical_checkpoint, archive)
    events = archived_audio_events(model, archive, manifest["audio_sha256"])
    values, segments, layout = predict_representations(model, events, SUBCORTICAL_WIDTH, "subcortex")
    ids = list(manifest["audio_sha256"])
    expected_ids, expected_times = [], []
    for key in ids:
        expected_ids.extend([key] * len(original["samples"][key]["segments"]))
        expected_times.extend(original["samples"][key]["segments"])
    order = alignment_indices(
        expected_ids, expected_times, [segment.timeline for segment in segments],
        [(float(segment.start), float(segment.duration)) for segment in segments],
    )
    if values.shape != (len(order), sum(layout.values())) or not np.isfinite(values).all():
        raise ValueError("Expected finite subcortical data for the original aligned seconds")
    timeline = np.array(expected_ids)
    ordered = values[order]
    full = np.split(ordered, np.cumsum(list(layout.values()))[:-1], axis=1)
    features = {
        name: np.stack([block[timeline == key].mean(axis=0, dtype=np.float64) for key in ids])
        for name, block in zip(layout, full, strict=True)
    }
    for name, indices in positions.items():
        features[name] = features["subcortex"][:, indices].mean(axis=1, keepdims=True)
    output.mkdir(exist_ok=False)
    data = output / "representations.npz"
    np.savez_compressed(data, source_ids=ids, **features)
    np.savez_compressed(output / "geometry.npz", xyz_mni_mm=xyz, atlas_labels=labels, **positions)
    write_json(output / "inference.json", {
        "checkpoint_revision": CHECKPOINT_REVISION, "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_config_sha256": sha256_file(checkpoint / "config.yaml"), "source_commit": revision,
        "valuation_mask_sha256": expected_mask_sha256, "original_receipt_sha256": sha256_file(receipt_path),
        "representations_sha256": sha256_file(data), "geometry_sha256": sha256_file(output / "geometry.npz"),
        "articles": len(ids), "aligned_seconds": len(order), "layout": {k: v.shape[1] for k, v in features.items()},
        "roi_voxels": {name: len(indices) for name, indices in positions.items()},
        "valuation_atlas_overlap": {
            key: int(sum(labels[positions["valuation"]] == key)) for key in sorted(set(labels[positions["valuation"]]))
        },
        "valuation_center_mni_mm": xyz[positions["valuation"]].mean(axis=0).tolist(),
    })
    print(f"Saved {len(ids)} article representations over {len(order)} matched seconds.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "checkpoint", "mask", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--mask-sha256", required=True)
    parser.add_argument("--tribe-root", type=Path, default=Path.home() / ".local/share/prescience-tribev2")
    args = parser.parse_args()
    cache(args.archive.resolve(), args.checkpoint.resolve(), args.mask.resolve(), args.mask_sha256,
          args.tribe_root.resolve(), args.output.resolve())
