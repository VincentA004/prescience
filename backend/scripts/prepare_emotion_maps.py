"""Verify CANlab's Kragel–LaBar maps and align them to TRIBE's fsaverage5.

Run in the backend environment with neuromaps==0.0.7 installed and Connectome
Workbench's wb_command on PATH. The inputs are CANlab's original HDR/IMG and
three GIFTIs per emotion, plus CAT12's templates_surfaces_32k directory.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np
from neuromaps.datasets import fetch_fsaverage, fetch_fslr
from neuromaps.transforms import fslr_to_fsaverage
from nibabel.gifti import GiftiDataArray, GiftiImage
from nilearn.datasets import fetch_surf_fsaverage
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.emotion_readout import HEMISPHERE_ORDER, N_VERTICES, VERTICES_PER_HEMISPHERE
from app.prescience.state_engine import EMOTIONS

CANLAB_LABELS = ("amused", "angry", "content", "fearful", "neutral", "sad", "surprised")
CANLAB_SPACE = "Template_T1_IXI555_MNI152_GS"
FSLR_VERTICES = 32_492


def _triangles(path: Path) -> np.ndarray:
    faces = np.sort(nib.load(path).agg_data("triangle"), axis=1)
    return faces[np.lexsort(faces.T)]


def _metric(path: Path, size: int) -> np.ndarray:
    values = np.asarray(nib.load(path).agg_data())
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"Expected one finite metric of length {size} in {path.name}")
    return values


def prepare(canlab_dir: Path, cat12_dir: Path, bundle: Path) -> None:
    fslr = fetch_fslr("32k")
    fsaverage = fetch_fsaverage("10k")
    nilearn_fsaverage = fetch_surf_fsaverage("fsaverage5")
    workbench_version = subprocess.check_output(["wb_command", "-version"], text=True).strip()
    source_cortex = []
    voxel_coordinates = []
    geometry_paths = []
    for idx, hemi in enumerate(HEMISPHERE_ORDER):
        side = "left" if hemi == "L" else "right"
        short = hemi.lower() + "h"
        central = cat12_dir / f"{short}.central.Template_T1.gii"
        sphere = cat12_dir / f"{short}.sphere.freesurfer.gii"
        fslr_sphere = Path(fslr["sphere"][idx])
        registered_sphere = fslr_sphere.with_name(fslr_sphere.name.replace("den-32k", "space-fsaverage_den-32k"))
        target_sphere = Path(fsaverage["sphere"][idx])
        fslr_triangles = _triangles(fslr_sphere)
        if any(not np.array_equal(_triangles(p), fslr_triangles) for p in (central, sphere, registered_sphere)):
            raise ValueError(f"CAT12 and neuromaps lack matching fsLR vertex indices for hemisphere {hemi}")
        if not np.array_equal(_triangles(target_sphere), _triangles(Path(nilearn_fsaverage[f"pial_{side}"]))):
            raise ValueError(f"neuromaps and Nilearn lack matching fsaverage5 vertex indices for hemisphere {hemi}")
        voxel_coordinates.append(nib.load(central).agg_data("pointset"))
        source_cortex.append(_metric(fslr["medial"][idx], FSLR_VERTICES).astype(bool))
        geometry_paths.extend((central, sphere, registered_sphere, target_sphere,
                               fslr["medial"][idx], fsaverage["medial"][idx],
                               fslr["vaavg"][idx], fsaverage["vaavg"][idx]))

    maps = []
    volume_checks = {}
    input_paths = []
    native_affine = None
    native_shape = None
    for emotion, label in zip(EMOTIONS, CANLAB_LABELS, strict=True):
        stem = f"mean_3comp_{label}_group_emotion_PLS_beta_BSz_10000it"
        hdr = canlab_dir / f"{stem}.hdr"
        surface_paths = [canlab_dir / f"{prefix}.intensity_{stem}.{CANLAB_SPACE}.gii"
                         for prefix in ("lh", "rh", "mesh")]
        left, right = (_metric(path, FSLR_VERTICES) for path in surface_paths[:2])
        if not np.array_equal(_metric(surface_paths[2], 2 * FSLR_VERTICES), np.concatenate((left, right))):
            raise ValueError(f"Published combined metric does not match left-then-right order for {emotion}")

        volume = nib.load(hdr)
        sform, sform_code = volume.get_sform(coded=True)
        qform, qform_code = volume.get_qform(coded=True)
        if not (sform_code and qform_code and np.allclose(sform, qform, atol=1e-5)):
            raise ValueError(f"Missing or conflicting volume affines for {emotion}")
        if native_affine is None:
            native_affine, native_shape = sform, volume.shape
        if volume.shape != native_shape or not np.allclose(sform, native_affine, atol=1e-5):
            raise ValueError(f"Volume grid differs for {emotion}")

        # The modern CAT12 central mesh is in 2009cAsym. Sampling the old
        # IXI555 volume here is an independent indexing diagnostic only.
        # Scores use the publisher's projection, so no cross-template
        # volume interpolation enters the readout.
        voxels = volume.get_fdata()
        if np.isinf(voxels).any():
            raise ValueError(f"Infinite voxel values in {emotion}")
        volume_checks[emotion] = {}
        for idx, (hemi, metric) in enumerate(zip(HEMISPHERE_ORDER, (left, right), strict=True)):
            voxel_indices = nib.affines.apply_affine(np.linalg.inv(sform), voxel_coordinates[idx])
            sample = map_coordinates(np.nan_to_num(voxels), voxel_indices.T, order=1)
            cortex = source_cortex[idx]
            actual, expected = metric[cortex], sample[cortex]
            correct = float(np.corrcoef(actual, expected)[0, 1])
            permuted = np.random.default_rng(0).permutation(expected)
            shuffled = float(np.corrcoef(actual, permuted)[0, 1])
            if not (np.isfinite(correct) and correct > 0.0 and correct > shuffled):
                raise ValueError(f"Volume does not support the published indexing for {emotion} {hemi}")
            volume_checks[emotion][hemi] = {"paired_r": correct, "shuffled_r": shuffled}

        aligned = fslr_to_fsaverage(tuple(surface_paths[:2]), target_density="10k")
        maps.append(np.concatenate([image.agg_data() for image in aligned]))
        input_paths.extend((hdr, hdr.with_suffix(".img"), *surface_paths))

    # Resampling a constant through the same source ROI reveals covered
    # target vertices. A genuine zero in a signature retains its meaning.
    support = tuple(
        GiftiImage(darrays=[GiftiDataArray(np.ones(FSLR_VERTICES, dtype=np.float32), intent="shape")])
        for _ in HEMISPHERE_ORDER
    )
    coverage = fslr_to_fsaverage(support, target_density="10k")
    mask = np.concatenate([
        _metric(path, VERTICES_PER_HEMISPHERE).astype(bool) & (image.agg_data() > 0)
        for path, image in zip(fsaverage["medial"], coverage, strict=True)
    ])
    maps = np.asarray(maps)
    if maps.shape != (len(EMOTIONS), N_VERTICES) or not np.isfinite(maps[:, mask]).all():
        raise ValueError("Resampled maps do not match the finite common fsaverage5 cortex")
    if not mask[:VERTICES_PER_HEMISPHERE].any() or not mask[VERTICES_PER_HEMISPHERE:].any():
        raise ValueError("Both hemispheres must have valid cortical vertices")

    audit = {
        "map_kind": "Kragel–LaBar BPLS bootstrap-z",
        "source_space": CANLAB_SPACE,
        "source_grid_shape": native_shape,
        "source_voxel_affine": native_affine.tolist(),
        "source_voxel_orientation": nib.aff2axcodes(native_affine),
        "surface_transform": "neuromaps fslr_to_fsaverage, Workbench ADAP_BARY_AREA",
        "neuromaps": version("neuromaps"),
        "workbench": workbench_version,
        "hemisphere_order": HEMISPHERE_ORDER,
        "target_space": "fsaverage5",
        "volume_check_only": "Paired indexing diagnostic with the modern MNI152NLin2009cAsym CAT12 mesh",
        "volume_checks": volume_checks,
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in [*input_paths, *geometry_paths]},
    }
    bundle.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bundle, maps=maps, cortex_mask=mask, emotions=EMOTIONS,
                        hemispheres=HEMISPHERE_ORDER, space="fsaverage5")
    bundle.with_suffix(".json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canlab-dir", type=Path, required=True)
    parser.add_argument("--cat12-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Aligned .npz bundle path")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("output must end in .npz")
    prepare(args.canlab_dir, args.cat12_dir, args.output)
