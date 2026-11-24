"""Project the published vmPFC valuation component onto the fsaverage5 cortex."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from neuromaps.transforms import mni152_to_fsaverage

from cache_tribe_valuation import valuation_component
from run_tribe_clips import N_VERTICES, sha256_file


def prepare(mask, output):
    component = valuation_component(nib.load(mask), [-1, 46, -7])
    images = mni152_to_fsaverage(component, fsavg_density="10k", method="nearest")
    left, right = [image.agg_data().reshape(-1) > 0 for image in images]
    if any(region.shape != (N_VERTICES // 2,) or not np.any(region) for region in (left, right)):
        raise ValueError("Expected bilateral vmPFC on the fsaverage5 cortex")
    np.savez_compressed(output, left=left, right=right, mask_sha256=sha256_file(mask))
    print(f"Mapped vmPFC to {left.sum()} left and {right.sum()} right cortical vertices.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new surface output path")
    prepare(args.mask, args.output)
