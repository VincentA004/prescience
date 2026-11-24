"""Join the OpenNeuro trust decisions to published single-trial feedback maps."""

import argparse
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import nibabel as nib
import numpy as np

REVISION = "95ff4f58ae90d37825c9bb2bf4341db44704146b"
REPOSITORY = f"https://raw.githubusercontent.com/OpenNeuroDatasets/ds003745/{REVISION}/"
PAYLOAD = "https://s3.amazonaws.com/openneuro.org/ds003745/"
PARTNERS = ("computer", "stranger", "friend")
MAP_NAME = re.compile(r"derivatives/single_trials/(sub-\d+)/\1_task-trust_(run-\d+)_singletrial-Act.nii.gz")
ROIS = {
    "left_accumbens": (-10, 10, -8), "right_accumbens": (10, 10, -8),
    "vmpfc": (0, 42, -10), "dacc": (0, 24, 32),
    "left_anterior_insula": (-32, 22, 0), "right_anterior_insula": (32, 22, 0),
    "right_dlpf": (44, 32, 28),
}
ROI_RADIUS_MM = 8


def fetch(url, path, verify):
    if path.is_file() and verify(path.read_bytes()):
        return path
    for _ in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            if not verify(data):
                raise ValueError(f"Checksum mismatch for {url}")
            path.write_bytes(data)
            return path
        except (OSError, ValueError) as error:
            last = error
    raise RuntimeError(f"Could not retrieve the pinned artifact {url}") from last


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def parse_events(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    # The authors' LSS generator keeps the last duplicate onset/duration,
    # then merges the estimated volumes in that event order.
    feedback = [row for row in rows if row["trial_type"].startswith("outcome_")]
    unique = {}
    for row in reversed(feedback):
        unique.setdefault((row["onset"], row["duration"]), row)
    feedback = list(reversed(list(unique.values())))
    feedback_indices = {(row["onset"], row["duration"]): i for i, row in enumerate(feedback)}
    trials = []
    for row in rows:
        kind = row["trial_type"]
        if kind.startswith("choice_"):
            partner = kind.removeprefix("choice_")
            if partner not in PARTNERS or row["choice"] not in ("high", "low"):
                raise ValueError(f"Invalid trust decision in {path}")
            low, high = (float(row[key]) for key in ("cLow", "cHigh"))
            if not 0 <= low <= high <= 8:
                raise ValueError(f"Invalid investment options in {path}")
            trials.append({"partner": PARTNERS.index(partner), "low": low / 8, "high": high / 8,
                           "choice": int(row["choice"] == "high"), "reciprocated": None, "volume": None})
        elif kind.startswith("outcome_"):
            key = (row["onset"], row["duration"])
            if feedback[feedback_indices[key]] is not row:
                continue
            _, partner, outcome = kind.split("_")
            if (not trials or trials[-1]["volume"] is not None or partner not in PARTNERS
                    or trials[-1]["partner"] != PARTNERS.index(partner) or outcome not in ("recip", "defect")):
                raise ValueError(f"Could not align an outcome volume in {path}")
            trial = trials[-1]
            trial["volume"] = feedback_indices[key]
            trial["reciprocated"] = int(outcome == "recip")
            if row["choice"] != ("high" if trial["choice"] else "low"):
                raise ValueError(f"Behavior differs between decision and outcome in {path}")
    return trials, len(feedback)


def extract_rois(path, count):
    image = nib.load(path)
    if len(image.shape) != 4 or image.shape[-1] != count:
        raise ValueError(f"The study's number of feedback volumes does not match {path}")
    matrix = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite trial maps in {path}")
    xyz = nib.affines.apply_affine(image.affine, np.indices(matrix.shape[:3]).reshape(3, -1).T)
    voxels = matrix.reshape(-1, count)
    coverage = np.any(voxels != 0, axis=1)
    outputs = []
    for center in ROIS.values():
        roi = (np.square(xyz - center).sum(axis=1) <= ROI_RADIUS_MM ** 2) & coverage
        if not roi.any():
            raise ValueError(f"An anatomical ROI is outside the valid map for {path}")
        outputs.append(voxels[roi].mean(axis=0, dtype=np.float64))
    return np.stack(outputs, axis=1)


def prepare(tree_path, cache, output, workers):
    tree = json.loads(tree_path.read_bytes())
    if tree["sha"] != REVISION or tree["truncated"]:
        raise ValueError("Use the pinned nontruncated dataset tree")
    blobs = {entry["path"]: entry["sha"] for entry in tree["tree"] if entry["type"] == "blob"}
    maps = [(path, match.groups()) for path in blobs if (match := MAP_NAME.fullmatch(path))]
    if len(maps) != 218 or len({subject for _, (subject, _) in maps}) != 50:
        raise ValueError("The dataset must include all 218 released runs and 50 participants")
    cache.mkdir(parents=True, exist_ok=True)

    def prepare_run(item):
        map_path, (subject, run) = item
        event_path = f"{subject}/func/{subject}_task-trust_{run}_events.tsv"
        stem = Path(map_path).name
        pointer = fetch(REPOSITORY + map_path, cache / (stem + ".pointer"),
                        lambda data: git_blob(data) == blobs[map_path])
        match = re.search(r"SHA256E-s(\d+)--([a-f0-9]{64})", pointer.read_text())
        if not match:
            raise ValueError(f"Expected a versioned SHA256 annex pointer for {map_path}")
        size, digest = int(match[1]), match[2]
        event = fetch(REPOSITORY + event_path, cache / Path(event_path).name,
                      lambda data: git_blob(data) == blobs[event_path])
        scan = fetch(PAYLOAD + map_path, cache / stem,
                     lambda data: len(data) == size and hashlib.sha256(data).hexdigest() == digest)
        trials, count = parse_events(event)
        targets = extract_rois(scan, count)
        for trial in trials:
            index = trial.pop("volume")
            trial["fmri"] = targets[index].tolist() if index is not None else None
        return {"person": subject, "run": run, "event_blob": blobs[event_path], "map_sha256": digest, "trials": trials}

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(prepare_run, sorted(maps)), 1):
            records.append(row)
            if i % 20 == 0 or i == len(maps):
                print(f"Aligned {i} of {len(maps)} trust-task runs", flush=True)
    result = {"revision": REVISION, "dataset": "OpenNeuro ds003745", "partners": PARTNERS,
              "roi_mni": ROIS, "roi_radius_mm": ROI_RADIUS_MM, "runs": records}
    output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.tree, args.cache, args.output, args.workers)
