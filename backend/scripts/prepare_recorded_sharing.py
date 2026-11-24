"""Bind original lab recordings to logged shares and measured cortical responses."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_tribe_clips import sha256_file, write_json

RECORDINGS_REVISION = "64eeccc7d61b89e362f70b3230ce436340d139ef"
OUTCOMES_REVISION = "7e2c26e502c480804bfedf7389642d3935ecb74c"
REGIONS = ("self", "value", "mentalizing_reduced")
STUDIES = ("study1_red_to_read_raw.csv", "study2_red_to_abstract_raw.csv")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def prepare(source, output):
    tree = json.loads((source / "article_sharing_task-tree.json").read_bytes())
    if tree["sha"] != RECORDINGS_REVISION:
        raise ValueError("Use the pinned recording and stimulus revision")
    recordings = source / "article_sharing_task"
    outcomes = source / "viralityPNAS/data"
    stimulus_paths = [recordings / f"stimuli/subj1_run{n}.csv" for n in (1, 2)]
    stimuli = [row for path in stimulus_paths for row in read_csv(path)]
    counts_path = outcomes / "articles.csv"
    counts = {row["art_id"]: row for row in read_csv(counts_path)}
    measures = [{row["art_id"]: row for row in read_csv(outcomes / name)} for name in STUDIES]
    tracked_audio = {row["path"]: row["sha"] for row in tree["tree"] if row["path"].endswith(".wav")}
    if (len(stimuli) != len(counts) or {row["id"] for row in stimuli} != counts.keys()
            or any(cohort.keys() != counts.keys() for cohort in measures)):
        raise ValueError("All articles must match the logged counts and the two fMRI cohorts")
    posts, labels, audio_paths = [], {}, {}
    for row in sorted(stimuli, key=lambda item: int(item["id"])):
        article = row["id"]
        key = f"recorded-share-{int(article):02d}"
        headline, summary = row["headline"], row["abstract"]
        metadata = counts[article]
        if (
            len(headline.split()) != int(metadata["headline_wc"])
            or len(summary.split()) != int(metadata["teaser_wc"])
            or float(row["time"]) != float(metadata["pres_time"])
        ):
            raise ValueError(f"Stimulus text and presentation time disagree for {key}")
        rel = f"audio/{article}.wav"
        if rel not in tracked_audio:
            raise ValueError(f"No published recording for {key}")
        audio_paths[key] = recordings / rel, tracked_audio[rel]
        posts.append({"id": key, "text": f"{headline.rstrip('.')}. {summary}", "publication": "The New York Times"})
        measured = {f"cohort{i}-{name}": values[article][name]
                    for i, values in enumerate(measures, start=1) for name in REGIONS}
        labels[key] = {
            "logged_shares": int(metadata["retransmit_total"]),
            "measured_regions": {name: None if value in ("", "NA") else float(value)
                                 for name, value in measured.items()},
        }
    frozen = output / "frozen"
    frozen.mkdir(parents=True, exist_ok=False)
    write_json(frozen / "posts.json", posts)
    write_json(frozen / "ratings.json", labels)
    write_json(frozen / "protocol.json", {
        "recordings_revision": RECORDINGS_REVISION, "outcomes_revision": OUTCOMES_REVISION,
        "posts_sha256": sha256_file(frozen / "posts.json"),
        "ratings_sha256": sha256_file(frozen / "ratings.json"),
        "inputs": {path.name: sha256_file(path)
                   for path in (*stimulus_paths, counts_path, *(outcomes / name for name in STUDIES))},
        "outcomes": "Observed 30-day shares across Facebook, Twitter and email, and two fMRI cohorts' mean responses.",
    })
    audio = output / "narration/audio"
    audio.mkdir(parents=True)

    def convert(item):
        key, (wav, git_sha) = item
        data = wav.read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != git_sha:
            raise ValueError(f"The source WAV differs from its pinned Git blob for {key}")
        flac = audio / f"{key}.flac"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(wav), "-ac", "1", "-ar", "16000", str(flac),
        ], check=True)
        return key, sha256_file(flac)

    with ThreadPoolExecutor(max_workers=4) as workers:
        digests = dict(workers.map(convert, audio_paths.items()))
    write_json(audio.parent / "manifest.json", {
        "posts_sha256": sha256_file(frozen / "posts.json"), "audio_sha256": digests,
    })
    print(f"Froze {len(digests)} original recordings and their joined outcomes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
