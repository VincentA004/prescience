"""Build an independent sharing-intent holdout by reconstructing the study trial order."""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_tribe_clips import sha256_file, write_json

REVISION = "a8ee405101ef2a8fcae18d664a085026890e94c8"


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def load_holdout(stimuli, ratings, exclude):
    with stimuli.open(newline="", encoding="utf-8-sig") as handle:
        articles = list(csv.DictReader(handle))
    with ratings.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if any(int(row["article_number"]) != i for i, row in enumerate(articles)):
        raise ValueError("Expected the study’s zero-based article order")
    order = {}
    for row in rows:
        if row["survey_name"] == "stim_order":
            items = [int(value) for value in row["value"].split(",")]
            if (row["SID"] in order or len(items) != 10 or len(set(items)) != 10
                    or any(not 0 <= item < len(articles) for item in items)):
                raise ValueError("Invalid study article order")
            order[row["SID"]] = items
    outcomes = defaultdict(dict)
    for row in rows:
        if row["survey_name"] != "sharing_broad" or row["value"] in ("", "NA"):
            continue
        match = re.fullmatch(r"([1-9]|10)_sharing_broad", row["item"])
        if match is None:
            raise ValueError("Expected a broadcast-sharing trial number")
        article = order[row["SID"]][int(match[1]) - 1]
        value = float(row["value"])
        if not 0 <= value <= 100 or row["SID"] in outcomes[article]:
            raise ValueError("Invalid or duplicated participant rating")
        outcomes[article][row["SID"]] = value
    posts, labels = [], {}
    for index, row in enumerate(articles):
        headline = normalize(row["main_headline"])
        if row["content"] != "covid" or headline in exclude or len(outcomes[index]) < 5:
            continue
        key = f"fusion-fresh-{index:03d}"
        text = ". ".join(field.strip().rstrip(".") for field in (row["main_headline"], row["snippet"]) if field.strip())
        values = list(outcomes[index].values())
        posts.append({"id": key, "text": text, "topic": "covid"})
        labels[key] = {
            "mean_sharing_intention": fmean(values), "fraction_above_midpoint": fmean(value > 50 for value in values),
            "n_raters": len(values),
        }
    return posts, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--exclude-posts", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    revision = json.loads((args.source / "self-social-sharing-tree.json").read_bytes())["sha"]
    if revision != REVISION:
        raise ValueError("Use the pinned Study 5 files")
    source = args.source / "self-social-sharing"
    inputs = (source / "stimuli/study5_articles.csv", source / "data/study5_clean_long.csv")
    excluded = set()
    for path in args.exclude_posts:
        for post in json.loads(path.read_bytes()):
            excluded.add(normalize(post["text"].partition(". ")[0]))
    posts, labels = load_holdout(*inputs, excluded)
    if not posts:
        raise ValueError("No new well-rated articles")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "posts.json", posts)
    write_json(args.output / "ratings.json", labels)
    write_json(args.output / "protocol.json", {
        "study": "cnlab/self-social-sharing, Study 5",
        "revision": revision,
        "inputs": {path.name: sha256_file(path) for path in inputs},
        "excluded_corpora": [sha256_file(path) for path in args.exclude_posts],
        "posts_sha256": sha256_file(args.output / "posts.json"),
        "ratings_sha256": sha256_file(args.output / "ratings.json"),
        "selection": "Use a distinct article topic (COVID), drop exact duplicate development headlines, require five raters.",
        "target": "Human 0–100 broadcast-sharing intentions in the public study.",
    })
    print(f"Froze {len(posts)} independent articles with {sum(x['n_raters'] for x in labels.values())} ratings.")
