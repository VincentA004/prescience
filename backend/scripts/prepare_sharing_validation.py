"""Freeze public article stimuli and unprompted broadcast-sharing ratings."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_tribe_clips import sha256_file, write_json

REVISION = "a4669c6b793c48977e425bf570dcdc2e1cd3794a"
TOPICS = {"health", "climate"}


def load_articles(stimuli, responses):
    with stimuli.open(newline="", encoding="utf-8-sig") as handle:
        articles = list(csv.DictReader(handle))
    observations = defaultdict(dict)
    with responses.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["article_cond"] != "control" or row["sharing_type_key"] != "msg_share_broad":
                continue
            article_number = int(row["article_number"])
            if not 0 <= article_number < len(articles) or articles[article_number]["topic"] != row["topic"]:
                raise ValueError("Sharing observation does not match the zero-based stimulus table")
            value = row["msg_share"]
            if value in ("", "NA"):
                continue
            rating = float(value)
            if not 0.0 <= rating <= 100.0:
                raise ValueError("Sharing rating falls outside its published 0–100 scale")
            if row["SID"] in observations[article_number]:
                raise ValueError("Duplicate control-group sharing rating for the same participant and article")
            observations[article_number][row["SID"]] = rating

    posts, labels, texts = [], {}, set()
    for article_number, article in enumerate(articles):
        key = f"share-study4-{article_number:02d}"
        fields = [" ".join(article[name].split()) for name in ("main_headline", "snippet")]
        text = ". ".join(dict.fromkeys(field.rstrip(".") for field in fields if field))
        values = list(observations[article_number].values())
        if article["topic"] not in TOPICS or not text or text.casefold() in texts or len(values) < 5:
            raise ValueError(f"Incomplete or duplicated stimulus for {key}")
        texts.add(text.casefold())
        posts.append({"id": key, "text": text, "topic": article["topic"]})
        labels[key] = {
            "mean_sharing_intention": fmean(values),
            "fraction_above_midpoint": fmean(value > 50.0 for value in values),
            "n_raters": len(values),
        }
    return posts, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tree = json.loads((args.source / "sharing-motivation-tree.json").read_bytes())
    if tree["sha"] != REVISION:
        raise ValueError("Use the pinned public repository revision")
    files = args.source / "sharing-motivation"
    stimuli, responses = files / "stimuli/articles.csv", files / "data/study4_data.csv"
    posts, labels = load_articles(stimuli, responses)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "posts.json", posts)
    write_json(args.output / "ratings.json", labels)
    write_json(args.output / "protocol.json", {
        "study": "cnlab/sharing-motivation, Study 4",
        "revision": REVISION,
        "inputs": {"articles": sha256_file(stimuli), "responses": sha256_file(responses)},
        "posts_sha256": sha256_file(args.output / "posts.json"),
        "ratings_sha256": sha256_file(args.output / "ratings.json"),
        "selection": "Control condition and public broadcast-sharing question only; aggregate by article.",
        "split": "Fit on health and score climate, then fit on climate and score health.",
        "primary": "Mean absolute error in audience sharing intention, measured in points on a 0–100 scale.",
        "secondary": "Brier score for a rating above 50, with equal weight per stimulus.",
        "inference": "Frozen TRIBE cortical responses to the headline and snippet in the same fixed synthetic voice.",
    })
    print(f"Froze {len(posts)} articles with {sum(v['n_raters'] for v in labels.values())} public-sharing responses.")


if __name__ == "__main__":
    main()
