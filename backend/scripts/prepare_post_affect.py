"""Freeze a news-post affect pilot and an outcome-blind Kalshi rating packet."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_tribe_clips import sha256_file, write_json

INPUTS = ("train.csv", "test_generalization_public.csv")
TOPICS = {"economy, business and finance", "labour"}
TARGETS = {"valence": "V", "arousal": "A"}


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def prepare_inews(directory):
    posts = {}
    ratings = defaultdict(dict)
    for name in INPUTS:
        with (directory / name).open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row["topic_category.category"].casefold() not in TOPICS:
                    continue
                post_id = row["Post_ID"]
                if re.fullmatch(r"[A-Za-z0-9_-]+", post_id) is None:
                    raise ValueError("Unsafe iNews post ID")
                post_date = datetime.strptime(
                    row["User_Prompt"].splitlines()[0].rsplit(" posted on ", 1)[1].rstrip(":"), "%d %B %Y"
                ).date()
                headline = " ".join(row["Link.Text"].split())
                message = " ".join(row["Message"].split())
                text = ". ".join(dict.fromkeys(x for x in (headline, message) if x))
                if len(normalized(text).split()) < 5:
                    continue
                post = {"id": f"inews-{post_id}", "text": text, "headline": headline,
                        "publisher": row["Page.Name"], "published_on": post_date.isoformat()}
                if posts.setdefault(post_id, post) != post:
                    raise ValueError(f"Inconsistent stimulus for {post_id}")
                values = tuple(int(row[column]) for column in TARGETS.values())
                if any(not 1 <= value <= 7 for value in values):
                    raise ValueError(f"Rating outside the published scale for {post_id}")
                if ratings[post_id].setdefault(row["Annotator_ID"], values) != values:
                    raise ValueError(f"Inconsistent duplicate rating for {post_id}")

    eligible = [key for key in posts if len(ratings[key]) >= 3]
    dev = [key for key in eligible if posts[key]["published_on"] < "2024-05-01"]
    development_text = {
        normalized(posts[key][field]) for key in dev for field in ("headline", "text") if posts[key][field]
    }
    test = [
        key for key in eligible
        if posts[key]["published_on"] >= "2024-06-01"
        and all(normalized(posts[key][field]) not in development_text for field in ("headline", "text"))
    ]
    if not dev or not test:
        raise ValueError("The dated iNews split must contain development and test posts")
    labels = {}
    for key in dev + test:
        values = list(zip(*ratings[key].values(), strict=True))
        labels[posts[key]["id"]] = {
            "split": "development" if key in dev else "held-out", "n_raters": len(ratings[key]),
            **{name: fmean(axis) for name, axis in zip(TARGETS, values, strict=True)},
        }
    return [posts[key] for key in sorted(dev + test)], labels


def kalshi_packet(benchmark):
    data = json.loads(benchmark.read_bytes())
    if data["split"] != "held-out":
        raise ValueError("The Kalshi transfer packet needs a held-out event manifest")
    sources, entries = {}, []
    for event in data["events"]:
        for source in event["sources"]:
            content = source["post"]
            if hashlib.sha256(content.encode()).hexdigest() != source["sha256"]:
                raise ValueError(f"Inconsistent post hash for {source['source_id']}")
            if source["published_on"] >= event["source_cutoff_at"][:10]:
                raise ValueError(f"No verified pre-cutoff date for {source['source_id']}")
            post_id = "kalshi-" + source["source_id"]
            post = {"id": post_id, "text": content, "headline": source["title"],
                    "published_on": source["published_on"], "publisher": source["publisher"]}
            if sources.setdefault(post_id, post) != post:
                raise ValueError(f"Inconsistent post text for {post_id}")
            entries.append({
                "event_id": event["event_id"], "question": event["question"], "post_id": post_id,
                "published_on": source["published_on"], "source_url": source["url"], "post": content,
            })
    return list(sources.values()), entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--kalshi-held-out", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    news, labels = prepare_inews(args.source)
    kalshi, packet = kalshi_packet(args.kalshi_held_out)
    args.output.mkdir(exist_ok=False, parents=True)
    write_json(args.output / "posts.json", news + kalshi)
    write_json(args.output / "ratings.json", labels)
    with (args.output / "kalshi-rating-packet.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "rater_id", *packet[0], "valence", "arousal", "share_likelihood",
        ])
        writer.writeheader()
        writer.writerows(packet)
    (args.output / "rating-instructions.md").write_text(
        "# Rating pre-resolution posts\n\n"
        "Read the question and post for each row. Rate your immediate reaction before looking up the "
        "market, opening the source URL, or looking at other responses. Use the same anonymous ID on "
        "your rows.\n\n"
        "- Valence runs from 1 (very unpleasant) through 4 (neutral) to 7 (very pleasant).\n"
        "- Arousal runs from 1 (very calm) through 4 (moderately activated) to 7 (very activated).\n"
        "- Share likelihood runs from 1 (definitely would not share) to 7 (definitely would share "
        "with someone following the market).\n",
        encoding="utf-8",
    )
    write_json(args.output / "protocol.json", {
        "dataset": "pitehu/inews_public",
        "revision": json.loads((args.source / "dataset.json").read_bytes())["sha"],
        "source_hashes": {name: sha256_file(args.source / name) for name in INPUTS},
        "posts_sha256": sha256_file(args.output / "posts.json"),
        "ratings_sha256": sha256_file(args.output / "ratings.json"),
        "topics": sorted(TOPICS),
        "selection": "Pool unique post/rater observations from both public files; require three raters per post.",
        "split": "Train on posts through April 2024; test on June/July posts with no exact train headline or text.",
        "stimulus": "Post headline and message read in one fixed synthetic voice. Original images are unavailable.",
        "primary": "Per-post mean absolute error on each 1–7 axis, comparing text controls with the same inputs plus TRIBE.",
        "source_controls": "Fixed OASIS text vectors, hashed word n-grams, and synthetic narration duration, length and spectrum.",
        "training": "Select ridge penalties by publication-day grouped cross-validation within April.",
        "uncertainty": "Paired bootstrap resampling by publication week; intervals are exploratory.",
        "kalshi": "Frozen pre-cutoff archive summaries. The transfer packet contains no outcomes or human ratings.",
        "kalshi_manifest_sha256": sha256_file(args.kalshi_held_out),
        "ridge_penalties": [0.01, 0.1, 1.0, 10.0],
    })
    print(f"Froze {len(news)} iNews posts and {len(kalshi)} Kalshi posts", flush=True)


if __name__ == "__main__":
    main()
