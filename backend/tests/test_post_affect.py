import csv
import hashlib
import json

import numpy as np
import pytest

from scripts.evaluate_post_affect import paired_delta, predict
from scripts.prepare_post_affect import INPUTS, kalshi_packet, prepare_inews


def test_affect_pilot_groups_duplicate_ratings_and_holds_out_later_posts(tmp_path):
    def post(post_id, date, headline, rater_id, valence):
        return {
            "Post_ID": post_id, "User_Prompt": f"A Facebook post posted on {date}:",
            "Annotator_ID": str(rater_id), "V": valence, "A": "4",
            "Page.Name": "Test News", "Message": "", "Link.Text": headline,
            "topic_category.category": "economy, business and finance",
        }

    apr = "The official unemployment rate opens higher"
    jun = "The local stock market closes lower"
    development = [post("p1", "1 April 2024", apr, i, i + 2) for i in range(3)]
    held_out = [post("p2", "1 June 2024", jun, i, i + 3) for i in range(3)]
    duplicate_headline = [post("p3", "2 June 2024", apr.upper(), i, i + 1) for i in range(3)]
    for name, rows in zip(INPUTS, (development, [development[0], *held_out, *duplicate_headline]), strict=True):
        with (tmp_path / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    posts, labels = prepare_inews(tmp_path)
    assert [item["id"] for item in posts] == ["inews-p1", "inews-p2"]
    assert labels["inews-p1"] == {"split": "development", "n_raters": 3, "valence": 3, "arousal": 4}
    assert labels["inews-p2"]["split"] == "held-out"


def test_kalshi_packet_excludes_outcomes_and_rejects_unverified_cutoff(tmp_path):
    content = "Employment growth eased in August."
    source = {
        "source_id": "jobs", "published_on": "2026-10-07", "post": content, "title": "Jobs",
        "publisher": "BLS", "url": "https://example.org/jobs", "sha256": hashlib.sha256(content.encode()).hexdigest(),
    }
    event = {
        "event_id": "market", "question": "Will unemployment rise?", "source_cutoff_at": "2026-10-08T12:30:00Z",
        "outcome": 1, "sources": [source],
    }
    path = tmp_path / "held-out.json"
    path.write_text(json.dumps({"split": "held-out", "events": [event]}))
    _, rows = kalshi_packet(path)
    assert "outcome" not in rows[0]
    assert rows[0]["post"] == content

    source["published_on"] = "2026-10-08"
    path.write_text(json.dumps({"split": "held-out", "events": [event]}))
    with pytest.raises(ValueError, match="pre-cutoff"):
        kalshi_packet(path)


def test_affect_decoder_excludes_evaluation_ratings_and_pairs_error_differences():
    blocks = [np.arange(12, dtype=float).reshape(12, 1)]
    targets = np.column_stack((blocks[0] / 3 + 1, 7 - blocks[0] / 2))
    dates = np.repeat(np.arange(6), 2)
    train, evaluate = np.arange(8), np.arange(8, 12)
    predictions, penalties = predict(blocks, targets, dates, train, evaluate, [0.01, 0.1, 1.0])
    targets[evaluate] = np.nan
    repeated, repeated_penalties = predict(blocks, targets, dates, train, evaluate, [0.01, 0.1, 1.0])
    np.testing.assert_allclose(predictions, repeated)
    assert penalties == repeated_penalties
    report = paired_delta(np.full((4, 2), 0.5), np.full((4, 2), 1.0), dates[evaluate])
    assert report["arousal"] == {"mae_delta": -0.5, "approx_95pct_interval": [-0.5, -0.5]}
