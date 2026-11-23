import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app.prescience.twitter_audit import audit_run


@pytest.fixture(scope="module")
def matched_run(tmp_path_factory):
    parent = tmp_path_factory.mktemp("matched-twitter")
    output = parent / "smoke"
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_matched_twitter.py"
    result = subprocess.run(
        [sys.executable, str(script), "--fixture", "--output-dir", str(output)],
        cwd=parent, capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return output


def _config(run_dir):
    return json.loads((run_dir / "simulation_config.json").read_text(encoding="utf-8"))


def test_matched_fixture_runs_three_policies_and_exercises_native_rejection(matched_run):
    summary = json.loads((matched_run / "report.json").read_text(encoding="utf-8"))
    stock, neutral, prescience = (_config(matched_run / name) for name in ("stock", "beta-zero", "prescience"))
    assert neutral.pop("prescience")["beta"] == 0
    assert prescience.pop("prescience")["beta"] == 1
    assert stock == neutral == prescience

    stock, neutral, prescience = (summary["conditions"][name] for name in ("stock", "beta-zero", "prescience"))
    assert all(case["passed"] and case["initial_posts"] == 2 and case["activations"] == 4
               for case in (stock, neutral, prescience))
    assert [case["observed_reposts"] for case in (stock, neutral, prescience)] == [1, 1, 2]
    assert neutral["native_attempts"] == 2
    assert neutral["rejected_native_attempts"] == 1
    assert neutral["llm_fallbacks"] == 2


@pytest.mark.parametrize("condition", ["stock", "beta-zero"])
def test_matched_forecast_uses_actor_local_evidence_in_both_phases(matched_run, condition):
    run_dir = matched_run / condition
    report = json.loads((run_dir / "forecast_ballots.json").read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    before = report["phases"]["pre_discussion"]
    after = report["phases"]["post_discussion"]
    assert (before["step"], after["step"]) == (1, 3)
    assert (before["probability_yes"], after["probability_yes"]) == (0.5, 0.75)
    assert (before["prior_only_count"], after["prior_only_count"]) == (2, 0)
    assert [row["supporting_observation_ids"] for row in before["ballots"]] == [["schedule"], ["cost"], [], []]
    assert [row["supporting_observation_ids"] for row in after["ballots"]] == [
        ["schedule"], ["cost"], ["schedule"], ["schedule"],
    ]
    assert [row["actor_id"] for row in after["ballots"]] == [0, 1, 2, 3]
    assert [source["kind"] for row in after["ballots"] for source in row["observed_sources"]] == [
        "initial_post", "initial_post", "feed", "feed",
    ]
    other = "stock" if condition == "beta-zero" else "beta-zero"
    other_report = json.loads((matched_run / other / "forecast_ballots.json").read_text(encoding="utf-8"))
    for phase in report["phases"]:
        assert [row["attempts"][0]["seed"] for row in report["phases"][phase]["ballots"]] == [
            row["attempts"][0]["seed"] for row in other_report["phases"][phase]["ballots"]
        ]


@pytest.mark.parametrize("condition", ["stock", "beta-zero"])
@pytest.mark.parametrize("corruption", ["foreign_citation", "future_citation", "aggregate"])
def test_audit_rejects_tampered_forecast(matched_run, tmp_path, condition, corruption):
    run_dir = tmp_path / "tampered"
    shutil.copytree(matched_run / condition, run_dir)
    path = run_dir / "forecast_ballots.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    after = report["phases"]["post_discussion"]
    if corruption in {"foreign_citation", "future_citation"}:
        ballot = (after if corruption == "foreign_citation" else report["phases"]["pre_discussion"])["ballots"][2]
        citations = ["cost"] if corruption == "foreign_citation" else ["schedule"]
        ballot["supporting_observation_ids"] = citations
        ballot["attempts"][0]["raw"] = json.dumps({
            "probability_yes": ballot["probability_yes"], "supporting_observation_ids": citations,
        })
        message = "Cited a source that this actor had not observed"
    else:
        after["probability_yes"] = 0.1
        message = "Forecast aggregate disagrees with the ballots"
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        audit_run(run_dir, _config(run_dir))


@pytest.mark.parametrize("corruption", ["unseen_target", "repeated_outcome"])
def test_controller_audit_rejects_corrupt_records(matched_run, tmp_path, corruption):
    run_dir = tmp_path / "corrupt"
    shutil.copytree(matched_run / "beta-zero", run_dir)
    trace = run_dir / "prescience_actions.jsonl"
    entries = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    if corruption == "unseen_target":
        with sqlite3.connect(run_dir / "twitter_simulation.db") as db:
            (unseen_id,) = db.execute("SELECT post_id FROM post WHERE user_id = 1").fetchone()
        decision = next(entry["repost"] for entry in entries if entry["event"] == "decision")
        decision["target"] = {"post_id": unseen_id, "author_id": 1, "native_repost_of": None}
        message = "Invalid observed target"
    else:
        entries.append(entries[-1])
        message = "Expected one observation, decision, and outcome"
    trace.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        audit_run(run_dir, _config(run_dir))


def test_platform_audit_rejects_duplicate_native_repost(matched_run, tmp_path):
    run_dir = tmp_path / "duplicate"
    shutil.copytree(matched_run / "stock", run_dir)
    with sqlite3.connect(run_dir / "twitter_simulation.db") as db:
        actor, step, info = db.execute("SELECT user_id, created_at, info FROM trace WHERE action = 'repost'").fetchone()
        details = json.loads(info)
        duplicate = db.execute(
            "INSERT INTO post (user_id, original_post_id, created_at) VALUES (?, ?, ?)",
            (actor, details["reposted_id"], step),
        )
        details["new_post_id"] = duplicate.lastrowid
        db.execute("INSERT INTO trace VALUES (?, ?, 'repost', ?)", (actor, step, json.dumps(details)))

    with pytest.raises(ValueError, match="Duplicate native repost"):
        audit_run(run_dir, _config(run_dir))
