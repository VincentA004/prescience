import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from flask import Flask

from app.api import report_bp
from app.config import Config
from app.prescience.forecast import BALLOT_FILE, SHARED_BALLOT_FILE
from app.prescience.forecast_report import OUTCOME_FILE, load_forecast, score_forecast
from app.prescience.twitter_audit import audit_run
from app.services.report_agent import ReportAgent, ReportManager, ReportOutline, ReportSection, ReportStatus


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


def test_matched_arms_reuse_one_saved_starting_ballot_set(matched_run):
    shared = json.loads((matched_run / SHARED_BALLOT_FILE).read_bytes())
    assert "post_discussion" not in shared
    for condition in ("stock", "beta-zero", "prescience"):
        report = json.loads((matched_run / condition / BALLOT_FILE).read_bytes())
        assert report["phases"]["pre_discussion"] == shared["pre_discussion"]
        assert all("request_sha256" in ballot for ballot in shared["pre_discussion"]["ballots"])
        reference = report.get("pre_discussion_reference")
        if condition == "stock":
            assert reference is None
        else:
            assert reference["condition"] == "stock"


def test_separate_arm_reuses_an_archived_stock_start(matched_run, tmp_path):
    source, output = tmp_path / "archive", tmp_path / "continuation"
    shutil.copytree(matched_run, source)
    path = source / "stock" / BALLOT_FILE
    stock = json.loads(path.read_bytes())
    for ballot in stock["phases"]["pre_discussion"]["ballots"]:
        ballot.pop("request_sha256")
    path.write_text(json.dumps(stock), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_matched_twitter.py"
    result = subprocess.run(
        [sys.executable, str(script), "--fixture", "--output-dir", str(output),
         "--conditions", "prescience", "--stock-reference", str(source)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    prescience = json.loads((output / "prescience" / BALLOT_FILE).read_bytes())
    assert prescience["phases"]["pre_discussion"] == stock["phases"]["pre_discussion"]
    assert prescience["pre_discussion_reference"]["condition"] == "stock"


@pytest.mark.parametrize(
    ("condition", "outcome", "label", "post_brier"),
    [("stock", 1, "Yes", 0.0625), ("beta-zero", 0, "No", 0.5625)],
)
def test_report_publishes_saved_forecasts_and_scores_after_resolution(
    matched_run, tmp_path, monkeypatch, condition, outcome, label, post_brier,
):
    simulation_dir = tmp_path / "simulations"
    run_dir = simulation_dir / condition
    shutil.copytree(matched_run / condition, run_dir)
    monkeypatch.setattr(Config, "OASIS_SIMULATION_DATA_DIR", str(simulation_dir))
    monkeypatch.setattr(ReportManager, "REPORTS_DIR", str(tmp_path / "reports"))
    app = Flask(__name__)
    app.register_blueprint(report_bp, url_prefix="/api/report")
    agent = ReportAgent("graph", condition, "Analyze the board meeting", llm_client=object(), zep_tools=object())
    monkeypatch.setattr(agent, "plan_outline", lambda **_: ReportOutline("Transit", "Board meeting", [ReportSection("Discussion")]))
    monkeypatch.setattr(agent, "_generate_section_react", lambda **_: "The board discussed the evening bus trips.")
    with app.test_request_context(headers={"Accept-Language": "en"}):
        report = agent.generate_report(report_id="report-test")
    assert report.status == ReportStatus.COMPLETED

    client = app.test_client()
    headers = {"Accept-Language": "en"}
    url = "/api/report/report-test"
    pending = client.get(url, headers=headers).get_json()["data"]
    forecast = pending["forecast"]
    assert forecast["resolution"] == {"status": "pending", "outcome": None}
    assert [(phase["probability_yes"], phase["probability_no"], phase["brier_score"])
            for phase in (forecast["phases"]["pre_discussion"], forecast["phases"]["post_discussion"])] == [
        (0.5, 0.5, None), (0.75, 0.25, None),
    ]
    assert "**Outcome** Pending" in pending["markdown_content"]
    assert "## Saved forecast" in (tmp_path / "reports/report-test/full_report.md").read_text(encoding="utf-8")

    (run_dir / OUTCOME_FILE).write_text(json.dumps({
        "question": forecast["question"], "settlement_rule": forecast["settlement_rule"], "outcome": outcome,
    }), encoding="utf-8")
    # The report keeps the ballots from generation even after a run is archived.
    (run_dir / BALLOT_FILE).unlink()
    resolved = client.get(url, headers=headers).get_json()["data"]
    assert resolved["forecast"]["resolution"] == {"status": "resolved", "outcome": outcome}
    assert resolved["forecast"]["phases"]["pre_discussion"]["brier_score"] == 0.25
    assert resolved["forecast"]["phases"]["post_discussion"]["brier_score"] == post_brier
    assert "The board discussed the evening bus trips." in resolved["markdown_content"]
    assert f"**Outcome** {label}" in resolved["markdown_content"]
    assert f"| After discussion | 0.75 | 0.25 | {post_brier} |" in resolved["markdown_content"]
    download = client.get(f"{url}/download", headers=headers)
    assert download.status_code == 200
    assert download.get_data(as_text=True) == resolved["markdown_content"]


@pytest.mark.parametrize("override", [{"outcome": True}, {"outcome": 2}, {"question": "Another event"}, {"settlement_rule": "Other rule"}])
def test_invalid_or_mismatched_outcomes_stay_unscored(matched_run, tmp_path, override):
    forecast = load_forecast(matched_run / "stock")
    path = tmp_path / OUTCOME_FILE
    path.write_text(json.dumps({
        "question": forecast["question"], "settlement_rule": forecast["settlement_rule"], "outcome": 1, **override,
    }), encoding="utf-8")
    scored = score_forecast(forecast, path)
    assert scored["resolution"] == {"status": "invalid", "outcome": None}
    assert all(row["brier_score"] is None for row in scored["phases"].values())


def test_matched_report_only_scores_saved_runs_without_replaying_workers(matched_run, tmp_path):
    output = tmp_path / "resolved"
    shutil.copytree(matched_run, output)
    forecast = load_forecast(output / "stock")
    (output / OUTCOME_FILE).write_text(json.dumps({
        "question": forecast["question"], "settlement_rule": forecast["settlement_rule"], "outcome": 1,
    }), encoding="utf-8")
    conditions = ("stock", "beta-zero")
    saved_ballots = {name: (output / name / BALLOT_FILE).read_bytes() for name in conditions}
    for name in conditions:
        (output / name / "runner.log").write_text("Completed simulation\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_matched_twitter.py"
    result = subprocess.run(
        [sys.executable, str(script), "--report-only", "--output-dir", str(output)],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    for name, original in saved_ballots.items():
        assert (output / name / BALLOT_FILE).read_bytes() == original
        assert (output / name / "runner.log").read_text(encoding="utf-8") == "Completed simulation\n"
        forecast = report["conditions"][name]["forecast"]
        assert forecast["resolution"] == {"status": "resolved", "outcome": 1}
        assert forecast["pre_discussion"]["brier_score"] == 0.25
        assert forecast["post_discussion"]["brier_score"] == 0.0625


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


@pytest.mark.parametrize("corruption, message", [
    ("unseen_target", "Invalid observed target"),
    ("repeated_outcome", "Expected one observation, decision, and outcome"),
    ("feed_sources", "Feed sources disagree with OASIS post lineage for actor 2, round 0"),
    ("state", r"Replay mismatch in state\.state_after for actor 2, round 0"),
    ("probability", r"Replay mismatch in repost\.probability for actor 2, round 0"),
    ("draw", r"Replay mismatch in repost\.draw for actor 2, round 0"),
])
def test_controller_audit_rejects_corrupt_records(matched_run, tmp_path, corruption, message):
    run_dir = tmp_path / "corrupt"
    shutil.copytree(matched_run / "beta-zero", run_dir)
    trace = run_dir / "prescience_actions.jsonl"
    entries = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    decision = next(entry for entry in entries if entry["event"] == "decision" and entry["actor_id"] == 2)
    if corruption == "unseen_target":
        with sqlite3.connect(run_dir / "twitter_simulation.db") as db:
            (unseen_id,) = db.execute("SELECT post_id FROM post WHERE user_id = 1").fetchone()
        decision["repost"]["target"] = {"post_id": unseen_id, "author_id": 1, "native_repost_of": None}
    elif corruption == "repeated_outcome":
        entries.append(entries[-1])
    elif corruption == "feed_sources":
        feed = next(entry for entry in entries if entry["event"] == "feed_observation" and entry["actor_id"] == 2)
        feed["source_ids"] = ["cost"]
    elif corruption == "state":
        decision["state"]["state_after"][0] = 0.99
    elif corruption == "probability":
        decision["repost"]["probability"] = 0.21
    elif corruption == "draw":
        draw = decision["repost"]["draw"]
        decision["repost"]["draw"] = draw / 2 if draw < 0.2 else (1 + draw) / 2
    trace.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        audit_run(run_dir, _config(run_dir))


def test_saved_runs_replay_and_sweep_without_modifying_the_artifacts(matched_run, tmp_path):
    run_dir = matched_run / "beta-zero"
    output = tmp_path / "replay.json"
    script = Path(__file__).resolve().parents[1] / "scripts" / "replay_twitter.py"
    trace = run_dir / "prescience_actions.jsonl"
    original = trace.read_bytes()
    result = subprocess.run(
        [sys.executable, str(script), str(run_dir), "--output", str(output), "--betas", "0", "1", "2", "-10"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert trace.read_bytes() == original
    replay = json.loads(output.read_text(encoding="utf-8"))
    [run] = replay["runs"]
    assert run["audit"]["verified_state_updates"] == 4
    eligible = [row for row in run["activations"] if row["repost"]["draw"] is not None]
    assert replay["overall"]["eligible_decisions"] == len(eligible) == 3
    zero, one, two, negative = replay["overall"]["variants"]
    assert [row["gates_opened"] for row in (zero, one, two, negative)] == [2, 3, 3, 1]
    [flip] = one["flipped_decisions"]
    assert flip["gate_opens"] and 0.20 <= flip["draw"] < flip["probability"]
    assert one["fallback_to_repost"] == 1 and one["repost_to_fallback"] == 0
    assert negative["fallback_to_repost"] == 0 and negative["repost_to_fallback"] == 1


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


def test_prospective_audit_rejects_missing_feed_receipts(matched_run, tmp_path):
    run_dir = tmp_path / "missing-feed"
    shutil.copytree(matched_run / "stock", run_dir)
    with sqlite3.connect(run_dir / "twitter_simulation.db") as db:
        db.execute("DELETE FROM trace WHERE action = 'refresh' AND user_id = 2 AND created_at = 2")
    config = {**_config(run_dir), "prospective_benchmark": {}}
    with pytest.raises(ValueError, match="Missing benchmark feed receipts"):
        audit_run(run_dir, config)
