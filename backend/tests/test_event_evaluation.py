import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import pstdev

import pytest

from app.prescience.event_evaluation import CONDITIONS, evaluate_events
from app.prescience.forecast import BALLOT_FILE, summarize_ballots


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _event(root, name, probabilities, *, outcome=None, failed=(), before=None):
    question = f"Will {name} pass?"
    rule = "Yes if the board approves the proposal."
    matched_runs = []
    for i in range(3):
        directory = root / name / f"run-{i + 1}"
        matched_runs.append(str(directory.relative_to(root)))
        conditions = {}
        for condition, values in probabilities.items():
            after = values[i]
            after = [after] * 6 if isinstance(after, (int, float)) else after
            phases = {}
            starting = 0.3 if before is None else before[condition]
            for phase, values in (("pre_discussion", [starting] * 6), ("post_discussion", after)):
                ballots = [
                    {"actor_id": actor_id, "probability_yes": value, "prior_only": True}
                    for actor_id, value in enumerate(values)
                ]
                phases[phase] = {"ballots": ballots, **summarize_ballots(ballots)}
            _write(directory / condition / BALLOT_FILE, {
                "status": "completed", "question": question, "settlement_rule": rule, "phases": phases,
            })
            audit = {"passed": True, "forecast": {
                phase: {key: value for key, value in row.items() if key != "ballots"}
                for phase, row in phases.items()
            }}
            if (condition, i) in failed:
                audit = {"passed": False, "error": "Missing platform actions"}
            conditions[condition] = {"audit": audit} if i == 1 else audit
        _write(directory / "report.json", {"conditions": conditions})
    if outcome is not None:
        _write(root / "outcomes" / f"{name}.json", {
            "question": question, "settlement_rule": rule, "outcome": outcome,
        })
    return {"event_id": name, "question": question, "settlement_rule": rule, "matched_runs": matched_runs}


def test_linear_pool_scores_event_means_and_reports_pairwise_coverage_and_bounds(tmp_path):
    event_a = _event(tmp_path, "a", {
        "stock": ([0.0, 0.1, 0.2, 0.2, 0.3, 0.4], 0.4, 0.9),
        "beta-zero": (0.6, 0.7, 0.8),
        "prescience": (0.9, 0.8, 1.0),
    }, outcome=1)
    event_b = _event(tmp_path, "b", {
        "stock": (0.1, 0.1, 0.1), "beta-zero": (0.5, 0.5, 0.5), "prescience": (0.2, 0.3, 0.4),
    }, outcome=0, failed=[("prescience", 2)])
    event_c = _event(tmp_path, "c", {name: (0.6, 0.6, 0.6) for name in CONDITIONS})
    manifest = tmp_path / "events.json"
    _write(manifest, {"events": [event_a, event_b, event_c]})

    result = evaluate_events(manifest, tmp_path / "outcomes")
    a, b, c = result["events"]
    stock = a["conditions"]["stock"]["phases"]
    assert stock["pre_discussion"]["probability_yes"] == pytest.approx(0.3)
    assert stock["pre_discussion"]["brier_score"] == pytest.approx(0.49)
    assert stock["post_discussion"]["probability_yes"] == pytest.approx(0.5)
    assert stock["post_discussion"]["run_stddev"] == pytest.approx(pstdev([0.2, 0.4, 0.9]))
    assert stock["post_discussion"]["brier_score"] == pytest.approx(0.25)
    assert stock["post_discussion"]["correct_at_0_5"] is True
    assert a["paired_post_brier_differences"] == pytest.approx({
        "prescience_minus_stock": -0.24, "prescience_minus_beta_zero": -0.08, "beta_zero_minus_stock": -0.16,
    })
    assert b["conditions"]["prescience"]["completed_runs"] == 2
    assert b["conditions"]["prescience"]["phases"] == {}
    assert b["paired_post_brier_differences"]["prescience_minus_stock"] is None
    assert b["paired_post_brier_differences"]["beta_zero_minus_stock"] == pytest.approx(0.24)
    assert b["conditions"]["beta-zero"]["phases"]["post_discussion"]["correct_at_0_5"] is False
    assert c["resolution"]["status"] == "pending"
    assert c["conditions"]["stock"]["phases"]["post_discussion"]["probability_yes"] == pytest.approx(0.6)
    assert c["conditions"]["stock"]["phases"]["post_discussion"]["brier_score"] is None

    summary = result["summary"]
    assert summary["outcomes"] == {"resolved": 2, "pending": 1, "invalid": 0}
    stock_after = summary["conditions"]["stock"]["phases"]["post_discussion"]
    assert stock_after["scored_events"] == 2
    assert stock_after["mean_brier"] == pytest.approx(0.13)
    assert stock_after["accuracy"] == 1.0
    assert stock_after["full_set_brier_bounds"] == pytest.approx({"lower": 0.26 / 3, "upper": 1.26 / 3, "missing_scores": 1})
    assert summary["conditions"]["prescience"]["run_counts"] == {"completed": 8, "failed": 1, "invalid": 0, "missing": 0}
    assert summary["conditions"]["prescience"]["phases"]["post_discussion"]["full_set_brier_bounds"] == pytest.approx({
        "lower": 0.01 / 3, "upper": 2.01 / 3, "missing_scores": 2,
    })
    assert summary["paired_post_brier"]["prescience_minus_stock"]["paired_events"] == 1
    assert summary["paired_post_brier"]["beta_zero_minus_stock"]["mean_post_brier_difference"] == pytest.approx(0.04)


def test_archived_arms_share_the_stock_baseline_and_keep_their_original_ballots(tmp_path):
    starting = {"stock": 0.45, "beta-zero": 0.7, "prescience": 0.2}
    probabilities = {"stock": (0.6,) * 3, "beta-zero": (0.7,) * 3, "prescience": (0.65,) * 3}
    complete = _event(tmp_path, "complete", probabilities, outcome=1, before=starting)
    missing = _event(tmp_path, "missing", probabilities, outcome=1, before=starting, failed=(("stock", 1),))
    manifest = tmp_path / "events.json"
    _write(manifest, {"events": [complete, missing]})
    original = {path: path.read_bytes() for path in tmp_path.rglob(BALLOT_FILE)}

    first, second = evaluate_events(manifest, tmp_path / "outcomes")["events"]
    for condition, row in first["conditions"].items():
        assert row["phases"]["pre_discussion"]["probability_yes"] == pytest.approx(0.45)
        assert row["post_brier_improvement"] == pytest.approx(0.55 ** 2 - (1 - probabilities[condition][0]) ** 2)
        assert row["runs"][0]["probability_yes"]["pre_discussion"] == pytest.approx(starting[condition])
    assert second["shared_pre_discussion"] is None
    assert second["conditions"]["prescience"]["phases"]["post_discussion"]["brier_score"] == pytest.approx(0.35 ** 2)
    assert second["conditions"]["prescience"]["post_brier_improvement"] is None
    assert all(path.read_bytes() == raw for path, raw in original.items())


def test_cli_keeps_missing_and_invalid_results_visible(tmp_path):
    event = _event(tmp_path, "board", {"stock": (0.6, 0.6, 0.6), "beta-zero": (0.7, 0.7, 0.7)}, outcome=True)
    event["matched_runs"][2] = None
    audit_path = tmp_path / "board/run-1/report.json"
    audit = json.loads(audit_path.read_text())
    audit["conditions"]["stock"]["forecast"]["post_discussion"]["probability_yes"] = 0.2
    _write(audit_path, audit)
    manifest = tmp_path / "events.json"
    output = tmp_path / "results" / "evaluation.json"
    _write(manifest, {"conditions": ["stock", "beta-zero"], "events": [event]})
    script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_events.py"
    call = subprocess.run([
        sys.executable, str(script), "--manifest", str(manifest), "--outcomes-dir", str(tmp_path / "outcomes"),
        "--output", str(output),
    ], capture_output=True, text=True, check=True)
    result = json.loads(output.read_text())
    [row] = result["events"]
    assert row["resolution"]["status"] == "invalid"
    assert [run["status"] for run in row["conditions"]["stock"]["runs"]] == ["invalid", "completed", "missing"]
    assert row["conditions"]["beta-zero"]["completed_runs"] == 2
    assert row["paired_post_brier_differences"] == {"beta_zero_minus_stock": None}
    assert result["summary"]["paired_post_brier"]["beta_zero_minus_stock"]["paired_events"] == 0
    assert "| board | Invalid | beta-zero | 2/3 |" in call.stdout
    assert "[0.000, 1.000]" in call.stdout


def test_reused_directory_is_rejected(tmp_path):
    event = _event(tmp_path, "board", {name: (0.6, 0.6, 0.6) for name in CONDITIONS})
    event["matched_runs"][2] = "./" + event["matched_runs"][0]
    manifest = tmp_path / "events.json"
    _write(manifest, {"events": [event]})
    with pytest.raises(ValueError, match="directory reused"):
        evaluate_events(manifest, tmp_path / "outcomes")


def test_prospective_results_reject_late_forecasts_and_altered_evidence(tmp_path):
    event = _event(tmp_path, "board", {"stock": (0.2, 0.4, 0.6)})
    posts = [{"source_id": f"source-{i}", "content": f"Evidence {i}"} for i in range(4)]
    event["sources"] = [
        {"source_id": post["source_id"], "sha256": hashlib.sha256(post["content"].encode()).hexdigest()}
        for post in posts
    ]
    event.update({"source_cutoff_at": "2026-11-23T00:00:00Z", "forecast_deadline_at": "2026-12-01T00:00:00Z"})
    manifest = tmp_path / "events.json"
    model = "nvidia/test-checkpoint:free"
    _write(manifest, {"conditions": ["stock"], "events": [event],
                      "provenance": {"design": "prospective", "forecast_model": {"id": model}}})
    for i, slot in enumerate(event["matched_runs"]):
        directory = tmp_path / slot
        report_path = directory / "report.json"
        report = json.loads(report_path.read_text())
        report.update({"input_mode": "live", "llm": {"provider": "openrouter", "model": model}})
        condition = report["conditions"]["stock"]
        condition.get("audit", condition).update({
            "started_at": "2026-11-24T00:00:00Z",
            "finished_at": "2026-11-24T00:01:00Z" if i != 1 else "2026-12-01T00:01:00Z",
            "feed_refreshes": 36,
        })
        _write(report_path, report)
        saved_posts = posts if i != 2 else [{**posts[0], "content": "Altered evidence"}, *posts[1:]]
        _write(directory / "stock" / "simulation_config.json", {"event_config": {"initial_posts": saved_posts}})

    [row] = evaluate_events(manifest, tmp_path / "outcomes")["events"]
    valid, late, altered = row["conditions"]["stock"]["runs"]
    assert valid["status"] == "completed"
    assert late["status"] == "invalid" and "outside the prospective window" in late["reason"]
    assert altered["status"] == "invalid" and "frozen evidence" in altered["reason"]
