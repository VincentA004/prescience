import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.prescience.forecast import BALLOT_FILE, SHARED_BALLOT_FILE
from app.prescience.forecast_report import OUTCOME_FILE, load_forecast
from app.prescience.forecast_update import ForecastBelief, ForecastUpdateSettings
from app.prescience.twitter_audit import audit_run
from scripts.run_matched_twitter import _bayesian_smoke_inputs


def source(probability, reference=None, confidence=1):
    return {"probability_yes": probability, "reference_probability_yes": reference, "confidence": confidence}


def test_forecast_update_revises_extreme_priors_and_ignores_unchanged_reference():
    config = {
        "prior_floor": 0.05, "update_rate": 0.5, "peer_weights": {"0": 0.5},
        "sources": {"release": source(0.85, 0.35), "irrelevant": source(0.35, 0.35)},
    }
    provenance = {key: ("contract", key) for key in config["sources"]}
    settings = ForecastUpdateSettings.from_config(config, provenance)
    actor = ForecastBelief(settings, 0.0, (), actor_id=0)
    assert actor.probability == 0.05
    assert actor.observe(["irrelevant"])["effects"] == [{"source_id": "irrelevant", "reason": "no_signal"}]
    assert actor.probability == 0.05
    actor.observe(["release"])
    assert actor.probability == pytest.approx(0.3)


def test_forecast_update_keeps_lineage_and_differentiates_peer_reliance():
    rows = {"tip": source(0.8), "tip-copy": source(0.8), "counter": source(0.1, 0.5, 0.5)}
    config = {"prior_floor": 0, "update_rate": 1, "peer_weights": {"0": 0.25, "1": 0.75}, "sources": rows}
    settings = ForecastUpdateSettings.from_config(config, {
        "tip": ("contract", "peer"), "tip-copy": ("contract", "peer"), "counter": ("contract", "release"),
    })
    cautious, receptive = (ForecastBelief(settings, 0.4, (), actor_id=i) for i in range(2))
    cautious.observe(["tip", "tip-copy", "counter"])
    receptive.observe(["counter", "tip-copy", "tip", "tip"])
    assert cautious.snapshot()["used_sources"] == receptive.snapshot()["used_sources"] == ["counter", "tip"]
    assert cautious.probability == pytest.approx(0.3)
    assert receptive.probability == pytest.approx(0.48)
    blind = ForecastBelief(settings, 0.4, ("tip",), actor_id=1)
    assert blind.observe(["tip-copy"])["effects"][0]["reason"] == "in_starting_ballot"
    assert blind.probability == 0.4
    with pytest.raises(ValueError, match="unscored"):
        blind.observe(["counter", "unseen"])
    assert blind.snapshot()["seen_sources"] == ["tip", "tip-copy"]


def test_matched_forecast_engine_publishes_and_audits_its_own_ballots(tmp_path):
    config, profiles = _bayesian_smoke_inputs()
    belief = config["prescience"]["belief"]
    del belief["bayesian"]
    config["fixture_starting_probabilities"] = [0, 0.4, 0.55, 0.35]
    belief["forecast_update"] = {
        "prior_floor": 0.05, "update_rate": 0.5, "peer_weights": {str(i): 0.25 * i for i in range(4)},
        "sources": {"schedule": source(0.85, 0.5), "cost": source(0.5, 0.5), "advice": source(0.8)},
    }
    config_path = tmp_path / "simulation_config.json"
    config_path.write_text(json.dumps(config))
    (tmp_path / "twitter_profiles.csv").write_text(profiles)
    output = tmp_path / "matched"
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_matched_twitter.py"
    completed = subprocess.run([sys.executable, str(script), "--fixture-config", str(config_path),
                                "--output-dir", str(output)], capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((output / "report.json").read_bytes())
    assert set(report["conditions"]) == {"stock", "beta-zero", "prescience"}
    assert all(arm["passed"] for arm in report["conditions"].values())
    shared = json.loads((output / SHARED_BALLOT_FILE).read_bytes())["pre_discussion"]
    for arm in report["conditions"]:
        saved = json.loads((output / arm / BALLOT_FILE).read_bytes())
        assert saved["phases"]["pre_discussion"] == shared
        assert saved["phases"]["post_discussion"].get("method") == ("prescience" if arm == "prescience" else None)

    run_dir = output / "prescience"
    case = report["conditions"]["prescience"]
    updated = case["belief_forecast"]
    summary = case["forecast"]["post_discussion"]
    assert updated["post_discussion"] == summary["probability_yes"]
    assert updated["post_discussion"] != updated["calibrated_pre_discussion"]
    assert load_forecast(run_dir)["phases"]["post_discussion"]["probability_yes"] == updated["post_discussion"]
    (output / OUTCOME_FILE).write_text(json.dumps({
        "question": config["forecast"]["question"], "settlement_rule": config["forecast"]["settlement_rule"],
        "outcome": 1,
    }))
    rescored = subprocess.run([sys.executable, str(script), "--report-only", "--output-dir", str(output)],
                              capture_output=True, text=True, timeout=60)
    assert rescored.returncode == 0, rescored.stdout + rescored.stderr
    score = json.loads((output / "report.json").read_bytes())["conditions"]["prescience"]
    assert score["forecast"]["post_discussion"]["brier_score"] == pytest.approx((1 - updated["post_discussion"]) ** 2)
    assert score["belief_forecast"]["brier_calibrated_before"] == pytest.approx((1 - updated["calibrated_pre_discussion"]) ** 2)

    path = run_dir / BALLOT_FILE
    saved = json.loads(path.read_bytes())
    saved["phases"]["post_discussion"]["ballots"][2]["supporting_observation_ids"].append("unseen")
    path.write_text(json.dumps(saved))
    run_config = json.loads((run_dir / "simulation_config.json").read_bytes())
    with pytest.raises(ValueError, match="disagrees with the replayed Prescience beliefs"):
        audit_run(run_dir, run_config)
