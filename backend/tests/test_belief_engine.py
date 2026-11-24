import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.prescience.belief import ActorBelief, BeliefSettings, beliefs_from_ballots, pooled_beliefs
from app.prescience.bayesian_belief import PEER_WEIGHTS, AdviceHistory, AdviceProfile
from app.prescience.fork_queue import ForkQueue
from app.prescience.forecast import BALLOT_FILE
from app.prescience.forecast_report import OUTCOME_FILE, binary_brier
from app.prescience.policy_fork import execute_fork, fork_job
from app.prescience.round_journal import JOURNAL_DIR, read_journal
from app.prescience.twitter_audit import audit_run
from app.prescience.twitter_config import PrescienceTwitterConfig
from scripts.run_matched_twitter import _report_saved, _smoke_inputs


def signal(claim, origin, shift, latent):
    return {"claim": claim, "origin": origin, "log_odds_shift": shift, "confidence": 1.0, "latent": latent}


def belief_config(sources):
    return {"strength": 0.5, "max_log_odds_shift": 2.0, "neural_weight": 1.0, "sources": sources}


def weight_mass(*indices):
    return [1 / len(indices) if index in indices else 0 for index in range(len(PEER_WEIGHTS))]


def test_advice_history_conditions_only_on_observed_revisions():
    prior = AdviceProfile(tuple(weight_mass(0, 50)))
    no_disagreement = AdviceHistory().observe(0.4, 0.4, 0.4)
    assert prior.condition(no_disagreement, 0.1)[0] == prior
    strong_peer = no_disagreement.observe(0.4, 0.6, 0.6)
    own = no_disagreement.observe(0.4, 0.6, 0.4)
    assert prior.condition(strong_peer, 0.1)[0].peer_weight == pytest.approx(1 / (1 + math.exp(-2)))
    assert prior.condition(own, 0.1)[0].peer_weight == pytest.approx(1 / (1 + math.exp(2)))


def test_bayesian_actor_pools_probabilities_and_preserves_evidence_lineage():
    config = belief_config({
        "primary": signal("survey", "clerk", 2, [1, 0]),
        "advice": signal("turnout", "watcher", 2, [0, 1]),
        "copy": signal("turnout", "watcher", 2, [0, 1]),
    })
    config["bayesian"] = {
        "reference_peer_weight": 0.5,
        "source_channels": {"primary": "direct", "advice": "peer", "copy": "peer"},
        "actor_profiles": {"0": weight_mass(0), "1": weight_mass(0, 50), "2": weight_mass(25)},
    }
    settings = BeliefSettings.from_config(config, set(config["sources"]))
    own = ActorBelief(settings, 0.5, actor_id=0)
    variable = ActorBelief(settings, 0.5, actor_id=1)
    neutral = ActorBelief(settings, 0.5, actor_id=2)
    with pytest.raises(ValueError, match="Missing Bayesian profile"):
        ActorBelief(settings, 0.5, actor_id=3)
    high = 1 / (1 + math.exp(-2))
    assert own.observe(["advice"])["state"]["probability_yes"] == 0.5
    update = variable.observe(["advice", "advice", "copy"])
    assert [effect["reason"] for effect in update["effects"]] == ["new_origin", "repeated_source", "same_claim_origin"]
    assert update["effects"][0]["channel"] == "peer"
    assert update["effects"][0]["expected_gain"] == 1.0
    assert update["state"]["probability_yes"] == pytest.approx((0.5 + high) / 2)
    assert update["state"]["bayesian"]["probability_sd"] == pytest.approx((high - 0.5) / 2)
    assert variable.observe(["primary"])["state"]["probability_yes"] == pytest.approx(high)
    assert own.observe(["primary"])["state"]["probability_yes"] == pytest.approx(high)
    legacy = ActorBelief(BeliefSettings.from_config(
        {key: item for key, item in config.items() if key != "bayesian"}, set(config["sources"]),
    ), 0.5)
    neutral.observe(["advice", "primary"])
    legacy.observe(["advice", "primary"])
    assert neutral.probability == pytest.approx(legacy.probability)


def test_sources_use_lineage_corroboration_and_opposing_evidence():
    rows = {
        "first": signal("turnout", "clerk", 2, [1, 0]),
        "copy": signal("turnout", "clerk", 2, [1, 0]),
        "independent": signal("turnout", "reporter", 2, [1, 0]),
        "contradiction": signal("turnout", "monitor", -2, [1, 0]),
    }
    settings = BeliefSettings.from_config(belief_config(rows), set(rows))
    actor = ActorBelief(settings, 0.5)
    update = actor.observe(["first", "first", "copy", "independent", "contradiction"])
    assert [item["reason"] for item in update["effects"]] == [
        "new_origin", "repeated_source", "same_claim_origin", "new_origin", "new_origin",
    ]
    assert [item["applied_shift"] for item in update["effects"]] == pytest.approx([1, 0, 0, 1 / 3, -1])
    assert update["state"]["log_odds_shift"] == pytest.approx(1 / 3)
    starting = ActorBelief(settings, 0.9, ["first"])
    assert starting.observe(["first", "copy"])["state"]["probability_yes"] == 0.9


def test_expired_claim_retries_without_duplicate_commit(tmp_path):
    q = ForkQueue(tmp_path / "worker.sqlite")
    key = q.submit({"same": "job"})
    assert q.submit({"same": "job"}) == key
    lost = q.claim("crashed", 1, now=10)
    assert q.claim("second", 1, now=10.5) is None
    replacement = q.claim("second", 1, now=11)
    assert replacement["id"] == key and replacement["attempt"] == 2
    assert not q.finish(key, lost["token"], result={"bad": True}, now=11.25)
    assert q.finish(key, replacement["token"], result={"good": True}, now=11.25)
    assert q.finish(key, replacement["token"], result={"good": True}, now=12)
    assert not q.finish(key, replacement["token"], result={"bad": True}, now=12)
    assert q.status(key)["result"] == {"good": True}


@pytest.fixture(scope="module", params=(False, True), ids=("legacy", "bayesian"))
def belief_run(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("belief-run")
    config, profiles = _smoke_inputs()
    config["prescience"]["belief"] = belief_config({
        "schedule": signal("vote", "board", 2, [1, 0]), "cost": signal("cost", "staff", -1, [0, 1]),
        "service": signal("vote", "reporter", 1, [1, 0]),
    })
    if request.param:
        weights = Path(__file__).resolve().parents[1] / "fixtures" / "actor_encoder" / "fmri-encoder.json"
        config["prescience"]["belief"]["bayesian"] = {
            "reference_peer_weight": 0.5,
            "source_channels": {"schedule": "direct", "cost": "direct", "service": "peer"},
            "actor_profiles": {str(i): weight_mass(i * 10, i * 10 + 20) for i in range(4)},
            "encoder": {
                "checkpoint": json.loads(weights.read_bytes()),
                "histories": {str(i): {"reporter": [
                    {"high_stake": 1, "investment": 0.5, "reciprocated": int(i < 2)}
                ]} for i in range(4)},
            },
        }
    config["prescience"]["evidence_ranking"] = {"neutral_scale": 0.04, "reposts_per_actor": 1}
    config["event_config"]["initial_posts"].append({"poster_agent_id": 2, "source_id": "service",
        "content": "The transit board is studying evening service."})
    config["prescience"]["source_readouts"]["service"] = [0.55] * 7
    config["activation_schedule"] = [[0, 1, 2, 3]] * 2
    (root / "simulation_config.json").write_text(json.dumps(config))
    (root / "twitter_profiles.csv").write_text(profiles)
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_matched_twitter.py"
    output = root / "matched"
    command = [sys.executable, str(script), "--fixture-config", str(root / "simulation_config.json"),
               "--output-dir", str(output)]
    if request.param:
        command.append("--bayesian-comparison")
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return output


def test_oasis_belief_checkpoints_and_fork(belief_run):
    report = json.loads((belief_run / "report.json").read_bytes())["conditions"]
    stock = report["stock"]["forecast"]["pre_discussion"]["probability_yes"]
    for arm in ("text-only", "tribe-ranked", "tribe-shuffled"):
        assert report[arm]["belief_forecast"]["pre_discussion"] == stock
        assert report[arm]["belief_forecast"]["rounds"] == 2
    run = belief_run / "tribe-ranked"
    start, rounds = read_journal(run / JOURNAL_DIR)
    config = json.loads((run / "simulation_config.json").read_bytes())
    if comparison := config["prescience"].get("bayesian_comparison"):
        candidate = report["tribe-ranked"]["bayesian_forecast"]
        encoder = report["tribe-ranked"]["actor_encoder_forecast"]
        existing = report["tribe-ranked"]["belief_forecast"]
        assert candidate["mode"] == "fixed_feed_replay"
        assert candidate["pre_discussion"] == existing["pre_discussion"] == stock
        assert candidate["journal_sha256"] == existing["journal_sha256"]
        assert encoder["journal_sha256"] == existing["journal_sha256"]
        assert encoder["pre_discussion"] == candidate["pre_discussion"]
        assert encoder["variant"] == "fmri"
        assert all(len(actor["actor_encoder"]["reporter"]["state"]) == 12 for actor in encoder["actors"])
        assert all("bayesian" not in state for state in start["payload"]["actors"].values())
        assert all("bayesian_forecast" not in report[arm] for arm in ("stock", "text-only", "tribe-shuffled"))
        assert any(actor["bayesian"]["probability_sd"] > 0 for actor in candidate["actors"])
        replay = audit_run(run, config, include_replay=True)
        config["prescience"]["belief"]["bayesian"] = comparison
        policy = PrescienceTwitterConfig.from_simulation_config(config).belief
        ballots = json.loads((run / BALLOT_FILE).read_bytes())["phases"]["pre_discussion"]
        beliefs = beliefs_from_ballots(policy, ballots)
        for activation in replay["replay"]:
            beliefs[activation.repost.actor_id].observe(activation.state.observed_source_ids)
        assert pooled_beliefs(beliefs)["post_discussion"] == encoder["post_discussion"]
        assert encoder["post_discussion"] != pytest.approx(candidate["post_discussion"])
        assert candidate["post_discussion"] != pytest.approx(existing["post_discussion"])
        (belief_run / OUTCOME_FILE).write_text(json.dumps({
            "question": config["forecast"]["question"], "settlement_rule": config["forecast"]["settlement_rule"],
            "outcome": 1,
        }))
        assert _report_saved(belief_run)
        forecasts = json.loads((belief_run / "report.json").read_bytes())["conditions"]["tribe-ranked"]
        refreshed = forecasts["bayesian_forecast"]
        assert refreshed["brier_before"] == binary_brier(candidate["pre_discussion"], 1)
        assert refreshed["brier_after"] == binary_brier(candidate["post_discussion"], 1)
        assert refreshed["profile_config_sha256"] == candidate["profile_config_sha256"]
        assert forecasts["actor_encoder_forecast"]["brier_after"] == binary_brier(encoder["post_discussion"], 1)
        assert forecasts["actor_encoder_forecast"]["encoder_sha256"] == encoder["encoder_sha256"]
    for row in rounds:
        round_number = row["payload"]["round"]
        replay = execute_fork(fork_job(run, round_number, "tribe"))
        assert len(replay["choices"]) == 4 and not any(choice["changed"] for choice in replay["choices"])
    assert len(execute_fork(fork_job(run, 0, "text"))["choices"]) == 4


def test_tampered_checkpoint_cannot_be_replayed(belief_run, tmp_path):
    directory = tmp_path / JOURNAL_DIR
    shutil.copytree(belief_run / "tribe-ranked" / JOURNAL_DIR, directory)
    first = directory / "round-00000000.json"
    record = json.loads(first.read_bytes())
    record["payload"]["events"].clear()
    first.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Checkpoint digest"):
        read_journal(directory)
