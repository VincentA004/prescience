import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.prescience.belief import ActorBelief, BeliefSettings
from app.prescience.fork_queue import ForkQueue
from app.prescience.policy_fork import execute_fork, fork_job
from app.prescience.round_journal import JOURNAL_DIR, read_journal
from scripts.run_matched_twitter import _smoke_inputs


def signal(claim, origin, shift, latent):
    return {"claim": claim, "origin": origin, "log_odds_shift": shift, "confidence": 1.0, "latent": latent}


def belief_config(sources):
    return {"strength": 0.5, "max_log_odds_shift": 2.0, "neural_weight": 1.0, "sources": sources}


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


@pytest.fixture(scope="module")
def belief_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("belief-run")
    config, profiles = _smoke_inputs()
    config["prescience"]["belief"] = belief_config({
        "schedule": signal("vote", "board", 2, [1, 0]), "cost": signal("cost", "staff", -1, [0, 1]),
        "service": signal("vote", "reporter", 1, [1, 0]),
    })
    config["prescience"]["evidence_ranking"] = {"neutral_scale": 0.04, "reposts_per_actor": 1}
    config["event_config"]["initial_posts"].append({"poster_agent_id": 2, "source_id": "service",
        "content": "The transit board is studying evening service."})
    config["prescience"]["source_readouts"]["service"] = [0.55] * 7
    config["activation_schedule"] = [[0, 1, 2, 3]] * 2
    (root / "simulation_config.json").write_text(json.dumps(config))
    (root / "twitter_profiles.csv").write_text(profiles)
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_matched_twitter.py"
    output = root / "matched"
    result = subprocess.run([sys.executable, str(script), "--fixture-config", str(root / "simulation_config.json"),
                             "--output-dir", str(output)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return output


def test_oasis_belief_checkpoints_and_fork(belief_run):
    report = json.loads((belief_run / "report.json").read_bytes())["conditions"]
    stock = report["stock"]["forecast"]["pre_discussion"]["probability_yes"]
    for arm in ("text-only", "tribe-ranked", "tribe-shuffled"):
        assert report[arm]["belief_forecast"]["pre_discussion"] == stock
        assert report[arm]["belief_forecast"]["rounds"] == 2
    run = belief_run / "tribe-ranked"
    _, rounds = read_journal(run / JOURNAL_DIR)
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
