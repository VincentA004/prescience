import asyncio
import json
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest

from app.prescience.fork_queue import ForkQueue
from app.prescience.round_journal import fingerprint
from app.prescience.world_ensemble import members, plan
from scripts.export_forecast_replay import export_forecast_replay
from scripts.export_liquidity_replay import export_ensemble
from scripts.run_tribe_clips import write_json
from scripts.run_world_ensemble import MANIFEST, QUEUE, REPORT, enqueue, score_batch
from scripts.run_world_simulation import audit, checkpoint, run

BACKEND = Path(__file__).resolve().parents[1]
FIXTURES = BACKEND / "fixtures" / "world_simulation"
CLI = BACKEND / "scripts" / "run_world_ensemble.py"


async def make_parent(scenario, output):
    await run(Namespace(command="run", scenario=FIXTURES / scenario, output=output,
                        platform="memory", policy="state", through=0))
    return checkpoint(output, 0)


def batch_cli(*args):
    result = subprocess.run([sys.executable, str(CLI), *map(str, args)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_parallel_ensemble_is_repeatable_after_a_worker_is_killed(tmp_path):
    parent = tmp_path / "parent"
    wrapper = await make_parent("liquidity-run.json", parent)
    policy = wrapper["payload"]["actors"]["simulation"]["scenario"]["demo_intervention"]
    manifest = plan(wrapper, count=4, seed=7, through=4, platform="memory", intervention=policy)
    roster = list(members(manifest))
    assert len({item["id"] for item in roster}) == 8
    assert all(roster[index]["job"]["seed"] == roster[index + 1]["job"]["seed"] for index in range(0, 8, 2))

    uninterrupted, recovered = tmp_path / "uninterrupted", tmp_path / "recovered"
    batch_cli("run", "--from-run", parent, "--at", 0, "--through", 4, "--pairs", 4, "--seed", 7,
              "--platform", "memory", "--intervene", policy["source_id"], "--audience", *policy["audience"],
              "--workers", 1, "--output", uninterrupted)
    recovered.mkdir()
    write_json(recovered / MANIFEST, {"sha256": fingerprint(manifest), "manifest": manifest})
    queue = ForkQueue(recovered / QUEUE)
    enqueue(queue, roster)
    worker_code = """
from pathlib import Path
import sys, time
from app.prescience.fork_queue import ForkQueue
job = ForkQueue(Path(sys.argv[1])).claim('crash-test', 1.5)
assert job is not None
Path(sys.argv[2]).write_text(job['id'])
time.sleep(30)
"""
    marker = tmp_path / "leased"
    with subprocess.Popen([sys.executable, "-c", worker_code, str(queue.path), str(marker)], cwd=BACKEND) as worker:
        deadline = time.monotonic() + 10
        try:
            while not marker.exists() and worker.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.03)
            assert marker.read_text() == roster[0]["id"]
        finally:
            if worker.poll() is None:
                worker.kill()
    batch_cli("resume", "--output", recovered, "--workers", 2, "--lease-seconds", 0.5)
    a, b = (json.loads((path / REPORT).read_bytes()) for path in (uninterrupted, recovered))
    assert a["ensemble_sha256"] == b["ensemble_sha256"]
    assert a["execution"]["retried_jobs"] == 0
    assert b["execution"]["retried_jobs"] == 1
    assert b["execution"]["jobs_verified"] == 8
    assert queue.status(roster[0]["id"])["attempts"] == 2
    assert len(b["ensemble"]["members"]) == 8
    browser_archive = await export_ensemble(recovered)
    assert browser_archive == await export_ensemble(uninterrupted)
    futures, frames = browser_archive["futures"], browser_archive["frames"]
    assert browser_archive["pairs"] == 4
    assert {(future["pair"], future["arm"]) for future in futures} == {
        (pair, arm) for pair in range(1, 5) for arm in ("baseline", "intervention")
    }
    assert {future["frames"][0] for future in futures} == {0}
    for future, member in zip(futures, b["ensemble"]["members"], strict=True):
        timeline = [frames[index] for index in future["frames"]]
        assert [frame["tick"] for frame in timeline] == list(range(5))
        assert timeline[-1]["failure"] == future["failure"]
        assert timeline[-1]["events"][0]["outcome"] == future["outcome"] == member["value"]
    for path in b["representative_replays"].values():
        assert (await audit(recovered / path))["status"] == "verified"
    batch_cli("resume", "--output", recovered, "--workers", 1)
    assert json.loads((recovered / REPORT).read_bytes()) == b


@pytest.mark.asyncio
async def test_external_event_ensemble_scores_against_a_separate_outcome(tmp_path):
    parent, output = tmp_path / "parent", tmp_path / "ensemble"
    await make_parent("initial-claims-2026-11-25.json", parent)
    legacy_report = json.loads((parent / REPORT).read_bytes())
    legacy_report.pop("policy_reuses")
    write_json(parent / REPORT, legacy_report)
    batch_cli("run", "--from-run", parent, "--at", 0, "--through", 2, "--pairs", 2,
              "--platform", "memory", "--workers", 1, "--output", output)
    record = json.loads((output / REPORT).read_bytes())
    p_yes = record["ensemble"]["arms"]["baseline"]["probability_yes"]
    forecast = json.loads((parent / REPORT).read_bytes())["forecast"]
    evidence_replay = await export_forecast_replay(output)
    assert evidence_replay["event_id"] == forecast["event_id"]
    assert [future["number"] for future in evidence_replay["futures"]] == [1, 2]
    for future, member in zip(evidence_replay["futures"], record["ensemble"]["members"], strict=True):
        assert future["seed"] == str(member["seed"])
        assert future["journal_sha256"] == member["journal_sha256"]
        frames = [evidence_replay["frames"][index] for index in future["frames"]]
        assert [frame["tick"] for frame in frames] == [0, 1, 2]
        assert frames[-1]["probability"] == future["probability"] == member["value"] == p_yes
    outcome = tmp_path / "outcome.json"
    pending = score_batch(output, outcome)
    assert pending["brier"] is None and pending["timing"] == "hypothetical_replay"
    write_json(outcome, {**forecast, "outcome": 1})
    assert score_batch(output, outcome)["brier"]["baseline"] == pytest.approx((1 - p_yes) ** 2)
    record["ensemble"]["arms"]["baseline"]["probability_yes"] = 0
    write_json(output / REPORT, record)
    with pytest.raises(ValueError, match="intact"):
        score_batch(output, outcome)
