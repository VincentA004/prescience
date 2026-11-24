import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.prescience.action_controller import ObservedPost
from app.prescience.evidence_ranking import EvidenceRanker, eligible_evidence
from scripts.run_matched_twitter import _smoke_inputs

NEUTRAL = (0.50,) * 7


def _ranker(variant):
    return EvidenceRanker.build(
        {"variant": variant, "reposts_per_actor": 1, "neural_weight": 0.5, "neutral_scale": 0.02},
        seed=1904, schedule=[[4], [4], [4]], question="Will employment rise in May?",
        sources={"a": "May employment", "b": "May employment", "c": "June retail"},
        readouts={"a": (0.8,) * 7, "b": NEUTRAL, "c": (0.51,) * 7},
    )


def test_candidate_ranking_changes_identity_without_increasing_the_budget():
    text, tribe, shuffled = (_ranker(variant) for variant in ("text", "tribe", "shuffled"))
    assert text.opportunities == tribe.opportunities == shuffled.opportunities
    assert sum(len(slots) for slots in tribe.opportunities.values()) == 1
    assert all(key != value for key, value in shuffled.readout_sources.items())
    assert sorted(shuffled.readouts.values()) == sorted(tribe.readouts.values())
    candidates = eligible_evidence(4, [ObservedPost(1, 0), ObservedPost(2, 1)], {1: "a", 2: "b"}, None, set())
    [scheduled] = tribe.opportunities[4]
    for round_number in range(3):
        choices = [ranker.decide(4, round_number, NEUTRAL, candidates) for ranker in (text, tribe, shuffled)]
        assert [decision.should_repost for decision, _ in choices] == [round_number == scheduled] * 3
        if round_number == scheduled:
            assert [detail.selected_source_id for _, detail in choices[:2]] == ["b", "a"]
    empty, trace = tribe.decide(4, scheduled, NEUTRAL, ())
    assert trace.opportunity and not empty.should_repost


def test_ranker_only_uses_observed_archived_sources_and_deduplicates_native_copies():
    posts = [
        ObservedPost(1, 0), ObservedPost(3, 2, 1),  # Two observations of source a.
        ObservedPost(4, 2), ObservedPost(5, 1, 4),  # Quote and its copy.
        ObservedPost(6, 1, 9),  # Copy of the actor's own source.
        ObservedPost(8, 0, 7),  # Previously reposted source.
    ]
    candidates = eligible_evidence(4, posts, {1: "a", 7: "b", 9: "c", 10: "unseen"}, "c", {7})
    assert [(candidate.source_id, candidate.post.post_id) for candidate in candidates] == [("a", 3)]


def test_ranked_runner_audits_evidence_and_shares_the_forecast_baseline(tmp_path):
    config, profiles = _smoke_inputs()
    config["activation_schedule"] = [[0, 1, 2, 3]] * 2
    config["event_config"]["initial_posts"].append({
        "poster_agent_id": 2, "source_id": "service", "content": "The transit board is studying evening service.",
    })
    config["prescience"]["source_readouts"]["service"] = [0.55] * 7
    config["prescience"]["evidence_ranking"] = {"neutral_scale": 0.04, "reposts_per_actor": 1}
    path = tmp_path / "simulation_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    path.with_name("twitter_profiles.csv").write_text(profiles, encoding="utf-8")
    output = tmp_path / "runs"
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_matched_twitter.py"
    result = subprocess.run(
        [sys.executable, str(script), "--fixture-config", str(path), "--output-dir", str(output)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    conditions = json.loads((output / "report.json").read_bytes())["conditions"]
    assert set(conditions) == {"stock", "text-only", "tribe-ranked", "tribe-shuffled"}
    for name, variant in (("text-only", "text"), ("tribe-ranked", "tribe"), ("tribe-shuffled", "shuffled")):
        case = conditions[name]
        assert case["passed"] and case["feed_refreshes"] == 8
        assert case["forecast"]["pre_discussion"] == conditions["stock"]["forecast"]["pre_discussion"]
        ranking = case["evidence_ranking"]
        assert ranking["variant"] == variant and ranking["repost_opportunities"] == 4
        assert case["observed_reposts"] == sum(ranking["successful_source_reposts"].values()) <= 4


def test_ranker_rejects_more_reposts_than_scheduled_activations():
    with pytest.raises(ValueError, match="exceeds"):
        EvidenceRanker.build(
            {"variant": "text", "reposts_per_actor": 2, "neutral_scale": 0.04},
            seed=1904, schedule=[[4]], question="Will employment rise?",
            sources={"a": "May employment", "b": "June retail"}, readouts={"a": NEUTRAL, "b": NEUTRAL},
        )
