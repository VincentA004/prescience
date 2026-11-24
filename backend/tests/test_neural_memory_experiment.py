import json

import numpy as np
import pytest

from app.prescience.exposure_memory import Evidence, ExposureMemory
from scripts.collect_neural_memory_evidence import evidence_request, validate_evidence
from scripts.evaluate_neural_memory import exposure_run, score, synthetic
from scripts.run_tribe_clips import sha256_file


def test_synthetic_world_matches_bayes_and_only_independent_sharing_helps_more():
    result = synthetic()
    assert result["passed"]
    assert result["probability_mass"] == pytest.approx(1)
    assert result["maximum_posterior_error_vs_bayes"] < 1e-12


def test_actor_specific_memory_deduplicates_and_keeps_opposing_evidence():
    v = np.array([1.0, 0.0])
    first = Evidence("a", "release-a", 0.5, v)
    similar = Evidence("b", "release-b", 0.5, v)
    seen = ExposureMemory(0.5, discount=1)
    fresh = ExposureMemory(0.5, discount=1)
    assert seen.observe(first)["applied"] == 0.5
    assert seen.observe(first)["status"] == "repeated-source"
    assert seen.observe(Evidence("copy", "release-a", 0.5, v))["status"] == "same-origin"
    assert seen.observe(similar)["applied"] == 0.25
    assert fresh.observe(similar)["applied"] == 0.5
    assert seen.observe(Evidence("opposing", "release-c", -0.5, v))["applied"] == -0.5


def test_fixed_four_actor_exposures_have_one_ignored_duplicate_each():
    evidence = [Evidence(str(i), str(i), 0.5, np.array([1.0, i])) for i in range(4)]
    result = exposure_run(0.5, evidence, 1.0, 2.0)
    assert result["duplicate_exposures_ignored"] == 4
    assert result["discounted_updates"] == 8
    assert result["p_yes"] > result["private_crowd"]


def test_reader_excludes_outcome_and_requires_source_quote():
    event = {"source_cutoff_at": "2020-01-01T00:00:00Z", "question": "Will this pass?",
             "settlement_rule": "Yes if adopted", "outcome": "PRIVATE RESULT"}
    source = {"post": "A committee approved the proposal."}
    assert "PRIVATE RESULT" not in json.dumps(evidence_request(event, source))
    validate_evidence({"direction": "yes", "quote": "approved the proposal", "reason": "Committee approval supports Yes"}, source)
    with pytest.raises(ValueError, match="verbatim"):
        validate_evidence({"direction": "yes", "quote": "adopted the proposal", "reason": "Noise"}, source)


def test_scoring_weights_source_packs_equally_and_scores_each_shuffle(monkeypatch, tmp_path):
    names = ["text", "matched-tribe", "shuffled-tribe"]
    events = []
    rows = []
    outcomes = tmp_path / "outcomes"
    outcomes.mkdir()
    (tmp_path / "protocol.json").write_text("{}")
    for key, group, probability in (("event-A", "a", 1.0), ("event-B", "a", 1.0), ("event-C", "b", 0.0)):
        events.append({"event_id": key, "question": key, "settlement_rule": "Yes if approved",
                       "sources": [{"source_id": group}]})
        rows.append({"event_id": key, "source_pack": [group],
                     "arms": {"text": 0.5, "matched-tribe": probability, "shuffled-tribe": [0.0] * 8 + [1.0]},
                     "observed": {"matched-tribe": {"discounted_updates": 1}}})
        (outcomes / f"{key}.json").write_text(json.dumps({"question": key, "settlement_rule": "Yes if approved", "outcome": 1}))
    monkeypatch.setattr("scripts.evaluate_neural_memory._protocol", lambda _: ({"arm_names": names}, {"held-out": events}))
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({"protocol_sha256": sha256_file(tmp_path / "protocol.json"),
                                       "synthetic": {"passed": True}, "events": rows}))
    result = score(tmp_path, predictions)
    assert result["unique_source_packs"] == 2
    assert result["primary_brier"]["matched-tribe"] == 0.5
    assert result["primary_brier"]["shuffled-tribe"] == pytest.approx(8 / 9)
    assert result["matched_tribe_wins_vs_text"] == 2
    assert not result["scale_gate_passed"]
