import hashlib

import numpy as np
import pytest

from app.prescience.forecast_ranker import ForecastRanker, ResponseProjection, TrainingEvent
from app.prescience.action_controller import ObservedPost
from app.prescience.evidence_ranking import EvidenceRanker, eligible_evidence
from scripts.collect_semantic_relevance import semantic_request
from scripts.evaluate_forecast_ranker import score_event, summarize
from scripts.evaluate_source_ranking import Candidate, EventCase


def test_semantic_request_uses_only_the_selected_pre_event_source():
    source = {"source_id": "first", "post": "A frozen published report"}
    event = {"question": "Will inflation exceed 2%?", "settlement_rule": "Above a 2% year-over-year threshold",
             "source_cutoff_at": "2026-10-01T00:00:00Z", "sources": [source, {"post": "OTHER SOURCE"}],
             "outcome": "SETTLED YES"}
    messages = semantic_request(event, source)["messages"]
    prompt = messages[-1]["content"]
    assert event["settlement_rule"] in prompt and source["post"] in prompt
    assert "OTHER SOURCE" not in prompt and "SETTLED YES" not in prompt


def test_residual_training_excludes_held_out_vectors():
    events = [TrainingEvent({"a": 3, "b": 1, "c": 2}, {"a": .05, "b": .12, "c": -.10})]
    development = {"a": np.array([.0, .1]), "b": np.array([.9, .2]), "c": np.array([.2, .8])}
    one = ForecastRanker.fit(events, {**development, "held": np.array([-1e9, 0.0])})
    two = ForecastRanker.fit(events, {**development, "held": np.array([0.0, 1e9])})
    np.testing.assert_array_equal(one.projection.mean, two.projection.mean)
    np.testing.assert_array_equal(one.tribe_weights, two.tribe_weights)
    assert one.grade_weight == two.grade_weight


def test_replay_keeps_text_fixed_and_scores_all_shuffled_assignments():
    ranker = ForecastRanker(ResponseProjection(np.zeros(2), np.array([[1.0, 0.0]]), 1.0), .02, np.array([.03]))
    responses = {key: np.array([value, 0.0]) for key, value in zip("abcd", (0, 3, -1, -2), strict=True)}
    grades = {key: {"relevance": grade, "rationale": "Matches the threshold"}
              for key, grade in zip("abcd", (3, 2, 1, 0), strict=True)}
    sources = [{"source_id": key, "title": key.upper(), "post": f"Evidence {key}", "published_on": "2026-10-01",
                "publisher": "Source", "sha256": key} for key in grades]
    event = {"question": "Will it pass?", "settlement_rule": "Yes if it passes",
             "source_cutoff_at": "2026-10-02T00:00:00Z", "sources": sources}
    case = EventCase("event", .5, 1, (Candidate("a", .8, .4), Candidate("b", .5, .8),
                                      Candidate("c", .3, .5), Candidate("d", .2, .6)))
    replay = score_event(ranker, case, event, grades, responses)
    semantic, tribe, shuffled = [replay["arms"][arm] for arm in ("semantic", "tribe", "shuffled")]
    assert (semantic["source_id"], tribe["source_id"]) == ("a", "b")
    assert (semantic["brier"], tribe["brier"]) == pytest.approx((.36, .04))
    assert len(shuffled["brier_by_permutation"]) == shuffled["permutations"] == 9
    assert shuffled["mean_brier"] == pytest.approx(sum(shuffled["brier_by_permutation"]) / 9)
    assert all(row["source_id"] != row["readout_source_id"] for row in shuffled["example"]["ranking"])
    assert {row["source_id"]: row["semantic_score"] for row in semantic["ranking"]} == {
        row["source_id"]: row["semantic_score"] for row in tribe["ranking"]}
    assert all(row["score"] == pytest.approx(row["semantic_score"] + row["tribe_adjustment"]) for row in tribe["ranking"])
    assert summarize([replay])["tribe_wins_ties_losses"] == [1, 0, 0]


def test_runner_forecast_scores_bind_to_evidence_and_skip_previously_quoted_targets():
    posts = {"a": "Actual A", "b": "Actual B"}
    baseline = (0.5,) * 7
    payload = {"question": "Will it pass?", "settlement_rule": "Yes if it passes",
               "source_sha256": {key: hashlib.sha256(post.encode()).hexdigest() for key, post in posts.items()},
               "scores": {"a": {"grade": 2, "semantic_score": 0.02, "tribe_adjustment": -0.01},
                          "b": {"grade": 1, "semantic_score": 0.01, "tribe_adjustment": 0.02}}}
    kwargs = {"seed": 1904, "schedule": [[2]], "question": payload["question"], "sources": posts,
              "settlement_rule": payload["settlement_rule"], "readouts": {key: baseline for key in posts}}
    settings = {"variant": "tribe", "forecast_scores": payload}
    ranker = EvidenceRanker.build(settings, **kwargs)
    observed, roots = [ObservedPost(1, 0), ObservedPost(2, 1), ObservedPost(3, 0, 2)], {1: "a", 2: "b"}
    candidates = eligible_evidence(2, observed, roots, None, set())
    assert ranker.decide(2, 0, baseline, candidates)[1].selected_source_id == "b"
    candidates = eligible_evidence(2, observed, roots, None, set(), quoted_targets={2})
    assert ranker.decide(2, 0, baseline, candidates)[1].selected_source_id == "a"
    with pytest.raises(ValueError, match="frozen question, settlement rule, and source text"):
        EvidenceRanker.build(settings, **{**kwargs, "sources": {**posts, "b": "Changed text"}})
