import json

import numpy as np
import pytest

from scripts.collect_source_forecasts import body_digest, read_saved_forecast, request_body
from scripts.evaluate_source_ranking import Candidate, EventCase, evaluate_cases, fit_rankers


def test_saved_updates_are_bound_to_one_source_and_the_shared_prior(tmp_path):
    sources = [{"source_id": key, "post": f"Frozen report {key}"} for key in ("A", "B")]
    event = {"event_id": "binary-event", "question": "Will it pass?",
             "settlement_rule": "Yes if it passes", "source_cutoff_at": "2026-09-30T20:00:00Z",
             "sources": sources, "outcome": 1}
    prior = request_body(event, protocol="reasoned")
    requests = {source["source_id"]: request_body(event, prior=0.4, source=source, protocol="reasoned")
                for source in sources}
    assert "Frozen report" not in json.dumps(prior)
    assert "Frozen report A" in requests["A"]["messages"][-1]["content"]
    assert "Frozen report B" not in requests["A"]["messages"][-1]["content"]
    assert "starting Yes probability was 0.4" in requests["A"]["messages"][-1]["content"]
    assert '"outcome"' not in json.dumps(requests)
    saved = {"event_id": event["event_id"], "prior": {"probability_yes": 0.4, "request_sha256": body_digest(prior)},
             "sources": {key: {"probability_yes": 0.5, "request_sha256": body_digest(body)}
                         for key, body in requests.items()}}
    path = tmp_path / "forecasts.json"
    path.write_text(json.dumps(saved))
    assert read_saved_forecast(path, event, "reasoned") == saved
    saved["prior"]["probability_yes"] = 0.6
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Saved posterior used different inputs"):
        read_saved_forecast(path, event, "reasoned")


def test_direct_projection_and_weights_only_use_development_and_scores_are_paired():
    dev = [EventCase("dev", 0.5, 1, (Candidate("A", 0.5, 0.3), Candidate("B", 0.2, 0.9)))]
    held_out = [EventCase("test", 0.5, 1, (Candidate("C", 0.5, 0.4), Candidate("D", 0.2, 0.8)))]
    emotion = {key: np.array([value]) for key, value in zip("ABCD", (0, 1, 0, 1), strict=True)}
    response = {key: np.array([value, 0.0]) for key, value in zip("ABCD", (0, 1, 0, 1), strict=True)}
    features, models, diagnostics = fit_rankers(dev, emotion, response)
    altered = {**response, "C": np.array([1e6, 1e6]), "D": np.array([-1e6, -1e6])}
    _, _, changed = fit_rankers(dev, emotion, altered)
    assert diagnostics == changed
    assert diagnostics["pca_training_sources"] == 2
    result = evaluate_cases(held_out, features, models)
    assert result["prior_mean_brier"] == 0.25
    assert result["metrics"]["text-only"]["mean_brier"] == pytest.approx(0.36)
    for arm in ("text-plus-emotion", "text-plus-tribe-response"):
        metrics = result["metrics"][arm]
        assert metrics["mean_brier"] == pytest.approx(0.04)
        assert metrics["mean_brier_delta_vs_text"] == pytest.approx(-0.32)
        assert metrics["wins_ties_losses_vs_text"] == [1, 0, 0]
