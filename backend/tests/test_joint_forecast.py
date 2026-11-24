import json

import pytest

from app.prescience.joint_forecast import joint_request


def test_joint_forecast_only_moves_for_new_observed_evidence():
    request = joint_request(question="Above 215,000?", settlement_rule="Yes at 215,000 or more.",
                            as_of="2026-10-29T12:25:00Z", actor="Independent actor", prior=0.6,
                            initial_sources={"old"}, observed={"old": "Estimate", "new": "First report"})
    response = {"assessment": "The prior-week report was below the threshold.",
                "probability_yes": 0.2, "supporting_observation_ids": ["new"]}
    result = request.revise(json.dumps(response), "stop", 0.5)
    assert result["probability_yes"] == pytest.approx(0.4)
    assert result["supporting_observation_ids"] == ["new"]
    for source in ("old", "unseen"):
        with pytest.raises(ValueError, match="not observed"):
            request.revise(json.dumps({**response, "supporting_observation_ids": [source]}), "stop", 0.5)
    assert request.revise(json.dumps({**response, "supporting_observation_ids": []}), "stop", 1)["probability_yes"] == 0.6
