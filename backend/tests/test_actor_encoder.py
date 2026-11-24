import json
from pathlib import Path

import pytest

from app.prescience.actor_encoder import HIDDEN, ActorEncoder
from app.prescience.belief import ActorBelief, BeliefSettings

WEIGHTS = Path(__file__).resolve().parents[1] / "fixtures" / "actor_encoder" / "fmri-encoder.json"


def test_trained_actor_encoder_reads_ordered_feedback_and_has_neutral_cold_start():
    model = ActorEncoder.from_export(json.loads(WEIGHTS.read_bytes()))
    assert model.encode_history([])["gain"] == 1.0
    supported = (1, 0.5, 1)
    contradicted = (1, 0.5, 0)
    first = model.encode_history([supported, contradicted])
    second = model.encode_history([contradicted, supported])
    assert len(first["state"]) == HIDDEN
    assert first["state"] != second["state"]
    assert 0.5 <= first["gain"] <= 1.5
    assert model.encode_history([contradicted] * 5)["gain"] < 1
    assert model.encode_history([supported] * 5)["gain"] > 1


def test_encoder_only_weights_peer_evidence_with_matching_feedback():
    def evidence(claim, origin):
        return {"claim": claim, "origin": origin, "log_odds_shift": 1.0, "confidence": 1.0, "latent": [0.0]}

    evidence_by_id = {"direct": evidence("a", "official"), "peer": evidence("b", "advisor")}
    config = {"strength": 0.5, "max_log_odds_shift": 2, "neural_weight": 0, "sources": evidence_by_id}
    policy = {
        "reference_peer_weight": 0.5, "source_channels": {"direct": "direct", "peer": "peer"},
        "actor_profiles": {str(actor): [0.0] * 25 + [1.0] + [0.0] * 25 for actor in range(2)},
    }
    history = [{"high_stake": 1, "investment": 0.5, "reciprocated": 1}] * 5
    policy["encoder"] = {
        "checkpoint": json.loads(WEIGHTS.read_bytes()), "histories": {
            "0": {"official": history, "advisor": history}, "1": {},
        },
    }
    settings = BeliefSettings.from_config({**config, "bayesian": policy}, set(evidence_by_id))
    first, second = [ActorBelief(settings, 0.5, actor_id=i) for i in range(2)]
    assert first.observe(["direct"])["state"]["probability_yes"] == second.observe(["direct"])["state"]["probability_yes"]
    evidence_effect = first.observe(["peer"])
    assert evidence_effect["effects"][0]["encoder_gain"] == first.encoded_sources["advisor"]["gain"]
    assert second.observe(["peer"])["effects"][0]["encoder_gain"] == 1.0
    assert evidence_effect["state"]["probability_yes"] != pytest.approx(second.probability)
