from datetime import date

import pytest

from app.prescience.bayesian_belief import peer_trust
from app.prescience.belief import ActorBelief, BeliefSettings
from scripts.evaluate_real_advice import feedback_for, read_questions


def test_resolution_must_predate_the_advice_cutoff():
    records = {"forecaster": [
        {"resolved_on": "2014-08-01", "correct": 1},
        {"resolved_on": "2014-08-02", "correct": 0},
    ]}
    assert feedback_for(records, "forecaster", "2014-08-01") == ()
    assert feedback_for(records, "forecaster", "2014-08-02") == (records["forecaster"][0],)
    assert len(feedback_for(records, "forecaster", "2014-08-03")) == 2
    assert peer_trust([])["gain"] == 1
    assert peer_trust([1, 1])["gain"] > 1 > peer_trust([0, 0])["gain"]


def test_question_parser_respects_options_and_suspension(tmp_path):
    questions = tmp_path / "ifps.csv"
    questions.write_text(
        "ifp_id,q_type,n_opts,q_status,outcome,options,q_text,q_desc,date_start,date_closed,date_suspend\n"
        'regular,0,2,closed,a,"(a) Yes, (b) No",Question,Rule,8/1/14,8/10/14,8/9/14 0:00\n'
        'early,0,2,closed,b,"(a) Yes, (b) No",Question,Rule,8/1/14,8/10/14,8/7/14 0:00\n'
    )
    parsed = read_questions(questions)
    assert list(parsed) == ["regular"]
    assert parsed["regular"].cutoff == date(2014, 8, 8)


def test_dynamic_trust_changes_only_matched_peer_signal():
    settings = BeliefSettings.from_config({
        "strength": 0.5, "max_log_odds_shift": 2.0, "neural_weight": 0,
        "sources": {
            "release": {"claim": "release", "origin": "advisor", "log_odds_shift": 1,
                        "confidence": 1, "latent": [0]},
            "advice": {"claim": "peer", "origin": "advisor", "log_odds_shift": 1,
                       "confidence": 1, "latent": [0]},
        },
        "bayesian": {
            "reference_peer_weight": 0.5, "source_channels": {"release": "direct", "advice": "peer"},
            "actor_profiles": {str(i): [0] * 25 + [1] + [0] * 25 for i in range(2)},
            "dynamic_trust": {"0": {"advisor": [1, 1]}, "1": {"advisor": [0, 0]}},
        },
    }, {"release", "advice"})
    a, b = (ActorBelief(settings, 0.5, actor_id=i) for i in range(2))
    a.observe(["release"])
    b.observe(["release"])
    assert a.probability == b.probability
    observed = a.observe(["advice"])
    assert observed["effects"][0]["trust_gain"] == pytest.approx(1.2)
    b.observe(["advice"])
    assert a.probability > b.probability
