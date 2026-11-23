from pathlib import Path

import numpy as np
import pytest

from app.prescience.emotion_readout import N_VERTICES, score_response
from app.prescience.state_engine import EMOTIONS
from scripts.evaluate_readout_validation import evaluate, load_pairs, word_count


DATA = Path(__file__).resolve().parents[1] / "fixtures/readout_validation"


def test_checked_in_pairs_are_balanced_matched_and_disjoint():
    development = load_pairs(DATA / "development.jsonl")
    held_out = load_pairs(DATA / "held-out.jsonl")
    assert {item["id"] for item in development}.isdisjoint(item["id"] for item in held_out)
    texts = set()
    for pair in development + held_out:
        assert abs(word_count(pair["target"]) - word_count(pair["neutral"])) <= 2
        texts.update((pair["target"], pair["neutral"]))
    assert len(texts) == 72


@pytest.fixture
def directional_fixture():
    pairs = load_pairs(DATA / "held-out.jsonl")
    maps = np.zeros((len(EMOTIONS), N_VERTICES))
    maps[:, :len(EMOTIONS)] = np.eye(len(EMOTIONS))
    mask = np.arange(N_VERTICES) < len(EMOTIONS)
    responses = {
        f"{pair['id']}-{kind}": maps[EMOTIONS.index(pair["emotion"] if kind == "target" else "neutral")]
        for pair in pairs for kind in ("target", "neutral")
    }
    samples = {key: {"audio_seconds": 15.0} for key in responses}
    return pairs, responses, samples, maps, mask


def test_baseline_uses_only_neutral_scores_and_held_out_has_no_baseline(directional_fixture):
    _, _, _, maps, mask = directional_fixture
    development = evaluate(*directional_fixture, "development")
    held_out = evaluate(*directional_fixture, "held-out")
    expected = score_response(maps[EMOTIONS.index("neutral")], maps, mask).scores
    assert development["baseline"] == pytest.approx(expected)
    assert "baseline" not in held_out
    assert held_out["passes_proposal_criterion"]


def test_held_out_requires_a_positive_mean_in_each_emotion(directional_fixture):
    pairs, responses, *_ = directional_fixture
    for pair in pairs:
        if pair["emotion"] == "fear":
            target, neutral = f"{pair['id']}-target", f"{pair['id']}-neutral"
            responses[target], responses[neutral] = responses[neutral], responses[target]
    held_out = evaluate(*directional_fixture, "held-out")
    assert held_out["target_expected_sign_count"] == 15
    assert held_out["neutral_expected_sign_count"] == 15
    assert not held_out["passes_proposal_criterion"]
