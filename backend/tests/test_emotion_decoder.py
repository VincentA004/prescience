import numpy as np
import pytest

from app.prescience.emotion_decoder import EmotionDecoder
from app.prescience.state_engine import EMOTIONS
from scripts.probe_emotion_decoder import Stimuli, metrics


def test_decoder_recovers_each_class_without_favoring_repeated_neutrals():
    examples = np.eye(len(EMOTIONS))
    neutral = examples[EMOTIONS.index("neutral")]
    repeated = np.vstack([examples, np.tile(neutral, (12, 1))])
    labels = [*EMOTIONS, *(["neutral"] * 12)]
    balanced = EmotionDecoder.fit((examples, examples * 20 + 2), list(EMOTIONS))
    decoder = EmotionDecoder.fit((repeated, repeated * 20 + 2), labels)
    test_blocks = (examples * 0.8, examples * 16 + 2)

    np.testing.assert_allclose(decoder.scores(test_blocks), balanced.scores(test_blocks))
    np.testing.assert_array_equal(decoder.scores(test_blocks).argmax(axis=1), np.arange(len(EMOTIONS)))


def test_decoder_requires_matching_development_and_inference_layouts():
    examples = np.eye(len(EMOTIONS))
    with pytest.raises(ValueError, match="all seven labels"):
        EmotionDecoder.fit((examples[:-1],), list(EMOTIONS[:-1]))
    decoder = EmotionDecoder.fit((examples,), list(EMOTIONS))
    with pytest.raises(ValueError, match="frozen development feature layout"):
        decoder.scores((examples[:, :-1],))


def test_directional_gate_can_pass_with_chance_level_balanced_accuracy():
    emotions = [emotion for emotion in EMOTIONS if emotion != "neutral"]
    pairs = [
        (f"{emotion}-{i}", emotion, f"{emotion}-{i}-target", f"{emotion}-{i}-neutral")
        for emotion in emotions
        for i in range(3)
    ]
    stimuli = Stimuli(pairs, {}, {}, {}, {}, {})
    scores = np.zeros((2 * len(pairs), len(EMOTIONS)))
    scores[::2, EMOTIONS.index("neutral")] = 3
    scores[1::2, EMOTIONS.index("neutral")] = 4
    for i, (_, emotion, _, _) in enumerate(pairs):
        scores[2 * i, EMOTIONS.index(emotion)] = 1

    result = metrics(stimuli, scores)
    assert result["proposal_gate"] is True
    assert result["both_directions_correct"] == 18
    assert result["balanced_accuracy"] == pytest.approx(1 / len(EMOTIONS))
