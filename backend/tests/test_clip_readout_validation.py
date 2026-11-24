import hashlib
import json

import pytest

from app.prescience.state_engine import EMOTIONS
from scripts.evaluate_clip_readout_validation import TARGETS, evaluate_pairs, load_validation_pairs


def _manifest(split, count):
    pairs, clips = [], []
    for emotion in TARGETS:
        for index in range(count):
            pair_id = f"{emotion}-{index}"
            target_id, neutral_id = f"{pair_id}-target", f"{pair_id}-neutral"
            pairs.append({
                "id": pair_id, "emotion": emotion, "target_source_id": target_id, "neutral_source_id": neutral_id,
            })
            neutral_role = "neutral_baseline" if split == "development" else "neutral_reference"
            for source_id, role in ((target_id, "source"), (neutral_id, neutral_role)):
                clips.append({
                    "source_id": source_id, "role": role, "video": f"{source_id}.mp4",
                    "content": source_id, "sha256": hashlib.sha256(source_id.encode()).hexdigest(),
                })
    return {"split": split, "pairs": pairs, "clips": clips}


def _readouts(pairs):
    variants = {variant: {"correlations": {}, "baseline": [0.5] * len(EMOTIONS)}
                for variant in ("full", "audio_language")}
    for pair in pairs:
        index = EMOTIONS.index(pair["emotion"])
        neutral_index = EMOTIONS.index("neutral")
        target_r = [0.0] * len(EMOTIONS)
        neutral_r = [0.0] * len(EMOTIONS)
        target_r[index] = 0.4
        neutral_r[neutral_index] = 0.3
        variants["full"]["correlations"][pair["target_source_id"]] = target_r
        variants["full"]["correlations"][pair["neutral_source_id"]] = neutral_r
        variants["audio_language"]["correlations"][pair["target_source_id"]] = neutral_r
        variants["audio_language"]["correlations"][pair["neutral_source_id"]] = target_r
    return {"variants": variants, "provenance": {}}


def test_pilot_reports_the_paired_visual_difference_without_running_the_heldout_gate():
    split, pairs = load_validation_pairs(json.dumps(_manifest("development", 1)).encode())
    report = evaluate_pairs(split, pairs, _readouts(pairs))
    assert report["pairs"] == 6
    assert report["variants"]["full"]["both_expected_sign_count"] == 6
    assert report["variants"]["audio_language"]["both_expected_sign_count"] == 0
    assert "passes_proposal_criterion" not in report["variants"]["full"]
    assert report["pair_results"][0]["full_minus_audio_language"] == pytest.approx({
        "target_map_delta_r": 0.8, "neutral_map_delta_r": 0.6,
    })


def test_heldout_gate_also_requires_a_positive_mean_for_every_emotion():
    split, pairs = load_validation_pairs(json.dumps(_manifest("held-out", 3)).encode())
    readouts = _readouts(pairs)
    report = evaluate_pairs(split, pairs, readouts)
    assert report["variants"]["full"]["passes_proposal_criterion"]
    assert not report["variants"]["audio_language"]["passes_proposal_criterion"]
    target_index = EMOTIONS.index(pairs[0]["emotion"])
    for pair in pairs[:3]:
        readouts["variants"]["full"]["correlations"][pair["target_source_id"]][target_index] = -0.1
    report = evaluate_pairs(split, pairs, readouts)
    summary = report["variants"]["full"]
    assert summary["target_expected_sign_count"] == 15
    assert summary["neutral_expected_sign_count"] == 18
    assert not summary["passes_proposal_criterion"]
    assert "baseline" not in summary


def test_heldout_manifest_rejects_neutral_calibration_roles():
    manifest = _manifest("held-out", 3)
    manifest["clips"][1]["role"] = "neutral_baseline"
    with pytest.raises(ValueError, match="neutral_reference"):
        load_validation_pairs(json.dumps(manifest).encode())
