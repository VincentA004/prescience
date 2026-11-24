import hashlib
import json

import numpy as np
import pytest

from app.prescience.emotion_readout import HEMISPHERE_ORDER, N_VERTICES
from app.prescience.multimodal import CACHE_FILE, load_clip_readouts
from app.prescience.state_engine import EMOTIONS
from scripts.run_tribe_clips import sha256_file, stage_clips
from scripts.score_tribe_clips import score_clips


@pytest.fixture
def clip_bundle(tmp_path):
    clips = []
    for source_id, role in (("item", "source"), ("neutral", "neutral_baseline")):
        asset = tmp_path / f"{source_id}.mp4"
        asset.write_bytes(source_id.encode())
        clips.append({"source_id": source_id, "role": role, "video": asset.name,
                      "sha256": sha256_file(asset), "content": "A clip about an agenda."})
    manifest = tmp_path / "clips.json"
    manifest.write_text(json.dumps({"clips": clips}))
    return manifest, clips


def test_stage_clips_verifies_video_bytes_on_retry(tmp_path, clip_bundle):
    manifest, clips = clip_bundle
    output = tmp_path / "run"
    digest = sha256_file(manifest)
    staged = stage_clips(manifest, digest, output)
    assert [sha256_file(path) for _, path in staged] == [clip["sha256"] for clip in clips]
    (tmp_path / clips[0]["video"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Video differs from the manifest"):
        stage_clips(manifest, digest, output)


@pytest.mark.parametrize("neutral_role", ["neutral_baseline", "neutral_reference"])
def test_score_clips_aligns_times_and_calibrates_only_on_baseline_clips(tmp_path, clip_bundle, neutral_role):
    manifest, clips = clip_bundle
    maps = np.random.default_rng(5).normal(size=(7, N_VERTICES))
    map_path = tmp_path / "maps.npz"
    np.savez(map_path, space="fsaverage5", hemispheres=HEMISPHERE_ORDER, emotions=EMOTIONS,
             maps=maps, cortex_mask=np.ones(N_VERTICES, dtype=bool))
    samples = {}
    timelines = []
    predictions = []
    for clip in clips:
        source = clip["source_id"]
        items = {}
        response = maps[0] if source == "item" else maps[1]
        for variant in ("full", "audio_language"):
            name = f"{variant}--{source}"
            if variant == "full":
                times, values = [[0, 1], [1, 1]], [response, -3 * response]
            else:
                times, values = [[0, 1]], [-response]
            items[variant] = {"timeline": name, "segments": times}
            timelines.extend([name] * len(times))
            predictions.extend(values)
        samples[source] = {"video_sha256": clip["sha256"], "variants": items}
    clips[1]["role"] = neutral_role
    manifest.write_text(json.dumps({"clips": clips}))
    (tmp_path / "input-manifest.json").write_bytes(manifest.read_bytes())
    predictions_path = tmp_path / "predictions.npz"
    np.savez(predictions_path, timelines=timelines, predictions=predictions)
    (tmp_path / "inference.json").write_text(json.dumps({
        "manifest_sha256": sha256_file(manifest), "predictions_sha256": sha256_file(predictions_path),
        "samples": samples,
    }))

    scored = score_clips(tmp_path, map_path)
    assert scored["variants"]["full"]["source_readouts"]["item"][0] == pytest.approx(1)
    assert scored["variants"]["audio_language"]["source_readouts"]["item"][0] == pytest.approx(0)
    assert scored["provenance"]["alignment"]["item"]["excluded_segments"] == {"full": 1, "audio_language": 0}
    assert set(scored["variants"]["full"]["source_readouts"]) == {"item"}

    if neutral_role == "neutral_reference":
        assert all("baseline" not in data for data in scored["variants"].values())
        assert set(scored["variants"]["full"]["correlations"]) == {"item", "neutral"}
        return
    assert scored["variants"]["full"]["baseline"][1] == pytest.approx(1)
    assert scored["variants"]["audio_language"]["baseline"][1] == pytest.approx(0)

    raw = json.dumps(scored).encode()
    (tmp_path / CACHE_FILE).write_bytes(raw)
    config = {"multimodal_readouts": {"file": CACHE_FILE, "variant": "audio_language",
                                     "sha256": hashlib.sha256(raw).hexdigest()},
              "event_config": {"initial_posts": [{"source_id": "item", "content": clips[0]["content"]}]}}
    assert load_clip_readouts(config, tmp_path).baseline[1] == pytest.approx(0)
    config["event_config"]["initial_posts"][0]["content"] = "Different evidence"
    with pytest.raises(ValueError, match="content differs"):
        load_clip_readouts(config, tmp_path)
    (tmp_path / CACHE_FILE).write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_clip_readouts(config, tmp_path)
