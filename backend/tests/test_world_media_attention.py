from copy import deepcopy
from hashlib import sha256

import pytest

from app.prescience.world_simulation import WorldSimulation


def scenario():
    sources = [
        {"id": "moment-1", "claim": "claim-1", "origin": "source", "content": "First moment"},
        {"id": "moment-2", "claim": "claim-2", "origin": "source", "content": "Second moment"},
    ]
    return {
        "version": 1, "seed": 19, "forecast": {"question": "Will the event resolve Yes?"},
        "actors": {actor: {"group": "viewers", "prior_yes": 0.5, "profile": {"attention_slots": 1}}
                   for actor in ("first", "second")},
        "followers": {"first": ["second"]}, "evidence": sources,
        "events": [{"kind": "release", "tick": 0, "source_id": row["id"], "audience": ["first"]} for row in sources],
        "media_attention": {
            "method": "tribe", "artifact_sha256": "a" * 64, "actor_weights": {"first": 0.75},
            "sources": {"moment-2": {"clip_sha256": "b" * 64, "start_seconds": 3, "end_seconds": 6, "score": 0.9,
                                     "content_sha256": sha256(sources[1]["content"].encode()).hexdigest()}},
        },
    }


@pytest.mark.asyncio
async def test_media_readout_only_changes_attention_for_viewers_and_survives_replay():
    config = scenario()
    control = WorldSimulation.from_scenario({key: value for key, value in config.items() if key != "media_attention"})
    simulation = WorldSimulation.from_scenario(config)
    ordinary, experiment = await control.step(), await simulation.step()
    assert ordinary["actors"]["first"]["observed_source_ids"] == experiment["actors"]["first"]["observed_source_ids"]
    assert ordinary["actors"]["first"]["attended_source_ids"] == ["moment-1"]
    assert experiment["actors"]["first"]["attended_source_ids"] == ["moment-2"]
    assert ordinary["probability_yes"] == experiment["probability_yes"] == 0.5
    assert experiment["actors"]["second"]["attention"] == []
    trace = experiment["actors"]["first"]["attention"][0]["media_attention"]
    assert trace["effective_salience"] == pytest.approx(0.8)
    assert trace["start_seconds"] == 3

    restored = WorldSimulation.from_snapshot(simulation.snapshot())
    forward = await simulation.step()
    assert await restored.step() == forward
    recipient = forward["actors"]["second"]["attention"][0]["media_attention"]
    assert recipient["weight"] == 0 and recipient["effective_salience"] == 0.5


def test_clip_readout_rejects_changed_source_content():
    config = deepcopy(scenario())
    config["evidence"][1]["content"] = "Edited version"
    with pytest.raises(ValueError, match="does not match source"):
        WorldSimulation.from_scenario(config)
