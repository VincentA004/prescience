"""Load cached TRIBE clip readouts for the OASIS runner."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .state_engine import EMOTIONS, validate_emotion_vector

CACHE_FILE = "multimodal-readouts.json"
RUN_INPUT_FILE = "multimodal-input.json"
VARIANTS = ("full", "audio_language")


def _cache_vector(values, name: str) -> list[float]:
    if not isinstance(values, list) or any(type(value) not in (int, float) for value in values):
        raise ValueError(f"{name} must be an array of numeric scores")
    return list(validate_emotion_vector(values, name))


@dataclass(frozen=True)
class ClipReadoutCache:
    raw: bytes
    sha256: str
    variant: str
    baseline: list[float]
    source_readouts: dict[str, list[float]]

    def run_input(self) -> dict[str, str]:
        return {"cache_sha256": self.sha256, "variant": self.variant}

    def controller_config(self, config: dict) -> dict:
        settings = config["prescience"]
        return {**config, "prescience": {
            **settings, "baseline": self.baseline, "source_readouts": self.source_readouts,
        }}


def load_clip_readouts(config: dict, config_dir: Path) -> ClipReadoutCache | None:
    if "multimodal_readouts" not in config:
        return None
    reference = config["multimodal_readouts"]
    if (
        not isinstance(reference, dict)
        or not isinstance(reference.get("file"), str)
        or not reference["file"].strip()
    ):
        raise ValueError("multimodal_readouts.file must identify a clip readout cache")
    variant = reference.get("variant", "full")
    if variant not in VARIANTS:
        raise ValueError("multimodal_readouts.variant must be full or audio_language")
    if "prescience" in config:
        settings = config["prescience"]
        if not isinstance(settings, dict) or {"baseline", "source_readouts"} & settings.keys():
            raise ValueError("With a multimodal cache, supply prescience settings without inline baseline or source_readouts")

    path = config_dir / reference["file"]
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if "sha256" in reference and reference["sha256"] != sha256:
        raise ValueError("Multimodal readout cache SHA-256 does not match the run config")

    try:
        cache = json.loads(raw)
        if (
            type(cache["schema_version"]) is not int
            or cache["schema_version"] != 1
            or tuple(cache["emotion_order"]) != EMOTIONS
        ):
            raise ValueError("Multimodal cache must use schema version 1 and the state engine's emotion order")
        data = cache["variants"][variant]
        baseline = _cache_vector(data["baseline"], "multimodal baseline")
        source_readouts = {
            source_id: _cache_vector(values, f"multimodal readout for {source_id!r}")
            for source_id, values in data["source_readouts"].items()
        }
        sources = cache["sources"]
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Malformed multimodal readout cache or missing variant") from error

    posts = config.get("event_config", {}).get("initial_posts", [])
    tagged_posts = [post for post in posts if "source_id" in post]
    if not tagged_posts:
        raise ValueError("Multimodal runs need at least one initial post with a source_id")
    for post in tagged_posts:
        source_id = post["source_id"]
        if not isinstance(source_id, str) or source_id not in source_readouts:
            raise ValueError(f"No cached multimodal readout for source {source_id!r}")
        source = sources.get(source_id) if isinstance(sources, dict) else None
        if (
            not isinstance(source, dict) or not isinstance(source.get("content"), str)
            or not source["content"].strip() or post.get("content") != source["content"]
        ):
            raise ValueError(f"Initial post content differs from the cached clip description for {source_id!r}")

    return ClipReadoutCache(raw, sha256, variant, baseline, source_readouts)
