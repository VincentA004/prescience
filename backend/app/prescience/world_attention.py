"""Apply frozen observations of clip salience to an actor's limited attention."""

import re
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite

from .forecast_update import probability
from .world import Evidence


def _digest(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a SHA-256 digest")
    return value


@dataclass(frozen=True)
class ClipReadout:
    clip_sha256: str
    start_seconds: float
    end_seconds: float
    score: float


class MediaAttention:
    def __init__(self, config, sources, actors):
        self.artifact_sha256 = _digest(config["artifact_sha256"], "Readout artifact")
        self.method = config["method"]
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("Media attention needs a readout method")
        weights = config["actor_weights"]
        if weights.keys() - actors.keys():
            raise ValueError("Media attention weights refer to an unknown actor")
        self.actor_weights = {actor: probability(weight, "Media attention weight") for actor, weight in weights.items()}
        rows = config["sources"]
        if not rows or rows.keys() - sources.keys():
            raise ValueError("Media attention needs known evidence sources")
        self.readouts = {}
        for source_id, row in rows.items():
            source = sources[source_id]
            expected = sha256(source.content.encode()).hexdigest()
            if row["content_sha256"] != expected:
                raise ValueError(f"Media readout content does not match source {source_id}")
            start, end = row["start_seconds"], row["end_seconds"]
            if (any(type(value) not in (float, int) or not isfinite(value) for value in (start, end))
                    or not 0 <= start < end):
                raise ValueError(f"Invalid clip window for {source_id}")
            self.readouts[source_id] = ClipReadout(_digest(row["clip_sha256"], "Clip"),
                                                  start, end, probability(row["score"], "Clip salience"))

    def effective_salience(self, actor: str, source: Evidence, readout: ClipReadout) -> float:
        weight = self.actor_weights.get(actor, 0.0)
        return (1 - weight) * source.salience + weight * readout.score

    def deliver(self, actor: str, source: Evidence) -> Evidence:
        readout = self.readouts.get(source.id)
        if readout is None:
            return source
        return replace(source, salience=self.effective_salience(actor, source, readout))

    def explain(self, actor: str, source: Evidence) -> dict | None:
        if (readout := self.readouts.get(source.id)) is None:
            return None
        return {"method": self.method, "artifact_sha256": self.artifact_sha256,
                "clip_sha256": readout.clip_sha256, "start_seconds": readout.start_seconds,
                "end_seconds": readout.end_seconds, "readout_score": readout.score,
                "weight": self.actor_weights.get(actor, 0.0), "base_salience": source.salience,
                "effective_salience": self.effective_salience(actor, source, readout)}
