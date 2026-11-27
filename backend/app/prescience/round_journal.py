"""Publish atomic, hash-linked checkpoints at committed OASIS round boundaries."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

JOURNAL_DIR = "prescience_rounds"


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def initial_payload(actors: dict) -> dict:
    return {"version": 1, "actors": actors}


def round_payload(round_number: int, events: list[dict], actors: dict, previous: str) -> dict:
    return {"round": round_number, "previous": previous,
            "events": sorted(events, key=lambda event: event["actor_id"]), "actors": actors}


def _publish(path: Path, payload: dict) -> str:
    digest = fingerprint(payload)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(canonical({"sha256": digest, "payload": payload}) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.link(tmp, path)  # An already committed round cannot be overwritten.
        finally:
            tmp.unlink()
    return digest


class RoundJournal:
    def __init__(self, directory: Path, initial: dict):
        self.directory = directory
        directory.mkdir(exist_ok=False)
        self.head = _publish(directory / "initial.json", initial_payload(initial))
        self.last_round = -1

    def append(self, round_number: int, events: list[dict], actors: dict) -> None:
        if type(round_number) is not int or round_number <= self.last_round:
            raise ValueError("Journal rounds must be committed in increasing order")
        payload = round_payload(round_number, events, actors, self.head)
        self.head = _publish(self.directory / f"round-{round_number:08d}.json", payload)
        self.last_round = round_number


def _read(path: Path) -> dict:
    wrapper = json.loads(path.read_bytes())
    if wrapper["sha256"] != fingerprint(wrapper["payload"]):
        raise ValueError(f"Checkpoint digest disagrees with {path.name}")
    return wrapper


def read_journal(directory: Path) -> tuple[dict, list[dict]]:
    initial = _read(directory / "initial.json")
    if initial["payload"]["version"] != 1:
        raise ValueError("Unsupported Prescience round journal version")
    rounds = []
    parent = initial["sha256"]
    last = -1
    for path in sorted(directory.glob("round-*.json")):
        wrapper = _read(path)
        data = wrapper["payload"]
        if (data["previous"] != parent or type(data["round"]) is not int or data["round"] <= last
                or path.name != f"round-{data['round']:08d}.json"):
            raise ValueError(f"Broken checkpoint chain at {path.name}")
        rounds.append(wrapper)
        parent, last = wrapper["sha256"], data["round"]
    return initial, rounds
