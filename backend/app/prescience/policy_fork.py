"""Counterfactual ranking on recorded, fixed actor/round inputs."""

import json
from pathlib import Path

from .action_controller import ObservedPost
from .evidence_ranking import EvidenceCandidate
from .multimodal import load_clip_readouts
from .round_journal import JOURNAL_DIR, fingerprint, read_journal
from .twitter_config import PrescienceTwitterConfig

VARIANTS = ("text", "tribe", "shuffled")


def fork_job(run_dir: Path, round_number: int, variant: str) -> dict:
    from .twitter_audit import audit_run

    config = json.loads((run_dir / "simulation_config.json").read_bytes())
    audit_run(run_dir, config)
    _, rounds = read_journal(run_dir / JOURNAL_DIR)
    checkpoint = next((row for row in rounds if row["payload"]["round"] == round_number), None)
    if checkpoint is None:
        raise ValueError(f"Round {round_number} has no committed checkpoint")
    readouts = load_clip_readouts(config, run_dir)
    config = readouts.controller_config(config) if readouts is not None else config
    return {"config": config, "checkpoint": checkpoint, "variant": variant}


def execute_fork(job: dict) -> dict:
    variant = job["variant"]
    checkpoint = job["checkpoint"]
    frame = checkpoint["payload"]
    if variant not in VARIANTS or checkpoint["sha256"] != fingerprint(frame):
        raise ValueError("Invalid policy variant or checkpoint digest")
    config = job["config"]
    base = config["prescience"]
    branch = {**config, "prescience": {**base, "evidence_ranking": {**base["evidence_ranking"], "variant": variant}}}
    ranker = PrescienceTwitterConfig.from_simulation_config(branch).ranking
    round_number = frame["round"]
    choices = []
    for row in frame["events"]:
        if row["event"] != "decision":
            continue
        candidates = tuple(EvidenceCandidate(item["source_id"], ObservedPost(**item["post"]))
                           for item in row["fork_candidates"])
        _, decision = ranker.decide(row["actor_id"], round_number, tuple(row["state"]["decayed_state"]), candidates)
        if decision.opportunity != row["evidence"]["opportunity"]:
            raise ValueError("A branch changed the assigned repost schedule")
        recorded = row["evidence"]["selected_source_id"]
        choices.append({"actor_id": row["actor_id"], "opportunity": decision.opportunity,
                        "candidate_ids": [item.source_id for item in candidates], "recorded_source": recorded,
                        "fork_source": decision.selected_source_id, "changed": recorded != decision.selected_source_id})
    return {"round": round_number, "checkpoint_sha256": checkpoint["sha256"], "variant": variant, "choices": choices}
