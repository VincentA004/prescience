"""Compile a dated claims evidence pack into a runnable two-community world."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.bayesian_belief import AdviceProfile
from app.prescience.kalshi_benchmark import utc_time
from app.prescience.reference_class import CLAIMS_RELEASE, WeeklyClaims, claims_evidence
from scripts.benchmark_claims_forecasts import VINTAGE
from scripts.evaluate_bayesian_market import select_profiles
from scripts.run_tribe_clips import sha256_file, write_json

ROLES = {
    "reporter": ("research", "Labor reporter who shares relevant official releases.", 2, 0.50, 0.9),
    "analyst": ("research", "Analyst who compares claims data with historical changes.", 2, 0.66, 0.95),
    "editor": ("research", "Editor with a high threshold for forwarding material to the other community.", 1, 0.96, 0.85),
    "moderator": ("community", "Community moderator who forwards evidence to regular readers.", 1, 0.50, 0.85),
    "resident": ("community", "Reader who pays attention to timely stories shared by neighbors.", 1, 0.51, 0.72),
    "organizer": ("community", "Organizer who prefers evidence relevant to the community.", 1, 0.65, 0.78),
}
FOLLOWERS = {
    "reporter": ["analyst", "editor"], "analyst": ["editor"], "editor": ["moderator"],
    "moderator": ["organizer", "resident"], "organizer": ["resident"], "resident": ["organizer"],
}

def forecast_config(source_id: str, actors, history=()) -> dict:
    return {"scope": "initial-claims:one-release-ahead", "baseline_source_id": source_id,
            "source_groups": {source_id: "official-claims-series"}, "strategies": {actor: actor for actor in actors},
            "strength": 0.5, "history": list(history)}


def prepare(receipt_path: Path, history_path: Path, human_path: Path | None = None, skill_history=()) -> dict:
    receipt = json.loads(receipt_path.read_bytes())
    event = receipt["event"]
    cutoff, deadline = utc_time(event["source_cutoff_at"]), utc_time(receipt["forecast_deadline_at"])
    if cutoff > deadline or cutoff.date() <= VINTAGE:
        raise ValueError("Evidence cutoff must follow the history vintage and meet the forecast deadline")
    history_hash = sha256_file(history_path)
    if history_hash != receipt["historical_data_sha256"]:
        raise ValueError("The claims history changed after enrollment")
    reference = WeeklyClaims.load(history_path, VINTAGE)
    source_id, latest, threshold = claims_evidence(event)
    recent = reference.estimate(latest, threshold)
    if (source_id, latest, threshold, recent) != (
        receipt["source_id"], receipt["observed_claims"], receipt["threshold"], receipt["probability_yes"],
    ):
        raise ValueError("The release no longer agrees with the enrolled forecast receipt")
    sources = {row["source_id"]: row for row in event["sources"]}
    if any(utc_time(row["published_on"] + "T00:00:00Z").date() >= cutoff.date() for row in sources.values()):
        raise ValueError("Source publication must predate the evidence cutoff")
    if any(sha256(row["post"].encode()).hexdigest() != row["sha256"] for row in sources.values()):
        raise ValueError("Evidence text does not match the enrollment hashes")
    other_claims = [row for key, row in sources.items()
                    if key != source_id and row["publisher"] == "U.S. Department of Labor"]
    [earlier] = other_claims
    match = CLAIMS_RELEASE.search(earlier["post"])
    selected = CLAIMS_RELEASE.search(sources[source_id]["post"])
    if (match is None or selected is None or
            (utc_time(sources[source_id]["published_on"] + "T00:00:00Z") -
             utc_time(earlier["published_on"] + "T00:00:00Z")).days != 7):
        raise ValueError("A prior grounded in the release two weeks before the target is required")
    old = int(match[2].replace(",", ""))
    changes = reference.changes
    hits = sum(old + first + second >= threshold for first, second in zip(changes, changes[1:]))
    prior = (hits + 0.5) / len(changes)

    if human_path is not None:
        human = json.loads(human_path.read_bytes())
        if human["behavioral_gate_passed"] is not True:
            raise ValueError("Use the validated advice-taking calibration")
        profiles, _ = select_profiles(human["simulation_calibration"], ROLES)
        peer_weights = {key: AdviceProfile(tuple(weights)).peer_weight for key, weights in profiles.items()}
    else:
        peer_weights = dict.fromkeys(ROLES, 0.65)
    actors = {}
    official = sources[source_id]["publisher"]
    for actor, (group, role, attention, share, openness) in ROLES.items():
        actors[actor] = {
            "group": group, "role": role, "prior_yes": prior, "share_budget": 2,
            "profile": {"attention_slots": attention, "share_threshold": share, "openness": openness,
                        "affect_sensitivity": 0.45 if group == "research" else 0.7,
                        "source_trust": {official: 0.96, **dict.fromkeys(
                            (peer for peer in ROLES if peer != actor), peer_weights[actor],
                        )}},
        }
    evidence, events = [], []
    for source in sources.values():
        key = source["source_id"]
        direct = key == source_id
        context = source["publisher"] != "U.S. Department of Labor"
        tick = int(direct)
        evidence.append({
            "id": key, "claim": f"{source['publisher']}/{key}", "origin": source["publisher"],
            "content": source["post"], "probability_yes": recent if direct else None,
            "confidence": float(direct), "salience": 0.88 if direct else (0.74 if context else 0.4),
            "affect": ([0.05, 0.05, 0.15, 0.08, 0.65, 0.05, 0.25] if direct else
                       [0.05, 0.08, 0.2, 0.33, 0.5, 0.1, 0.15]),
            "available_tick": tick,
        })
        audience = ["research"] if direct else ["community"] if context else ["research", "community"]
        events.append({"tick": tick, "kind": "release", "source_id": key, "audience": audience})
    ticker = event["event_id"]
    return {
        "version": 1, "seed": 1904, "actors": actors, "followers": FOLLOWERS, "evidence": evidence, "events": events,
        "event_forecast": forecast_config(source_id, actors, skill_history),
        "forecast": {"event_id": ticker, "question": event["question"], "settlement_rule": event["settlement_rule"],
                     "source_cutoff_at": event["source_cutoff_at"], "forecast_deadline_at": receipt["forecast_deadline_at"]},
        "provenance": {
            "evidence": {key: {name: row[name] for name in ("sha256", "published_on", "url")}
                         for key, row in sources.items()},
            "history_sha256": history_hash, "history_vintage": VINTAGE.isoformat(),
            "enrollment_sha256": sha256_file(receipt_path),
            "human_calibration_sha256": sha256_file(human_path) if human_path else None,
            "historical_prior_yes": prior, "standalone_latest_release_yes": recent,
            "design": "Real pre-cutoff evidence and fixed official outcome. Roles, affect inputs, "
                      "network, and visibility schedule are modeled scenario assumptions.",
        },
        "demo_intervention": {"source_id": source_id, "audience": ["moderator"], "tick": 1},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("receipt", "history", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--human-calibration", type=Path)
    parser.add_argument("--skill-history", type=Path, help="JSON array of earlier skill records")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new world scenario path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(args.skill_history.read_bytes()) if args.skill_history else ()
    write_json(args.output, prepare(args.receipt, args.history, args.human_calibration, history))
