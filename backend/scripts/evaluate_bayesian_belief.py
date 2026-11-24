"""Evaluate actor-specific Bayesian advice weights on held-out BEAST revisions."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.bayesian_belief import PEER_WEIGHTS, AdviceHistory, AdviceProfile
from scripts.run_tribe_clips import sha256_file, write_json

ANIMALS = ("ants", "bees", "flamingos", "cranes", "crickets")
SOURCE_COMMIT = "5f7d400e5271780ae5e92b716dece1536998b236"
SOURCE_SHA256 = {
    "data_waves123.txt": "393ea1204143b261dcac7e5ba7304f059cd2caa83098ceb555bbd5add97958bb",
    "data_tasks123.txt": "8d51c1c560c2f740afdcdcec0429da39934b1637240d8800375f04889624ecb8",
}
PROTOCOL = {
    "train": "Five participant folds per cohort. Learn the population prior and noise from other "
             "participants' early trials, then condition only on each held-out participant's early trials.",
    "primary": "Experiment 1 wave 1 calibrates each actor. Waves 2 and 3 assess normalized MAE, "
               "averaged across participants with a later wave.",
    "replication": "Experiment 2 independent participants. The first two animal-estimation rounds "
                   "calibrate an actor. The remaining three rounds assess the prediction.",
    "controls": "No revision, one shared weight, and the expected loss for a different held-out "
                "actor's weight from the same fold.",
    "scoring": "Absolute revision error divided by max(1, |own estimate|, |peer estimate|). "
               "Include revisions that overshoot or move away from advice. "
               "Bootstrap participant-level paired differences.",
    "gate": "Upper 95% bounds below zero versus shared and shuffled in the primary cohort, "
            "and lower mean error than both in the replication cohort.",
}


@dataclass(frozen=True)
class Revision:
    own: float
    peer: float
    reported: float

    @property
    def scale(self):
        return max(1.0, abs(self.own), abs(self.peer))

    def error(self, weight):
        prediction = self.own + weight * (self.peer - self.own)
        return abs(prediction - self.reported) / self.scale


def _revision(row, keys):
    values = [row[key].strip() for key in keys]
    if any(value in ("", "NA") for value in values):
        return None
    values = tuple(map(float, values))
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Expected finite count estimates")
    return Revision(*values)


def read_waves(path):
    participants = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            actor_id = row["session"], row["playerNr"]
            if actor_id in participants:
                raise ValueError("Duplicate participant in the wave table")
            waves = {}
            for number, suffix in enumerate(("", "_R", "_RR"), 1):
                trials = [
                    _revision(row, (animal + suffix, f"obsSocialInfo{i}{suffix}", animal + "_revised" + suffix))
                    for i, animal in enumerate(ANIMALS, 1)
                ]
                trials = [trial for trial in trials if trial is not None]
                if trials:
                    waves[f"wave-{number}"] = trials
            participants[actor_id] = waves
    return [(waves["wave-1"], {key: trials for key, trials in waves.items() if key != "wave-1"})
            for _, waves in sorted(participants.items())]


def read_replication(path):
    participants = defaultdict(dict)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            trial = _revision(row, ("firstEstimate", "observedEstimate", "secondEstimate"))
            if trial is None:
                continue
            period = int(row["period"])
            rounds = participants[row["uniquePlayerNr"]]
            if period in rounds:
                raise ValueError("Duplicate participant round in the task table")
            rounds[period] = trial
    cases = []
    for _, rounds in sorted(participants.items()):
        if len(rounds) != 5:
            raise ValueError("Expected five estimation trials across the ordered tasks")
        trials = [rounds[period] for period in sorted(rounds)]
        cases.append((trials[:2], {"later-trials": trials[2:]}))
    return cases


def history(trials):
    state = AdviceHistory()
    for trial in trials:
        state = state.observe(trial.own, trial.peer, trial.reported, trial.scale)
    return state


def fit_population(histories):
    denominator = math.fsum(item.disagreement_squared for item in histories)
    if denominator <= 0:
        raise ValueError("Population fitting requires informative disagreements")
    shared = min(1.0, max(0.0, math.fsum(item.disagreement_times_revision for item in histories) / denominator))
    best = None
    for spread in (0.08, 0.16, 0.28, 0.45):
        prior = AdviceProfile.from_log_masses(-0.5 * ((weight - shared) / spread) ** 2 for weight in PEER_WEIGHTS)
        for noise in (0.015, 0.03, 0.06, 0.12, 0.24):
            evidence = math.fsum(prior.condition(item, noise)[1] for item in histories)
            if best is None or evidence > best["log_evidence"]:
                best = {"prior": prior, "shared_weight": shared, "spread": spread, "noise": noise,
                        "log_evidence": evidence}
    return best


def evaluate(cases):
    histories = [history(trials) for trials, _ in cases]
    participant_errors = defaultdict(list)
    parameters = []
    for train, test in KFold(5, shuffle=True, random_state=33).split(histories):
        fitted = fit_population([histories[i] for i in train])
        prior, noise, shared = fitted["prior"], fitted["noise"], fitted["shared_weight"]
        weights = np.array([prior.condition(histories[i], noise)[0].peer_weight for i in test])
        parameters.append({k: fitted[k] for k in ("shared_weight", "spread", "noise")})
        for i, actor in enumerate(test):
            held_out = cases[actor][1]
            if not held_out:
                continue
            shuffled = np.delete(weights, i)
            all_errors = []
            for phase, trials in held_out.items():
                values = [
                    (trial.error(0), trial.error(shared), trial.error(weights[i]), trial.error(shuffled).mean())
                    for trial in trials
                ]
                all_errors.extend(values)
                participant_errors[phase].append(np.mean(values, axis=0))
            participant_errors["overall"].append(np.mean(all_errors, axis=0))
    names = ("no_revision", "shared", "personalized", "shuffled")
    rng = np.random.default_rng(34)
    summaries = {}
    for phase, values in participant_errors.items():
        scores = np.asarray(values) * 100
        resamples = rng.integers(len(scores), size=(4000, len(scores)))
        differences = {}
        for control in ("shared", "shuffled"):
            paired = scores[:, 2] - scores[:, names.index(control)]
            differences[control] = {
                "delta": float(paired.mean()),
                "interval_95": np.quantile(paired[resamples].mean(axis=1), [0.025, 0.975]).tolist(),
            }
        summaries[phase] = {
            "participants": len(scores), "normalized_mae_points": dict(zip(names, scores.mean(axis=0).tolist())),
            "personalized_minus_control": differences,
        }
    return {"assessment": summaries, "fit_only_parameters": parameters}


def run(source):
    actual_hashes = {file: sha256_file(source / file) for file in SOURCE_SHA256}
    if actual_hashes != SOURCE_SHA256:
        raise ValueError("Use the pinned BEAST data tables")
    waves = read_waves(source / "data_waves123.txt")
    independent = read_replication(source / "data_tasks123.txt")
    primary, replication = evaluate(waves), evaluate(independent)
    p = primary["assessment"]["overall"]["personalized_minus_control"]
    r = replication["assessment"]["overall"]["personalized_minus_control"]
    passed = all(item["interval_95"][1] < 0 for item in p.values()) and all(item["delta"] < 0 for item in r.values())
    calibration = None
    if passed:
        histories = [history(early) for early, _ in waves]
        fitted = fit_population(histories)
        profiles = [fitted["prior"].condition(item, fitted["noise"])[0] for item in histories]
        calibration = {
            "reference_peer_weight": fitted["shared_weight"], "peer_weight_grid": PEER_WEIGHTS,
            "profile_pool": [profile.probabilities for profile in profiles],
            "calibration": "Only Experiment 1 wave 1 trials; profiles in deterministic participant order.",
        }
    return {
        "protocol": PROTOCOL, "source_commit": SOURCE_COMMIT, "source_sha256": actual_hashes,
        "primary": primary, "replication": replication,
        "behavioral_gate_passed": passed, "simulation_calibration": calibration,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    write_json(args.output, run(args.source))
