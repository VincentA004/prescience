"""Freeze, run, and audit all held-out Kalshi contracts using the current Prescience engine."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import ollama
from app.openrouter import OpenRouterSettings
from app.prescience.forecast import BALLOT_FILE, SHARED_BALLOT_FILE
from app.prescience.forecast_report import binary_brier
from app.prescience.kalshi_benchmark import benchmark_source_hashes
from app.prescience.reference_class import WeeklyClaims
from app.prescience.twitter_audit import audit_run
from scripts.benchmark_claims_forecasts import SERIES, VINTAGE, configure_claims, on_observed_feeds
from scripts.collect_semantic_relevance import GRADE_OPTIONS, read_grades
from scripts.collect_source_forecasts import read_cohorts, read_saved_forecast
from scripts.evaluate_belief_replay import _resolution, _settings
from scripts.evaluate_forecast_update import market_case
from scripts.evaluate_source_ranking import read_experiment_inputs
from scripts.run_kalshi_controls import _publish_retry
from scripts.run_matched_twitter import POLICIES
from scripts.run_tribe_clips import sha256_file, write_json

ROUNDS = 3
ACTORS = 6
RUNNER = Path(__file__).with_name("run_matched_twitter.py").resolve()


def read_json(path: Path):
    return json.loads(path.read_bytes())


def prepare(root: Path, archive: Path, cached: Path, history: Path, calibration: Path) -> None:
    forecasts = cached / "forecasts-reasoned"
    grades = cached / "semantic-grades-v1"
    roster, forecaster, _ = read_experiment_inputs(archive, forecasts)
    grader = read_json(grades / "grader.json")
    prior_report = read_json(calibration)
    fitted = prior_report["calibration"]
    if (forecaster["protocol"] != "reasoned" or prior_report["forecaster_receipt"] != forecaster
            or grader["model_digest"] != forecaster["model_digest"] or grader["cohorts"] != forecaster["cohorts"]
            or grader["options"] != GRADE_OPTIONS
            or fitted["events"] != [row["event_id"] for row in roster["development"]]):
        raise ValueError("The existing development calibration and evidence receipts must match the frozen archive")
    reference = WeeklyClaims.load(history, VINTAGE)
    root.mkdir(parents=True, exist_ok=False)
    configs = {}
    for event in roster["held-out"]:
        key = event["event_id"]
        template = archive / "inputs" / key / "repeat-1"
        config = read_json(template / "simulation_config.json")
        if (benchmark_source_hashes(config) != {row["source_id"]: row["sha256"] for row in event["sources"]}
                or len(config["activation_schedule"]) < ROUNDS
                or any(set(actors) != set(range(ACTORS)) or len(actors) != ACTORS
                       for actors in config["activation_schedule"][:ROUNDS])
                or len(list(csv.DictReader((template / "twitter_profiles.csv").read_text().splitlines()))) != ACTORS):
            raise ValueError(f"The original seed, source pack, and six-actor schedule are required for {key}")
        config["retrospective_benchmark"]["model"] = ollama.MODEL
        if event["kalshi_series_ticker"] == SERIES:
            standalone = configure_claims(config, event, reference, ROUNDS)
        else:
            saved = read_saved_forecast(forecasts / f"{key}.json", event, "reasoned")
            marks = read_grades(grades / f"{key}.json", event)
            existing = _settings(event, saved, marks, 0)
            case = market_case(event, saved, marks, 0, existing)
            config["activation_schedule"] = config["activation_schedule"][:ROUNDS]
            config["prescience"]["evidence_ranking"] = {"neutral_scale": 0.04, "reposts_per_actor": 1}
            config["prescience"]["belief"] = case.config(fitted["floor"], fitted["rate"])
            standalone = None
        target = root / "inputs" / key
        target.mkdir(parents=True)
        write_json(target / "simulation_config.json", config)
        copyfile(template / "twitter_profiles.csv", target / "twitter_profiles.csv")
        configs[key] = {
            "config_sha256": sha256_file(target / "simulation_config.json"),
            "profiles_sha256": sha256_file(target / "twitter_profiles.csv"),
            "standalone_reference": standalone,
        }
    write_json(root / "design.json", {
        "cohort_sha256": forecaster["cohorts"], "events": configs,
        "model": forecaster["model"], "model_digest": forecaster["model_digest"],
        "arms": POLICIES, "actors": ACTORS, "rounds": ROUNDS, "calibration": fitted,
        "claims_vintage": VINTAGE.isoformat(), "claims_history_sha256": sha256_file(history),
    })


def locked_inputs(root, event, expected):
    folder = root / "inputs" / event
    config, profiles = folder / "simulation_config.json", folder / "twitter_profiles.csv"
    if sha256_file(config) != expected["config_sha256"] or sha256_file(profiles) != expected["profiles_sha256"]:
        raise ValueError(f"Frozen inputs changed for {event}")
    return config, profiles


def run_event(root: Path, event: str, expected: dict, *, arms=POLICIES, provider="ollama") -> bool:
    config, _ = locked_inputs(root, event, expected)
    target = root / "runs" / event
    attempts = root / "attempts"
    attempts.mkdir(exist_ok=True)
    for _ in range(2):
        report = read_json(target / "report.json") if (target / "report.json").is_file() else None
        passed = {name for name, row in (report or {}).get("conditions", {}).items() if row["passed"]}
        pending = [name for name in arms if name not in passed]
        if not pending:
            return True
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        attempt = attempts / f"{event}-{stamp}"
        command = [sys.executable, str(RUNNER), "--config", str(config)]
        if "stock" in passed:
            output = attempt
            command += ["--stock-reference", str(target)]
        else:
            if target.exists():
                target.rename(attempt)
            output = target
        command += ["--conditions", *pending]
        with (attempts / f"{event}-{stamp}.log").open("x") as log:
            subprocess.run([*command, "--output-dir", str(output)], env={**os.environ, "LLM_PROVIDER": provider,
                           "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"},
                           stdout=log, stderr=subprocess.STDOUT)
        if report is not None and output == attempt and (attempt / "report.json").is_file():
            _publish_retry(target, report, attempt, read_json(attempt / "report.json"), tuple(pending))
    if not (target / "report.json").is_file():
        return False
    conditions = read_json(target / "report.json")["conditions"]
    return all(conditions.get(arm, {}).get("passed") for arm in arms)


def run(root: Path, workers: int) -> bool:
    design = read_json(root / "design.json")
    provider = design.get("provider", "ollama")
    if provider == "openrouter":
        settings = OpenRouterSettings.from_env()
        if (settings.model, settings.paid_provider) != (design["model"], design["provider_endpoint"]):
            raise ValueError("The hosted model and endpoint must match the frozen benchmark")
    elif provider != "ollama" or ollama.verify_local_model() != design["model_digest"]:
        raise ValueError("The live model must match the pinned calibration checkpoint")
    (root / "runs").mkdir(exist_ok=True)

    def one(item):
        event, expected = item
        try:
            passed = run_event(root, event, expected, arms=tuple(design["arms"]), provider=provider)
        except (KeyError, OSError, ValueError) as error:
            print(f"{event}: {error}", file=sys.stderr, flush=True)
            passed = False
        print(f"{event} {'passed' if passed else 'incomplete'}", flush=True)
        return passed

    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return all(list(pool.map(one, design["events"].items())))


def score(root: Path, archive: Path) -> dict:
    design = read_json(root / "design.json")
    if any(sha256_file(archive / f"{name}.json") != digest for name, digest in design["cohort_sha256"].items()):
        raise ValueError("The development or test manifest changed")
    rows = []
    missing = []
    events = {row["event_id"]: row for row in read_cohorts(archive)["held-out"]}
    for key, expected in design["events"].items():
        source, profiles = locked_inputs(root, key, expected)
        match = root / "runs" / key
        if not (match / "report.json").is_file():
            missing.append(key)
            continue
        report = read_json(match / "report.json")
        if (report["input_mode"] != "live" or report.get("benchmark_design") != "retrospective"
                or report["llm"]["model_digest"] != design["model_digest"]):
            raise ValueError(f"{key} has incompatible run metadata")
        if not all(report["conditions"].get(arm, {}).get("passed") for arm in POLICIES):
            missing.append(key)
            continue
        shared = read_json(match / SHARED_BALLOT_FILE)["pre_discussion"]
        config = read_json(source)
        outcomes = {"starting": shared["probability_yes"]}
        for arm in POLICIES:
            folder = match / arm
            used = read_json(folder / "simulation_config.json")
            if ({k: v for k, v in used.items() if k != "prescience"} !=
                    {k: v for k, v in config.items() if k != "prescience"}
                    or (folder / "twitter_profiles.csv").read_bytes() != profiles.read_bytes()):
                raise ValueError(f"{key}/{arm} changed matched inputs")
            policy = config["prescience"]
            ranking = {**policy["evidence_ranking"], "variant": "text"}
            neutral = {k: v for k, v in policy.items() if k not in ("belief", "evidence_ranking")}
            expected_policy = {"stock": None, "beta-zero": {**neutral, "beta": 0.0},
                               "prescience": {**policy, "evidence_ranking": ranking}}[arm]
            if used.get("prescience") != expected_policy:
                raise ValueError(f"{key}/{arm} changed the assigned condition")
            ballots = read_json(folder / BALLOT_FILE)["phases"]
            audited = audit_run(folder, used)
            if ballots["pre_discussion"] != shared or audited["feed_refreshes"] != ACTORS * ROUNDS:
                raise ValueError(f"{key}/{arm} lacks the shared ballots or complete feeds")
            outcomes[arm] = audited["forecast"]["post_discussion"]["probability_yes"]
            if arm == "stock":
                outcomes["prescience_on_stock_feed"] = on_observed_feeds(config, shared, ballots["post_discussion"])
        if reference := expected["standalone_reference"]:
            outcomes["standalone_reference"] = reference["probability_yes"]
        outcome = _resolution(archive / "outcomes" / f"{key}.json", events[key])
        rows.append({"event": key, "series": events[key]["kalshi_series_ticker"], "outcome": outcome,
                     "p_yes": outcomes, "brier": {arm: binary_brier(p, outcome) for arm, p in outcomes.items()}})
    groups = {"all": rows, "claims": [r for r in rows if r["series"] == SERIES],
              "other": [r for r in rows if r["series"] != SERIES]}
    metrics = {}
    for name, group in groups.items():
        common = set.intersection(*(set(row["brier"]) for row in group)) if group else set()
        means = {
            arm: fmean(row["brier"][arm] for row in group) for arm in sorted(common)
        }
        comparisons = {}
        for arm in sorted(common - {"prescience"}):
            deltas = [row["brier"]["prescience"] - row["brier"][arm] for row in group]
            wins = sum(delta < -1e-12 for delta in deltas)
            losses = sum(delta > 1e-12 for delta in deltas)
            comparisons[arm] = {"delta": fmean(deltas), "wins": wins, "losses": losses,
                                "ties": len(deltas) - wins - losses}
        metrics[name] = {"completed": len(group), "mean_brier": means, "prescience_minus": comparisons}
    return {"design": design, "missing": missing, "metrics": metrics, "events": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "score"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cached", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "prepare":
        if not all((args.archive, args.cached, args.history, args.calibration)):
            parser.error("prepare requires archive, cached forecasts, claims history, and development calibration")
        prepare(root, args.archive, args.cached, args.history, args.calibration)
    if args.mode == "run" and not run(root, args.workers):
        return 1
    if args.mode == "score":
        if args.archive is None:
            parser.error("score requires the frozen archive")
        report = score(root, args.archive)
        write_json(root / "report.json", report)
        print(json.dumps({"missing": report["missing"], "metrics": report["metrics"]}, indent=2))
        return int(bool(report["missing"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
