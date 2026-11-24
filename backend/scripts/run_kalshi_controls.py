"""Run frozen Kalshi repeats with free Nemotron, optionally adding exploratory TRIBE runs."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.openrouter import BASE_URL, OpenRouterSettings
from app.prescience.event_evaluation import evaluate_events, evaluation_markdown
from app.prescience.forecast import SHARED_BALLOT_FILE
from app.prescience.forecast_report import load_forecast, score_forecast
from app.prescience.kalshi_benchmark import FORECAST_MODEL, SEEDS
from scripts.prepare_kalshi_exploratory import publish_matched_view, write_exploratory_evaluations
from scripts.run_matched_twitter import RANKED_POLICIES, _write_json

CONTROLS = ("stock", "beta-zero")
# Reserve room for action and forecast calls, ballot repairs, and standalone retries.
PAIR_REQUEST_BUDGET = 110


@dataclass(frozen=True)
class Trial:
    split: str
    seed: int
    config: Path
    folder: Path
    conditions: tuple[str, ...]
    control_folder: Path
    ranked_pilot: bool = False

    @property
    def budget(self) -> int:
        return PAIR_REQUEST_BUDGET * len(self.conditions) // len(CONTROLS)


def _verify_free_endpoint(client: httpx.Client) -> None:
    response = client.get(f"{BASE_URL}/models/{FORECAST_MODEL}/endpoints")
    endpoints = response.raise_for_status().json()["data"]["endpoints"]
    if not endpoints or any(
        FORECAST_MODEL not in endpoint["name"]
        or any(float(price) for price in endpoint["pricing"].values())
        for endpoint in endpoints
    ) or not any("tools" in endpoint["supported_parameters"] for endpoint in endpoints):
        raise RuntimeError("The frozen free Nemotron endpoint could not be verified")


def _free_requests(client: httpx.Client, settings: OpenRouterSettings) -> int:
    response = client.get(f"{BASE_URL}/key", headers={"Authorization": f"Bearer {settings.api_key}"})
    quota = response.raise_for_status().json()["data"].get("free_model_daily_requests") or {}
    remaining = quota.get("remaining")
    if type(remaining) is not int or remaining < 0:
        raise RuntimeError("The free-model quota lookup did not return a request budget")
    return remaining


def _repeat_inputs(root: Path):
    for split in ("development", "held-out"):
        manifest = json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
        if (manifest["provenance"]["design"], manifest["provenance"]["forecast_model"]["id"]) != (
            "retrospective", FORECAST_MODEL,
        ):
            raise ValueError("Use the frozen retrospective benchmark and model")
        for event in manifest["events"]:
            ticker = event["event_id"]
            if len(event["matched_runs"]) != len(SEEDS):
                raise ValueError(f"{ticker} has an unexpected repeat count")
            for index, (slot, seed) in enumerate(zip(event["matched_runs"], SEEDS, strict=True), 1):
                if slot != f"runs/{ticker}/repeat-{index}":
                    raise ValueError(f"{ticker} has an unexpected matched directory")
                yield split, seed, root / "inputs" / ticker / f"repeat-{index}" / "simulation_config.json", root / slot


def _saved_report(folder: Path, seed: int) -> dict | None:
    path = folder / "report.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        report["input_mode"] == "live"
        and report["seed"] == seed
        and report.get("benchmark_design") == "retrospective"
        and report.get("llm") == {"provider": "openrouter", "model": FORECAST_MODEL}
    ):
        return report
    raise ValueError(f"Unexpected model, design, or seed in {path}")


def _archive_path(root: Path, folder: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = root / "attempts" / folder.parent.name / f"{folder.name}-{stamp}"
    archive.parent.mkdir(parents=True, exist_ok=True)
    return archive


def _publish_retry(folder: Path, previous: dict, attempt: Path, retry: dict, conditions: tuple[str, ...]) -> None:
    keys = ("llm", "seed", "input_mode", "benchmark_design", "activation_schedule", "recommender", "multimodal_readouts")
    if any(previous.get(key) != retry.get(key) for key in keys):
        raise ValueError("The retried condition does not match the original trial")
    if "shared_pre_discussion" in retry:
        reference = attempt / SHARED_BALLOT_FILE
        archived = folder / SHARED_BALLOT_FILE
        if archived.exists() and archived.read_bytes() != reference.read_bytes():
            raise ValueError("The retry used different shared starting ballots")
        if not archived.exists():
            shutil.copyfile(reference, archived)
        previous["shared_pre_discussion"] = retry["shared_pre_discussion"]
    for condition in conditions:
        audit = retry["conditions"].get(condition)
        if audit is None or audit.get("passed") is not True:
            continue
        original = folder / condition
        if original.exists():
            original.rename(attempt / f"previous-{condition}")
        (attempt / condition).rename(original)
        previous["conditions"][condition] = audit
    _write_json(folder / "report.json", previous)


def _refresh_evaluation(root: Path, split: str) -> None:
    report = evaluate_events(root / f"{split}.json", root / "outcomes")
    _write_json(root / f"{split}-evaluation.json", report)
    (root / f"{split}-evaluation.md").write_text(evaluation_markdown(report), encoding="utf-8")


def _missing(folder: Path, seed: int, conditions: tuple[str, ...]) -> tuple[str, ...]:
    report = _saved_report(folder, seed)
    audits = report["conditions"] if report else {}
    return tuple(condition for condition in conditions if audits.get(condition, {}).get("passed") is not True)


def _pending(root: Path, specs: list, exploratory: bool) -> tuple[list[Trial], bool]:
    controls, prescience = [], []
    waiting_for_readouts = False
    for split, seed, config, folder in specs:
        missing = _missing(folder, seed, CONTROLS)
        if missing:
            controls.append(Trial(split, seed, config, folder, missing, folder))
            continue
        if exploratory:
            relative = folder.relative_to(root / "runs")
            exploratory_root = root / "exploratory"
            exploratory_config = exploratory_root / "inputs" / relative / "simulation_config.json"
            exploratory_run = exploratory_root / "runs" / relative
            missing = _missing(exploratory_run, seed, ("prescience",))
            if missing and exploratory_config.is_file():
                prescience.append(Trial(split, seed, exploratory_config, exploratory_run, missing, folder))
            elif missing:
                waiting_for_readouts = True
    return [*prescience, *controls], waiting_for_readouts


def _ranked_pilot(pilot: Path, specs: list) -> Trial:
    path = pilot / "pilot-inputs" / "simulation_config.json"
    config = json.loads(path.read_bytes())
    event_id = config["simulation_id"]
    seed = config["prescience"]["seed"]
    if "evidence_ranking" not in config["prescience"] or "multimodal_readouts" not in config:
        raise ValueError("The ranked pilot requires prepared ranking inputs and cached TRIBE readouts")
    reference = next((folder for split, repeat_seed, _, folder in specs
                      if split == "development" and repeat_seed == seed and folder.parent.name == event_id), None)
    if reference is None or _missing(reference, seed, ("stock",)):
        raise ValueError("The ranked pilot needs an audited development stock run for the same event and seed")
    return Trial("development", seed, path, pilot / "live-run", RANKED_POLICIES, reference, ranked_pilot=True)


def _write_ranked_pilot_evaluation(root: Path, trial: Trial) -> None:
    saved = _saved_report(trial.folder, trial.seed)
    if saved is None:
        return
    config = json.loads(trial.config.read_bytes())
    event_id = config["simulation_id"]
    outcomes = root / "outcomes" / f"{event_id}.json"
    arms = {}
    for name in RANKED_POLICIES:
        audit = saved["conditions"].get(name, {})
        if audit.get("passed") is not True:
            continue
        ballots = load_forecast(trial.folder / name)
        if ballots is None or ballots["status"] != "completed":
            raise ValueError(f"The ranked pilot is missing audited ballots for {name}")
        arms[name] = {**score_forecast(ballots, outcomes), "evidence_ranking": audit["evidence_ranking"]}
    if arms:
        first = next(iter(arms.values()))
        for arm in arms.values():
            if (arm["phases"]["pre_discussion"] != first["phases"]["pre_discussion"]
                    or arm["evidence_ranking"]["protocol"] != first["evidence_ranking"]["protocol"]):
                raise ValueError("The ranked pilot arms used different starting forecasts or repost budgets")
    interpretation = "One exploratory development repeat using a TRIBE readout that failed validation."
    _write_json(trial.folder.parent / "live-evaluation.json", {
        "event_id": event_id, "seed": trial.seed, "interpretation": interpretation,
        "llm": saved["llm"], "complete": len(arms) == len(RANKED_POLICIES), "arms": arms,
    })
    lines = [
        f"# Ranked pilot for {event_id}", "", interpretation, "",
        "| Arm | Shared P(Yes) before | P(Yes) after | Brier after | Source reposts |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in RANKED_POLICIES:
        if name not in arms:
            lines.append(f"| {name} | — | — | — | — |")
            continue
        arm = arms[name]
        before = arm["phases"]["pre_discussion"]["probability_yes"]
        after = arm["phases"]["post_discussion"]
        brier = after["brier_score"]
        score = "—" if brier is None else f"{brier:.3f}"
        reposts = sum(arm["evidence_ranking"]["successful_source_reposts"].values())
        lines.append(f"| {name} | {before:.1%} | {after['probability_yes']:.1%} | {score} | {reposts} |")
    (trial.folder.parent / "live-evaluation.md").write_text("\n".join([*lines, ""]), encoding="utf-8")


def _execute(root: Path, runner: Path, trial: Trial, env: dict, remaining: int, exploratory: bool) -> bool:
    folder = trial.folder
    previous = _saved_report(folder, trial.seed)
    attempt = folder
    archive_root = root / "exploratory" if folder != trial.control_folder else root
    if previous is not None:
        attempt = _archive_path(archive_root, folder)
    elif folder.exists():
        archive = _archive_path(archive_root, folder)
        folder.rename(archive)
        print(f"Preserved the incomplete attempt at {archive}", flush=True)
    print(f"{folder.parent.name} {folder.name} {', '.join(trial.conditions)} "
          f"({remaining} free requests available)", flush=True)
    command = [sys.executable, "-u", str(runner), "--config", str(trial.config), "--output-dir", str(attempt),
               "--conditions", *trial.conditions]
    if "stock" not in trial.conditions:
        command.extend(["--stock-reference", str(trial.control_folder)])
    result = subprocess.run(command, env=env)
    if previous is not None and (retry := _saved_report(attempt, trial.seed)) is not None:
        _publish_retry(folder, previous, attempt, retry, trial.conditions)
    if trial.ranked_pilot:
        _write_ranked_pilot_evaluation(root, trial)
    if folder == trial.control_folder:
        _refresh_evaluation(root, trial.split)
    if exploratory:
        publish_matched_view(root, trial.control_folder)
        write_exploratory_evaluations(root)
    if result.returncode:
        print(f"See the saved attempt at {attempt}", file=sys.stderr, flush=True)
    return result.returncode == 0


def _run(root: Path, settings: OpenRouterSettings, max_repeats: int | None, wait_for_quota: bool,
         exploratory: bool = False, pilot_path: Path | None = None) -> int:
    env = {**os.environ, "LLM_PROVIDER": "openrouter", "OPENROUTER_MODEL": FORECAST_MODEL,
           "TOKENIZERS_PARALLELISM": "false"}
    runner = Path(__file__).with_name("run_matched_twitter.py")
    completed = 0
    specs = list(_repeat_inputs(root))
    pilot = _ranked_pilot(pilot_path, specs) if pilot_path is not None else None
    if pilot is not None and _missing(pilot.folder, pilot.seed, pilot.conditions):
        print(f"Queued ranked pilot for {pilot.control_folder.parent.name}, seed {pilot.seed}.", flush=True)
    failures = {}
    waiting = None
    if exploratory:
        for _, _, _, folder in specs:
            publish_matched_view(root, folder)
        for split in ("development", "held-out"):
            _refresh_evaluation(root, split)
        write_exploratory_evaluations(root)
    with httpx.Client(timeout=20) as client:
        _verify_free_endpoint(client)
        while True:
            pending, readouts_pending = _pending(root, specs, exploratory)
            if pilot is not None:
                missing = _missing(pilot.folder, pilot.seed, pilot.conditions)
                if missing:
                    pending.insert(0, replace(pilot, conditions=missing))
                elif not (pilot.folder.parent / "live-evaluation.json").is_file():
                    _write_ranked_pilot_evaluation(root, pilot)
            ready = [trial for trial in pending if failures.get(trial.folder, 0) < 2]
            if not ready and not readouts_pending:
                break
            remaining = _free_requests(client, settings)
            trial = next((item for item in ready if remaining >= item.budget), None)
            if trial is None:
                reason = (f"Waiting for the free quota to refill ({remaining} requests available)."
                          if ready else "Waiting for the queued 4090 source readouts.")
                if reason != waiting:
                    print(reason, flush=True)
                    waiting = reason
                if not wait_for_quota:
                    break
                time.sleep(60)
                continue
            waiting = None
            if _execute(root, runner, trial, env, remaining, exploratory):
                completed += 1
            else:
                failures[trial.folder] = failures.get(trial.folder, 0) + 1
            if completed == max_repeats:
                break
            # Each repeat launches new workers with fresh request rate windows.
            time.sleep(45)
    print(f"Completed {completed} scheduled trials.", flush=True)
    return int(any(count >= 2 for count in failures.values()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--max-repeats", type=int)
    parser.add_argument("--wait-for-quota", action="store_true")
    parser.add_argument("--include-exploratory", action="store_true")
    parser.add_argument("--ranked-pilot", type=Path, help="Run this prepared ranked pilot before queued benchmark repeats")
    args = parser.parse_args()
    if args.max_repeats is not None and args.max_repeats < 1:
        parser.error("--max-repeats must be positive")
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    os.environ["OPENROUTER_MODEL"] = FORECAST_MODEL
    os.environ.setdefault("OPENROUTER_REQUESTS_PER_MINUTE", "16")
    benchmark = args.benchmark.resolve()
    if args.include_exploratory and not (benchmark / "exploratory" / "development.json").is_file():
        parser.error("Prepare the exploratory manifest and 4090 evidence before starting this arm")
    with (benchmark / ".controls.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "A control batch is already running for this benchmark.\n")
        return _run(benchmark, OpenRouterSettings.from_env(), args.max_repeats, args.wait_for_quota,
                    args.include_exploratory, args.ranked_pilot.resolve() if args.ranked_pilot else None)


if __name__ == "__main__":
    raise SystemExit(main())
