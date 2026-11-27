"""Run matched stock and beta-zero controls on the frozen macro ensemble cohort."""

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import ollama
from app.openrouter import OpenRouterSettings
from app.prescience.forecast import BALLOT_FILE, SHARED_BALLOT_FILE
from app.prescience.kalshi_benchmark import PROFILES, _run_config, benchmark_source_hashes, utc_time
from app.prescience.twitter_audit import audit_run
from scripts.benchmark_full_validation import ACTORS, ROUNDS, locked_inputs, read_json, run
from scripts.benchmark_macro_ensemble import SEED, forecast, score
from scripts.run_kalshi_controls import CONTROLS
from scripts.run_tribe_clips import sha256_file, write_json

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "macro_ensemble_validation"
HOSTED_MODEL = "qwen/qwen3.5-9b-20260310"
HOSTED_ENDPOINT = "deepinfra/bf16"


def config_for(event, *, model=ollama.MODEL):
    config = _run_config(event, SEED, design="retrospective")
    source, = event["sources"]
    cutoff = utc_time(event["source_cutoff_at"])
    if (source["published_on"] >= cutoff.date().isoformat()
            or cutoff >= utc_time(event["forecast_deadline_at"])):
        raise ValueError(f"Invalid evidence timing for {event['event_id']}")
    benchmark = config["retrospective_benchmark"]
    benchmark.update(model=model, source_count=1, source_cutoff_at=event["source_cutoff_at"])
    if benchmark_source_hashes(config, source_count=1) != benchmark["source_sha256"]:
        raise ValueError(f"Evidence does not match its hash for {event['event_id']}")
    config["activation_schedule"] = config["activation_schedule"][:ROUNDS]
    return config


def prepare(root, fixture, *, provider):
    events_path = fixture / "events.json"
    events = read_json(events_path)["events"]
    if len(events) != 24 or len({row["event_id"] for row in events}) != len(events):
        raise ValueError("Expected the 24 frozen macro contracts")
    if provider == "openrouter":
        settings = OpenRouterSettings.from_env()
        if (settings.model, settings.paid_provider) != (HOSTED_MODEL, HOSTED_ENDPOINT):
            raise ValueError("Use the pinned OpenRouter Qwen checkpoint and DeepInfra endpoint")
        inference = {"model": settings.model, "provider_endpoint": settings.paid_provider}
    else:
        inference = {"model": ollama.MODEL, "model_digest": ollama.verify_local_model()}
    design = {**inference, "provider": provider, "arms": CONTROLS, "events_sha256": sha256_file(events_path),
              "actors": ACTORS, "rounds": ROUNDS, "events": {}}
    root.mkdir(parents=True, exist_ok=False)
    for event in events:
        key = event["event_id"]
        folder = root / "inputs" / key
        folder.mkdir(parents=True)
        config, profiles = folder / "simulation_config.json", folder / "twitter_profiles.csv"
        write_json(config, config_for(event, model=design["model"]))
        profiles.write_text(PROFILES, encoding="utf-8")
        design["events"][key] = {"config_sha256": sha256_file(config), "profiles_sha256": sha256_file(profiles)}
    write_json(root / "design.json", design)


def control_forecasts(root, event, design):
    key = event["event_id"]
    config_path, profiles = locked_inputs(root, key, design["events"][key])
    config = read_json(config_path)
    if config != config_for(event, model=design["model"]):
        raise ValueError(f"Config does not match the evidence and cutoffs for {key}")
    run_dir = root / "runs" / key
    match = read_json(run_dir / "report.json")
    shared = read_json(run_dir / SHARED_BALLOT_FILE)["pre_discussion"]
    provider = design.get("provider", "ollama")
    pin = "provider_endpoint" if provider == "openrouter" else "model_digest"
    if (match["input_mode"] != "live" or match["benchmark_design"] != "retrospective"
            or match["llm"]["provider"] != provider or match["llm"]["model"] != design["model"]
            or match["llm"][pin] != design[pin] or match["seed"] != SEED
            or match["activation_schedule"] != config["activation_schedule"]):
        raise ValueError(f"Incompatible matched run for {key}")
    common = {key: value for key, value in config.items() if key != "prescience"}
    predictions = {"shared_pre_discussion": shared["probability_yes"]}
    reports = {}
    for arm in CONTROLS:
        folder = run_dir / arm
        assigned = common if arm == "stock" else {**common, "prescience": config["prescience"]}
        ballots = read_json(folder / BALLOT_FILE)
        if (match["conditions"][arm]["passed"] is not True
                or read_json(folder / "simulation_config.json") != assigned
                or (folder / "twitter_profiles.csv").read_bytes() != profiles.read_bytes()
                or ballots["phases"]["pre_discussion"] != shared or ballots["as_of"] != event["source_cutoff_at"]):
            raise ValueError(f"Run does not match the assigned inputs for {key}/{arm}")
        audited = audit_run(folder, assigned)
        if audited["feed_refreshes"] != ACTORS * ROUNDS:
            raise ValueError(f"Incomplete platform feeds for {key}/{arm}")
        predictions[arm] = audited["forecast"]["post_discussion"]["probability_yes"]
        reports[arm] = {receipt: audited[receipt] for receipt in ("feed_refreshes", "observed_reposts",
                                                                  "activations")}
    roster = list(csv.DictReader(profiles.read_text(encoding="utf-8").splitlines()))
    priors = {roster[row["actor_id"]]["username"]: row["probability_yes"] for row in shared["ballots"]}
    if len(priors) != ACTORS:
        raise ValueError(f"Incomplete shared ballots for {key}")
    return predictions, priors, reports


def summarize(rows):
    models = ("shared_pre_discussion", "stock", "beta-zero", "prescience", "prescience_original")
    quoted = [row for row in rows if "kalshi_midpoint" in row["brier"]]
    comparisons = {}
    for model in ("shared_pre_discussion", *CONTROLS):
        deltas = [row["brier"]["prescience"] - row["brier"][model] for row in rows]
        wins = sum(delta < -1e-12 for delta in deltas)
        losses = sum(delta > 1e-12 for delta in deltas)
        comparisons[model] = {"wins": wins, "losses": losses, "ties": len(rows) - wins - losses,
                              "mean_brier_delta": fmean(deltas)}
    return {"events": len(rows), "mean_brier": {model: fmean(row["brier"][model] for row in rows) for model in models},
            "prescience_comparisons": comparisons,
            "market_comparison": {"events": len(quoted), "mean_brier": {
                model: fmean(row["brier"][model] for row in quoted) for model in (*models, "kalshi_midpoint")
            }} if quoted else None}


async def compare(root, fixture, prescience, workers):
    design = read_json(root / "design.json")
    events_path, comparisons = fixture / "events.json", fixture / "comparisons.json"
    pinned_report = read_json(prescience)
    if (sha256_file(events_path) != design["events_sha256"]
            or pinned_report["design"]["events_sha256"] != design["events_sha256"]
            or pinned_report["design"]["comparisons_sha256"] != sha256_file(comparisons)):
        raise ValueError("The original forecasts and controls must score the same frozen cohort")
    events = read_json(events_path)["events"]
    original = {row["event_id"]: row for row in pinned_report["events"]}
    outcomes = []
    overall = root / "prescience-shared-start"
    overall.mkdir(exist_ok=True)
    for event in events:
        key = event["event_id"]
        probabilities, starting_priors, audits = control_forecasts(root, event, design)
        output = overall / key
        if output.exists():
            # Preserve the old trace if scoring was interrupted and then invoked again.
            archive = overall / "previous"
            archive.mkdir(exist_ok=True)
            output.rename(archive / f"{key}-{len(list(archive.iterdir()))}")
        rerun = await forecast(event, output, futures=pinned_report["design"]["futures_per_event"],
                               workers=workers, starting_priors=starting_priors)
        if rerun["probability_yes"]["starting_prior"] != probabilities["shared_pre_discussion"]:
            raise ValueError(f"Prescience did not use the same starting ballots for {key}")
        outcomes.append({**rerun, "probability_yes": {**probabilities,
                         "prescience": rerun["probability_yes"]["ensemble"],
                         "prescience_original": original[key]["probability_yes"]["ensemble"]},
                         "twitter_audits": audits})
        print(f"{key} compared with matched starting ballots", flush=True, file=sys.stderr)
    write_json(root / "forecasts.json", {"events": outcomes})
    scored = score(outcomes, read_json(comparisons)["events"])
    groups = {series: [row for row in scored if row["kalshi_series_ticker"] == series]
              for series in sorted({row["kalshi_series_ticker"] for row in scored})}
    report = {"design": {**design, "comparisons_sha256": sha256_file(comparisons),
                         "original_prescience_report_sha256": sha256_file(prescience)},
              "metrics": {name: summarize(rows) for name, rows in {"all": scored, **groups}.items()},
              "events": scored}
    write_json(root / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prescience", type=Path)
    parser.add_argument("--provider", choices=("ollama", "openrouter"), default="ollama")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.fixture, provider=args.provider)
        return 0
    if args.mode == "run":
        return 0 if run(args.root, args.workers) else 1
    if args.prescience is None:
        parser.error("score requires --prescience with the original macro ensemble report")
    result = asyncio.run(compare(args.root, args.fixture, args.prescience, args.workers))
    print(json.dumps(result["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
