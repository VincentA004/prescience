"""Publish exploratory Kalshi inputs from actual TRIBE predictions and archive their provenance."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.event_evaluation import evaluate_events, evaluation_markdown
from app.prescience.kalshi_benchmark import benchmark_source_hashes
from app.prescience.multimodal import CACHE_FILE, VARIANTS, load_clip_readouts
from scripts.run_matched_twitter import POLICIES, _write_json
from scripts.run_tribe_clips import sha256_file
from scripts.score_tribe_clips import score_clips

SPLITS = ("development", "held-out")
BETA = 1.0
NOISE_SCALE = 0.0
CLAIM = "Exploratory TRIBE comparison. The multimodal readout failed held-out validation."
MODEL_FIELDS = ("checkpoint_sha256", "checkpoint_config_sha256", "vision_repo", "vision_revision", "source_commit")


def _read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def write_exploratory_evaluations(root: Path) -> None:
    exploratory = root / "exploratory"
    for split in SPLITS:
        report = evaluate_events(exploratory / f"{split}.json", root / "outcomes")
        _write_json(exploratory / f"{split}-evaluation.json", {"interpretation": CLAIM, **report})
        (exploratory / f"{split}-evaluation.md").write_text(
            f"> {CLAIM}\n\n" + evaluation_markdown(report), encoding="utf-8",
        )


def publish_matched_view(root: Path, folder: Path) -> None:
    """Publish a view of the independent runs without modifying control artifacts."""
    relative = folder.relative_to(root / "runs")
    volume = root / "exploratory"
    exploratory_run = volume / "runs" / relative
    sources = {"stock": folder, "beta-zero": folder, "prescience": exploratory_run}
    reports = {path: _read(path / "report.json") for path in set(sources.values())
               if (path / "report.json").is_file()}
    if folder not in reports:
        return
    stock = reports[folder]
    if exploratory_run in reports:
        result = reports[exploratory_run]
        dimensions = ("input_mode", "seed", "llm", "benchmark_design", "activation_schedule", "recommender")
        if any(stock[key] != result[key] for key in dimensions):
            raise ValueError(f"Exploratory run does not match the controls for {relative}")
        if result["conditions"]["prescience"].get("passed") is True:
            expected = _read(volume / "inputs" / relative / "simulation_config.json")
            archived = _read(exploratory_run / "prescience" / "simulation_config.json")
            if (archived["prescience"] != expected["prescience"]
                    or archived["retrospective_benchmark"] != expected["retrospective_benchmark"]
                    or archived["multimodal_readouts"]["sha256"] != expected["multimodal_readouts"]["sha256"]
                    or sha256_file(exploratory_run / CACHE_FILE) != expected["multimodal_readouts"]["sha256"]):
                raise ValueError(f"Exploratory readout or controller settings changed for {relative}")

    target = volume / "matched" / relative
    target.mkdir(parents=True, exist_ok=True)
    audits = {}
    for name, case in sources.items():
        audit = reports.get(case, {}).get("conditions", {}).get(name)
        if audit is None:
            continue
        audits[name] = audit
        link = target / name
        if not link.is_symlink() and not link.exists():
            link.symlink_to(os.path.relpath(case / name, target), target_is_directory=True)
        if not link.is_symlink() or link.resolve() != (case / name).resolve():
            raise ValueError(f"Unexpected matched-run link {link}")
    _write_json(target / "report.json", {**stock, "conditions": audits, "interpretation": CLAIM})


def _initialize(root: Path, validation_path: Path) -> list[dict]:
    volume = root / "exploratory"
    volume.mkdir(parents=True, exist_ok=True)
    validation_digest = sha256_file(validation_path)
    gate = _read(validation_path)
    if gate["split"] != "held-out" or gate["variants"]["full"]["passes_proposal_criterion"] is not False:
        raise ValueError("Expected the archived failed full-modality held-out validation result")
    frozen = volume / "readout-validation.json"
    if not frozen.exists():
        shutil.copyfile(validation_path, frozen)
    if sha256_file(frozen) != validation_digest:
        raise ValueError("Exploratory directory is bound to a different readout validation")
    events = []
    for split in SPLITS:
        manifest = _read(root / f"{split}.json")
        manifest["provenance"].update({
            "interpretation": CLAIM, "readout_validation_sha256": validation_digest,
            "clip_construction": "Narrated cards reconstructed from the same frozen pre-close summaries.",
            "exploratory_beta": BETA, "noise_scale": NOISE_SCALE,
        })
        manifest["conditions"] = list(POLICIES)
        for event in manifest["events"]:
            event["matched_runs"] = [f"matched/{Path(slot).relative_to('runs')}" for slot in event["matched_runs"]]
        events.extend(manifest["events"])
        _write_json(volume / f"{split}.json", manifest)
    return events


def _collect(batch: Path, host: str, remote_root: str) -> bool:
    output = batch / "output"
    if (output / "inference.json").is_file():
        return True
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    remote = f"{remote_root}/{batch.name}/output"
    if subprocess.run(["ssh", *options, host, "test -s " + shlex.quote(f"{remote}/inference.json")],
                      timeout=15).returncode:
        return False
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        for name in ("input-manifest.json", "predictions.npz", "inference.json"):
            subprocess.run(["scp", "-q", *options, f"{host}:{remote}/{name}", staging], check=True, timeout=180)
            (Path(staging) / name).replace(output / name)
    return True


def _publish_inputs(root: Path, events: list[dict], decoded: dict, provenance: dict, baseline: dict) -> int:
    published = 0
    for event in events:
        source_ids = [source["source_id"] for source in event["sources"]]
        event_id = event["event_id"]
        if any(source_id not in decoded for source_id in source_ids):
            continue
        event_root = root / "exploratory" / "inputs" / event_id
        for number in range(1, len(event["matched_runs"]) + 1):
            repeat = f"repeat-{number}"
            target = event_root / repeat
            if (target / "simulation_config.json").is_file():
                continue
            cache_path = event_root / CACHE_FILE
            if not cache_path.is_file():
                event_root.mkdir(parents=True, exist_ok=True)
                _write_json(cache_path, {
                    "schema_version": 1, "emotion_order": baseline["emotion_order"],
                    "sources": {key: decoded[key]["source"] for key in source_ids},
                    "neutral_clips": baseline["neutral_clips"],
                    "provenance": {**provenance, "sources": {key: decoded[key]["provenance"] for key in source_ids}},
                    "variants": {
                        variant: {
                            "baseline": baseline["variants"][variant]["baseline"],
                            "source_readouts": {key: decoded[key]["variants"][variant] for key in source_ids},
                        } for variant in VARIANTS
                    },
                })
            original = root / "inputs" / event_id / repeat
            config = _read(original / "simulation_config.json")
            if benchmark_source_hashes(config) != config["retrospective_benchmark"]["source_sha256"]:
                raise ValueError(f"Frozen feed changed for {event_id}")
            config["prescience"] = {"seed": config["prescience"]["seed"], "beta": BETA, "noise_scale": NOISE_SCALE}
            config["multimodal_readouts"] = {"file": f"../{CACHE_FILE}", "variant": "full", "sha256": sha256_file(cache_path)}
            target.mkdir(parents=True, exist_ok=True)
            load_clip_readouts(config, target)
            shutil.copyfile(original / "twitter_profiles.csv", target / "twitter_profiles.csv")
            _write_json(target / "simulation_config.json", config)
            published += 1
    return published


def run(args) -> None:
    root = args.benchmark.resolve()
    events = _initialize(root, args.validation)
    volume = root / "exploratory"
    evidence = volume / "evidence"
    original = _read(args.calibration_dir / "inference.json")
    baseline = _read(args.calibration_dir / CACHE_FILE)
    maps_sha = sha256_file(args.maps)
    if (baseline["provenance"]["maps_sha256"] != maps_sha
            or baseline["provenance"]["inference_sha256"] != sha256_file(args.calibration_dir / "inference.json")
            or _read(args.validation)["provenance"]["maps_sha256"] != maps_sha):
        raise ValueError("Calibration, validation, and scoring maps must match")
    provenance = {
        "interpretation": CLAIM, "maps_sha256": maps_sha,
        "validation_sha256": sha256_file(args.validation),
        "calibration_cache_sha256": sha256_file(args.calibration_dir / CACHE_FILE),
        "model": {key: original[key] for key in MODEL_FIELDS},
    }
    for folder in sorted((root / "runs").glob("*/*")):
        publish_matched_view(root, folder)
    write_exploratory_evaluations(root)
    pending = sorted(evidence.glob("batch-*"))
    remote = (evidence / "remote-path.txt").read_text().strip()
    if not pending:
        raise ValueError("Expected frozen clip batches")
    decoded = {}
    while pending:
        for batch in pending[:]:
            if not _collect(batch, args.host, remote):
                continue
            output = batch / "output"
            receipt = _read(output / "inference.json")
            if (any(receipt[key] != original[key] for key in MODEL_FIELDS)
                    or receipt["manifest_sha256"] != (batch / "FROZEN-SHA256.txt").read_text().strip()):
                raise ValueError(f"TRIBE checkpoint or clip manifest changed for {batch.name}")
            scored = score_clips(output, args.maps)
            _write_json(output / "source-readouts.json", scored)
            for source_id, source in scored["sources"].items():
                if source_id in decoded:
                    raise ValueError(f"Duplicate decoded source {source_id}")
                decoded[source_id] = {
                    "source": source, "provenance": scored["provenance"],
                    "variants": {variant: scored["variants"][variant]["source_readouts"][source_id] for variant in VARIANTS},
                }
            pending.remove(batch)
            count = _publish_inputs(root, events, decoded, provenance, baseline)
            print(f"{batch.name}: {len(scored['sources'])} genuine source readouts. Published {count} simulation configs.", flush=True)
        if pending:
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--calibration-dir", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--host", default="workstation_4090")
    run(parser.parse_args())
