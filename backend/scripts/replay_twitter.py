"""Verify saved controlled Twitter runs and sweep beta over the recorded history."""

import argparse
import json
import math
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.state_engine import DEFAULT_NOISE_SCALE, EMOTIONS
from app.prescience.twitter_audit import audit_run
from app.prescience.twitter_sweep import DEFAULT_BETAS, sweep_repost_gates


def replay_runs(run_dirs: list[Path], betas: list[float]) -> dict:
    report = {"emotion_order": EMOTIONS, "runs": [], "rejected_runs": []}
    decisions = []
    for run_dir in run_dirs:
        name = str(run_dir)
        try:
            config = json.loads((run_dir / "simulation_config.json").read_text(encoding="utf-8"))
            if "prescience" not in config:
                raise ValueError("Choose a controlled condition directory with a Prescience action trace")
            if "evidence_ranking" in config["prescience"]:
                raise ValueError("Use the evidence-ranking replay for fixed-budget conditions")
            audit = audit_run(run_dir, config, include_replay=True)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError, sqlite3.Error) as error:
            report["rejected_runs"].append({"run_dir": name, "error": str(error)})
            continue
        replayed = audit.pop("replay")
        run_decisions = [(name, row) for row in replayed]
        decisions.extend(run_decisions)
        settings = config["prescience"]
        report["runs"].append({
            "run_dir": name, "simulation_id": config.get("simulation_id"),
            "recorded_beta": settings.get("beta", 1.0),
            "recorded_noise_scale": settings.get("noise_scale", DEFAULT_NOISE_SCALE),
            "readout_variant": config.get("multimodal_readouts", {}).get("variant", "inline"),
            "audit": audit,
            "sweep": sweep_repost_gates(run_decisions, betas),
            "activations": [
                {key: value for key, value in asdict(row).items() if key != "evidence_candidates"} for row in replayed
            ],
        })
    report["overall"] = sweep_repost_gates(decisions, betas)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+", metavar="CONDITION_DIR")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    parser.add_argument("--betas", type=float, nargs="+", default=list(DEFAULT_BETAS))
    args = parser.parse_args()
    run_dirs = [path.resolve() for path in args.run_dirs]
    if len(set(run_dirs)) != len(run_dirs):
        parser.error("Each condition directory may appear only once")
    if not all(math.isfinite(beta) for beta in args.betas) or len(set(args.betas)) != len(args.betas):
        parser.error("Choose distinct, finite beta values")
    if args.output.exists():
        parser.error("Choose a new report path")

    report = replay_runs(run_dirs, args.betas)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")

    activations = sum(run["audit"]["verified_state_updates"] for run in report["runs"])
    overall = report["overall"]
    print(f"Verified {activations} activations in {len(report['runs'])} runs. "
          f"{overall['eligible_decisions']} had a repost target and draw.")
    for variant in overall["variants"]:
        print(f"beta={variant['beta']:g}: {variant['gates_opened']} gates opened, "
              f"{variant['flips']} flips vs beta=0 "
              f"({variant['fallback_to_repost']} to repost, {variant['repost_to_fallback']} to fallback)")
    for rejected in report["rejected_runs"]:
        print(f"Rejected {rejected['run_dir']}: {rejected['error']}", file=sys.stderr)
    print(args.output)
    return int(bool(report["rejected_runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
