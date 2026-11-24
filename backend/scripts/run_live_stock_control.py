"""Run the stock OASIS policy using an audited local match's starting ballots."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import ollama
from app.prescience.forecast import SHARED_BALLOT_FILE
from app.prescience.multimodal import CACHE_FILE
from scripts.run_matched_twitter import _audit_case, _write_json


def run(matched: Path, output: Path) -> bool:
    prior_report = json.loads((matched / "report.json").read_bytes())
    model = prior_report["llm"]
    if (prior_report["input_mode"] != "live" or model["provider"] != "ollama" or model["model"] != ollama.MODEL
            or model["model_digest"] != ollama.verify_local_model() or not prior_report["conditions"]["text-only"]["passed"]):
        raise ValueError("Stock requires a compatible audited Ollama run")
    source = matched / "text-only"
    config = json.loads((source / "simulation_config.json").read_bytes())
    del config["prescience"]
    worker = output / "stock"
    worker.mkdir(parents=True, exist_ok=False)
    if "multimodal_readouts" in config:
        shutil.copyfile(matched / CACHE_FILE, output / CACHE_FILE)
    _write_json(worker / "simulation_config.json", config)
    shutil.copyfile(source / "twitter_profiles.csv", worker / "twitter_profiles.csv")
    if (matched / "forecast_outcome.json").is_file():
        shutil.copyfile(matched / "forecast_outcome.json", output / "forecast_outcome.json")
    script = Path(__file__).with_name("run_matched_twitter.py").resolve()
    cmd = [sys.executable, str(script), "--worker", "--output-dir", str(worker), "--seed", str(prior_report["seed"]),
           "--shared-pre-discussion", str(matched / SHARED_BALLOT_FILE)]
    env = {**os.environ, "LLM_PROVIDER": "ollama", "OASIS_DB_PATH": str(worker / "twitter_simulation.db"),
           "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    with (worker / "runner.log").open("w") as log:
        result = subprocess.run(cmd, cwd=worker, env=env, stdout=log, stderr=subprocess.STDOUT)
    audit = _audit_case(output, "stock", config, result.returncode)
    if ollama.verify_local_model() != model["model_digest"]:
        raise ValueError("Ollama checkpoint changed during the stock run")
    _write_json(output / "report.json", {"llm": model, "seed": prior_report["seed"], "conditions": {"stock": audit}})
    return audit["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.matched.resolve(), args.output.resolve()) else 1)
