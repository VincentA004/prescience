"""Copy frozen OASIS inputs and opt them into the learned forecast ranker."""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.multimodal import CACHE_FILE, load_clip_readouts
from app.prescience.twitter_config import PrescienceTwitterConfig
from scripts.run_tribe_clips import write_json


def prepare(config_path: Path, report_path: Path, output: Path) -> Path:
    config = json.loads(config_path.read_bytes())
    report = json.loads(report_path.read_bytes())
    event_id = config["simulation_id"]
    [event] = [row for row in report["events"] if row["event_id"] == event_id]
    clip = load_clip_readouts(config, config_path.parent)
    if clip is None:
        raise ValueError("The forecast ranker requires the frozen multimodal readout cache")
    config["prescience"]["evidence_ranking"] = {"variant": "tribe", "reposts_per_actor": 1,
                                                 "forecast_scores": event["runner_forecast_scores"]}
    config["multimodal_readouts"]["file"] = CACHE_FILE
    PrescienceTwitterConfig.from_simulation_config(clip.controller_config(config))
    output.mkdir(parents=True, exist_ok=False)
    (output / CACHE_FILE).write_bytes(clip.raw)
    shutil.copyfile(config_path.with_name("twitter_profiles.csv"), output / "twitter_profiles.csv")
    target = output / "simulation_config.json"
    write_json(target, config)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.config, args.report, args.output_dir))
