"""Audit a recorded run and replay a ranking policy on a selected round."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.policy_fork import VARIANTS, execute_fork, fork_job
from scripts.run_tribe_clips import write_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job", action="store_true", help="Export the portable job instead of executing it")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    job = fork_job(args.run, args.round, args.variant)
    write_json(args.output, job if args.job else execute_fork(job))
