"""Evaluate a three-repeat event manifest against separate binary outcomes.

Each event needs event_id, question, settlement_rule, and three matched_runs
directory paths (relative to the manifest), with null for an unavailable run.
The matched directories hold report.json and each condition's saved ballots.
The outcomes directory holds <event_id>.json with question, settlement_rule,
and outcome (integer 0 or 1). A missing outcome record is pending.
"""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.prescience.event_evaluation import evaluate_events, evaluation_markdown
from app.prescience.forecast import BALLOT_FILE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outcomes-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Write the JSON evaluation to this file")
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        manifest = args.manifest.resolve()
        outcomes = args.outcomes_dir.resolve()
        report = evaluate_events(manifest, outcomes)
        outcome_paths = {(outcomes / f"{event['event_id']}.json").resolve() for event in report["events"]}
        if output == manifest or output in outcome_paths:
            raise ValueError("The output would overwrite a manifest or outcome record")
        if output.name in {"report.json", BALLOT_FILE} and any(
            output.is_relative_to(Path(run["matched_run"]))
            for event in report["events"] for condition in event["conditions"].values()
            for run in condition["runs"] if run["matched_run"] is not None
        ):
            raise ValueError("The output would overwrite a matched-run report or ballot file")
        data = json.dumps(report, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(data)
                handle.close()
                temp.replace(output)
            finally:
                temp.unlink(missing_ok=True)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")

    print(evaluation_markdown(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
