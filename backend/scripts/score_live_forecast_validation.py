"""Re-audit and score a settled live validation with frozen ranking inputs."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.forecast import BALLOT_FILE, BALLOT_PHASES, SHARED_BALLOT_FILE
from app.prescience.forecast_report import OUTCOME_FILE
from scripts.run_matched_twitter import RANKED_POLICIES, _report_saved
from scripts.run_tribe_clips import sha256_file, write_json

LABELS = dict(zip(RANKED_POLICIES, ("semantic-only", "matched-tribe", "shuffled-tribe"), strict=True))


def _selections(folder: Path) -> dict:
    rows = (folder / "prescience_actions.jsonl").read_text(encoding="utf-8").splitlines()
    decisions = [json.loads(row) for row in rows]
    return {(row["round_number"], row["actor_id"]): row["evidence"] for row in decisions
            if row["event"] == "decision" and row["evidence"]["opportunity"]}


def score(trial: Path) -> dict:
    plan = json.loads((trial / "design.json").read_bytes())
    if (plan["test_manifest_sha256"] != sha256_file(trial / "held-out.json")
            or plan["frozen_ranker_sha256"] != sha256_file(trial / "frozen-ranker.npz")):
        raise ValueError("The frozen cohort or ranker changed")
    rows = []
    model_settings = None
    for event in plan["test_events"]:
        folder = trial / "live" / event
        report_file = folder / "report.json"
        run = json.loads(report_file.read_bytes())
        model = run["llm"]
        if (model["provider"] != "ollama" or (model["model"], model["model_digest"])
                != (plan["model"], plan["model_digest"]) or run.get("model_validated") is False
                or (model_settings is not None and model_settings != model)):
            raise ValueError(f"{event} used different local inference settings")
        model_settings = model
        if (run["input_mode"] != "live" or run["benchmark_design"] != "retrospective_ranked_validation"
                or run["seed"] != plan["seed"] or set(run["conditions"]) != set(RANKED_POLICIES)
                or run["shared_pre_discussion"]["condition"] != "text-only"):
            raise ValueError(f"{event} is missing a complete, matched live replay")
        shutil.copyfile(trial / "outcomes" / f"{event}.json", folder / OUTCOME_FILE)
        if not _report_saved(folder):
            raise ValueError(f"{event} failed the live OASIS audit")
        run = json.loads(report_file.read_bytes())
        shared = json.loads((folder / SHARED_BALLOT_FILE).read_bytes())["pre_discussion"]
        protocols = []
        rows_by_arm = {}
        outcomes = set()
        for arm, audit in run["conditions"].items():
            ballots = json.loads((folder / arm / BALLOT_FILE).read_bytes())["phases"]
            forecast = audit["forecast"]
            ranking = audit["evidence_ranking"]
            if (ballots["pre_discussion"] != shared or forecast["resolution"]["status"] != "resolved"
                    or any(forecast[phase]["ballot_count"] != plan["actors"] for phase in BALLOT_PHASES)
                    or audit["activations"] != plan["actors"] * plan["rounds"]
                    or ranking["repost_opportunities"] != plan["actors"] * plan["reposts_per_actor"]):
                raise ValueError(f"{event}/{arm} has unmatched ballots, opportunities, or resolution")
            protocols.append(ranking["protocol"])
            outcomes.add(forecast["resolution"]["outcome"])
            rows_by_arm[LABELS[arm]] = {
                "p_yes_after": forecast["post_discussion"]["probability_yes"],
                "brier_after": forecast["post_discussion"]["brier_score"],
                "reposts": audit["observed_reposts"], "rejected_reposts": audit["rejected_native_attempts"],
                "sources_reposted": ranking["successful_source_reposts"],
                "repost_opportunities": ranking["repost_opportunities"],
                "actors_reached_by_source": ranking["actors_reached_by_source"],
                "actors_citing_each_source": ranking["actors_citing_each_source"],
            }
        if any(protocol != protocols[0] for protocol in protocols) or len(outcomes) != 1:
            raise ValueError(f"{event} arms used different ranking inputs or outcomes")
        semantic = _selections(folder / "text-only")
        tribe = _selections(folder / "tribe-ranked")
        if semantic.keys() != tribe.keys():
            raise ValueError(f"{event} scheduled different actor/round repost opportunities")
        changed = [key for key, row in tribe.items() if row["selected_source_id"] != semantic[key]["selected_source_id"]]
        same_candidates = {key for key in tribe if {c["source_id"] for c in tribe[key]["candidates"]}
                           == {c["source_id"] for c in semantic[key]["candidates"]}}
        rows.append({"event": event, "outcome": outcomes.pop(), "p_yes_before": shared["probability_yes"],
                     "changed_tribe_selections": len(changed),
                     "changes_with_same_candidates": sum(key in same_candidates for key in changed),
                     "slots_with_same_candidates_and_multiple_choices": sum(len(tribe[key]["candidates"]) > 1
                                                                            for key in same_candidates),
                     "arms": rows_by_arm})
    return {"design_sha256": sha256_file(trial / "design.json"), "model": model_settings, "events": rows,
            "mean_brier_after": {arm: fmean(row["arms"][arm]["brier_after"] for row in rows)
                                 for arm in LABELS.values()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    write_json(args.output, score(args.trial))
    print(args.output)
