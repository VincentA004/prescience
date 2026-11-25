"""Test a neutral-relative cortical RMS threshold on archived OASIS actions."""

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.multimodal import VARIANTS
from app.prescience.twitter_audit import audit_run
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.score_tribe_clips import load_clip_responses, load_emotion_maps

SECONDS = 8
PROTOCOL = {
    "score": "RMS distance of the mean cortical map from the development neutral centroid, "
             "using the first eight aligned one-second outputs and the valid fsaverage5 cortex.",
    "threshold": "Empirical 95th percentile, rounded up to an observed value, of leave-one-out "
                 "development neutral distances. Trigger strictly above the threshold.",
    "holdout": "Freeze the gate before comparing the 18 separately held-out target/neutral clip pairs.",
    "replay": "Count first actor/source sightings above threshold. Keep the audited beta=0 target "
              "and draw. A scored target at or below threshold is ineligible; unscored targets "
              "keep the original gate. Six runs from the earlier arousal comparison.",
    "variants": "Full multimodal is primary; the same window without vision is a separate check.",
}


def rms(response, baseline):
    return float(np.sqrt(np.mean(np.square(response - baseline))))


def calibrate(neutrals):
    if len(neutrals) < 2:
        raise ValueError("The gate needs at least two distinct neutral clips")
    total = neutrals.sum(axis=0)
    distances = [rms(row, (total - row) / (len(neutrals) - 1)) for row in neutrals]
    return total / len(neutrals), float(np.quantile(distances, 0.95, method="higher")), distances


def load_window(directory, mask, expected_model=None):
    clips, raw, _, receipt = load_clip_responses(directory, leading_seconds=SECONDS)
    model = {key: receipt[key] for key in ("source_commit", "checkpoint_sha256", "checkpoint_config_sha256")}
    if expected_model is not None and model != expected_model:
        raise ValueError("All clips must use the same TRIBE model and configuration")
    responses = {clip: {variant: row[variant][mask] for variant in VARIANTS} for clip, row in raw.items()}
    return clips, responses, model, {
        "manifest_sha256": receipt["manifest_sha256"], "predictions_sha256": receipt["predictions_sha256"],
        "inference_sha256": sha256_file(directory / "inference.json"),
    }


def read_sources(directories, mask, model, references):
    sources, receipts = {}, []
    for directory in directories:
        clips, responses, _, receipt = load_window(directory, mask, model)
        receipts.append(receipt)
        for clip in clips:
            key = clip["source_id"]
            if clip["role"] == "source":
                if key in sources:
                    raise ValueError(f"Duplicate market source {key}")
                sources[key] = clip["content"], responses[key]
            elif key in references:
                for variant, expected in references[key].items():
                    if not np.allclose(expected, responses[key][variant], rtol=2e-4, atol=2e-5):
                        raise ValueError(f"Market batch failed the neutral reference check for {key}/{variant}")
    return sources, receipts


def target_sources(run_dir):
    roots = {}
    for line in (run_dir / "prescience_actions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["event"] == "initial_observation":
            roots[row["post_id"]] = row["source_id"]
    db_uri = (run_dir / "twitter_simulation.db").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as db:
        parents = dict(db.execute("SELECT post_id, original_post_id FROM post"))
    return {post: roots.get(post) or roots.get(parent) or roots.get(parents.get(parent))
            for post, parent in parents.items()}


def replay(rows, reached, lineage, own_sources):
    seen = defaultdict(set, {actor: {source} for actor, source in own_sources.items()})
    first_sightings, opportunities = [], []
    for row in rows:
        actor = row.repost.actor_id
        for source in row.state.observed_source_ids:
            if source not in seen[actor]:
                seen[actor].add(source)
                first_sightings.append({"actor_id": actor, "step": row.step, "source": source,
                                        "salient": reached[source]})
        gate = row.repost
        if gate.target is None:
            continue
        source = lineage[gate.target.post_id]
        passes = reached[source] if source is not None else dict.fromkeys(VARIANTS, True)
        opportunities.append({
            "actor_id": actor, "step": row.step, "target_post_id": gate.target.post_id, "target_source": source,
            "draw": gate.draw, "baseline_open": gate.should_repost, "salient": passes if source else None,
            "threshold_open": {variant: gate.should_repost and passes[variant] for variant in VARIANTS},
        })
    return {"activations": len(rows), "first_sightings": first_sightings, "opportunities": opportunities}


def summarize(runs):
    attention = [row for run in runs for row in run["first_sightings"]]
    gates = [row for run in runs for row in run["opportunities"]]
    scored = [row for row in gates if row["target_source"] is not None]
    return {
        "runs": len(runs), "new_actor_source_sightings": len(attention), "opportunities": len(gates),
        "scored_targets": len(scored), "beta_zero_open_gates": sum(row["baseline_open"] for row in gates),
        "variants": {variant: {
            "salient_first_sightings": sum(row["salient"][variant] for row in attention),
            "salient_scored_targets": sum(row["salient"][variant] for row in scored),
            "open_gates": sum(row["threshold_open"][variant] for row in gates),
            "flips": sum(row["threshold_open"][variant] != row["baseline_open"] for row in gates),
        } for variant in VARIANTS},
    }


def run(development, held_out, market, maps, archive, events):
    _, mask = load_emotion_maps(maps)
    clips, responses, model, dev_receipt = load_window(development, mask)
    neutral = {clip["source_id"]: responses[clip["source_id"]] for clip in clips if clip["role"] == "neutral_baseline"}
    reference = {variant: calibrate(np.stack([row[variant] for row in neutral.values()])) for variant in VARIANTS}
    holdout, held_maps, _, held_receipt = load_window(held_out, mask, model)
    if set(responses) & set(held_maps) or {clip["sha256"] for clip in clips} & {clip["sha256"] for clip in holdout}:
        raise ValueError("The clip holdout must be disjoint from development")
    sources, receipts = read_sources(sorted(market.glob("batch-*/output")), mask, model, neutral)

    def score(response):
        return {variant: rms(response[variant], reference[variant][0]) for variant in VARIANTS}

    def flags(scores):
        return {variant: value > reference[variant][1] for variant, value in scores.items()}

    held_scores = {}
    for clip in holdout:
        key = clip["source_id"]
        scores = score(held_maps[key])
        held_scores[key] = {"role": clip["role"], "scores": scores, "salient": flags(scores)}
    market_scores = {key: score(row[1]) for key, row in sources.items()}
    runs = []
    for event in events:
        directories = sorted((archive / event).glob("*/beta-zero"))
        if not directories:
            raise ValueError(f"No beta-zero replays for {event}")
        for directory in directories:
            path = directory / "simulation_config.json"
            config = json.loads(path.read_bytes())
            posts = config["event_config"]["initial_posts"]
            if config["prescience"]["beta"] != 0 or "evidence_ranking" in config["prescience"] or not all(
                post["source_id"] in sources and post["content"] == sources[post["source_id"]][0] for post in posts
            ):
                raise ValueError(f"Replay is not a matched beta-zero run for {event}")
            own_sources = {post["poster_agent_id"]: post["source_id"] for post in posts}
            reached = {key: flags(market_scores[key]) for key in own_sources.values()}
            audited = audit_run(directory, config, include_replay=True)
            runs.append({"event": event, "run": str(directory), "config_sha256": sha256_file(path),
                         **replay(audited["replay"], reached, target_sources(directory), own_sources)})
    return {
        "protocol": PROTOCOL, "model": model, "development": dev_receipt, "held_out": held_receipt,
        "market_batches": receipts, "cortex_mask_bundle_sha256": sha256_file(maps),
        "calibration": {variant: {"threshold": threshold, "neutral_distances": dict(zip(neutral, values, strict=True))}
                        for variant, (_, threshold, values) in reference.items()},
        "held_out_counts": {role: {variant: sum(
            item["salient"][variant] for item in held_scores.values() if item["role"] == role
        ) for variant in VARIANTS} for role in ("source", "neutral_reference")},
        "held_out_scores": held_scores,
        "market_scores": {key: {"rms": scores, "salient": flags(scores)} for key, scores in market_scores.items()},
        "summary": summarize(runs), "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("development", "held-out", "market", "maps", "archive", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--events", nargs="+", required=True)
    args = parser.parse_args()
    if args.output.exists() or len(set(args.events)) != len(args.events):
        parser.error("Choose a fresh report path and unique events")
    write_json(args.output, run(args.development, args.held_out, args.market, args.maps, args.archive, args.events))
