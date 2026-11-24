"""Run a fixed-exposure evidence experiment before changing the OASIS runtime."""

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.exposure_memory import Evidence, ExposureMemory
from app.prescience.forecast_ranker import ResponseProjection
from app.prescience.forecast_report import binary_brier, read_resolution
from app.prescience.kalshi_benchmark import RECOMMENDER_MODEL, RECOMMENDER_REVISION
from scripts.collect_neural_memory_evidence import LEVELS, read_evidence
from scripts.collect_source_forecasts import SPLITS, read_cohorts
from scripts.prepare_kalshi_exploratory import MODEL_FIELDS
from scripts.run_tribe_clips import sha256_file, write_json
from scripts.score_tribe_clips import load_clip_responses, load_emotion_maps


def synthetic() -> dict:
    """Enumerate a known world, including correlated copies of exact reports."""
    accuracy = 0.7
    signal_size = math.log(accuracy / (1 - accuracy))
    losses = defaultdict(float)
    total = 0.0
    maximum_error = 0.0
    for outcome, *signals in product((0, 1), repeat=5):
        weight = 0.5 * math.prod(accuracy if vote == outcome else 1 - accuracy for vote in signals)
        total += weight
        evidence = [Evidence(str(i), str(i), signal_size if vote else -signal_size) for i, vote in enumerate(signals)]
        private = []
        combined = ExposureMemory(0.5)
        noisy_sharing = ExposureMemory(0.5)
        for item in evidence:
            actor = ExposureMemory(0.5)
            actor.observe(item)
            private.append(actor.probability)
            combined.observe(item)
            noisy_sharing.observe(item)
            for n in range(2):
                combined.observe(Evidence(f"{item.source_id}-copy-{n}", item.origin, item.log_likelihood_ratio))
                unique = f"{item.source_id}-naive-{n}"
                noisy_sharing.observe(Evidence(unique, unique, item.log_likelihood_ratio))
        oracle = 1 / (1 + math.exp(-sum(item.log_likelihood_ratio for item in evidence)))
        maximum_error = max(maximum_error, abs(oracle - combined.probability))
        for arm, forecast in {"one-actor": private[0], "private-crowd": fmean(private),
                              "distinct-origin-fusion": combined.probability, "count-reposts-as-independent": noisy_sharing.probability}.items():
            losses[arm] += weight * binary_brier(forecast, outcome)
    passed = (maximum_error < 1e-12 and losses["distinct-origin-fusion"] < losses["private-crowd"]
              < losses["one-actor"] and losses["distinct-origin-fusion"] < losses["count-reposts-as-independent"])
    return {"generated_world": "four independently noisy private signals, two copies per origin, prior 0.5",
            "probability_mass": total, "signal_accuracy": accuracy, "expected_brier": dict(losses),
            "maximum_posterior_error_vs_bayes": maximum_error, "passed": passed}


def _protocol(root: Path) -> tuple[dict, dict]:
    plan = json.loads((root / "protocol.json").read_bytes())
    if (plan["version"] != 1 or plan["actors"] != 4 or plan["pca_components"] != 7
            or plan["source_direction_levels"] != LEVELS
            or plan["cohorts"] != {k: sha256_file(root / f"{k}.json") for k in SPLITS}):
        raise ValueError("The experiment differs from its frozen protocol")
    cohorts = read_cohorts(root)
    if plan["test_events"] != [e["event_id"] for e in cohorts["held-out"]]:
        raise ValueError("Test event roster changed")
    return plan, cohorts


def _unit(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x)
    return x / norm if norm else x


def _text_features(posts: dict[str, str]) -> dict:
    # Use the same cached text encoder and revision as the OASIS recommender.
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(2)
    snapshot = snapshot_download(RECOMMENDER_MODEL, revision=RECOMMENDER_REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval()
    features = {}
    ids = list(posts)
    for start in range(0, len(ids), 8):
        batch = ids[start:start + 8]
        inputs = tokenizer([posts[key] for key in batch], truncation=True, max_length=256, padding=True, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = ((hidden * mask).sum(dim=1) / mask.sum(dim=1)).numpy().astype(np.float64)
        features.update(zip(batch, pooled, strict=True))
    return features


def _ordinary_av(clip: Path) -> tuple[np.ndarray, np.ndarray]:
    base = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(clip)]
    wave = np.frombuffer(subprocess.check_output([*base, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]),
                         dtype="<f4")
    windows = wave[:len(wave) // 512 * 512].reshape(-1, 512)
    if len(windows) == 0:
        raise ValueError(f"No audio samples in {clip.name}")
    spectrum = np.mean(np.abs(np.fft.rfft(windows * np.hanning(512), axis=1)), axis=0)
    audio = np.array([np.log1p(band.mean()) for band in np.array_split(spectrum, 16)])
    pixels = subprocess.check_output([*base, "-frames:v", "1", "-vf", "scale=8:8,format=gray", "-f", "rawvideo", "-"])
    visual = np.frombuffer(pixels, dtype=np.uint8).astype(np.float64) / 255
    if len(visual) != 64:
        raise ValueError(f"No complete frame in {clip.name}")
    return audio, visual


def _center(features: dict, development: set[str]) -> dict:
    anchor = np.stack([features[key] for key in sorted(development)]).mean(axis=0)
    return {key: _unit(value - anchor) for key, value in features.items()}


def features(root: Path, archive: Path, maps: Path, cohorts: dict) -> tuple[dict, dict]:
    posts = {}
    for events in cohorts.values():
        for event in events:
            for row in event["sources"]:
                if posts.setdefault(row["source_id"], row["post"]) != row["post"]:
                    raise ValueError("A reused source ID has conflicting text")
    development = {s["source_id"] for e in cohorts["development"] for s in e["sources"]}
    held_out = {s["source_id"] for e in cohorts["held-out"] for s in e["sources"]}
    if development & held_out:
        raise ValueError("Representation fitting and test sources overlap")
    validation = json.loads((archive / "exploratory" / "readout-validation.json").read_bytes())
    if sha256_file(maps) != validation["provenance"]["maps_sha256"]:
        raise ValueError("Use the frozen shared cortex mask")
    _, mask = load_emotion_maps(maps)
    batches = [*sorted((archive / "exploratory" / "evidence").glob("batch-*")), root / "new-clips"]
    responses, media, receipts = {}, {}, []
    model = None
    for batch in batches:
        source_manifest = json.loads((batch / "clips.json").read_bytes())
        if not any(clip["source_id"] in posts for clip in source_manifest["clips"]):
            continue
        clips, raw, _, inference = load_clip_responses(batch / "output")
        found = {key: inference[key] for key in MODEL_FIELDS}
        if ((model is not None and model != found) or sha256_file(batch / "clips.json") != inference["manifest_sha256"]):
            raise ValueError("TRIBE batches used different checkpoints or input manifests")
        model = found
        receipts.append(inference["predictions_sha256"])
        for row in clips:
            key = row["source_id"]
            if row["role"] != "source" or key not in posts:
                continue
            video = batch / row["video"]
            if key in responses or row["content"] != posts[key] or sha256_file(video) != row["sha256"]:
                raise ValueError(f"Clip or source mismatch for {key}")
            responses[key] = raw[key]["full"][mask]
            media[key] = video
    if responses.keys() != posts.keys():
        raise ValueError(f"Missing frozen clip inference for {sorted(posts.keys() - responses.keys())}")
    projection = ResponseProjection.fit(np.stack([responses[key] for key in sorted(development)]))
    tribe = {key: _unit(projection.project(value)) for key, value in responses.items()}
    text = _center(_text_features(posts), development)
    av = {key: _ordinary_av(clip) for key, clip in media.items()}
    audio, visual = [_center({key: pair[j] for key, pair in av.items()}, development) for j in (0, 1)]
    ordinary = {key: _unit(np.concatenate((text[key], audio[key], visual[key]))) for key in posts}
    return {"matched-tribe": tribe, "text": text, "ordinary-multimodal": ordinary}, {
        "training_sources": sorted(development), "held_out_sources": sorted(held_out),
        "tribe": model, "pca_components": len(projection.basis), "prediction_hashes": receipts,
        "text_encoder": RECOMMENDER_MODEL, "text_revision": RECOMMENDER_REVISION,
        "ordinary_multimodal": "same text embedding plus pooled audio spectrum and grayscale video frame",
    }


def exposure_run(prior: float, evidence: list[Evidence], discount: float, limit: float) -> dict:
    private, shared = [], []
    changed = duplicate_count = 0
    for actor, seed in enumerate(evidence):
        state = ExposureMemory(prior, discount=discount, limit=limit)
        state.observe(seed)
        private.append(state.probability)
        for offset in (1, 1, 2):
            result = state.observe(evidence[(actor + offset) % 4])
            changed += result["similarity"] > 1e-12
            duplicate_count += result["status"] == "repeated-source"
        shared.append(state.probability)
    return {"p_yes": fmean(shared), "private_crowd": fmean(private), "discounted_updates": changed,
            "duplicate_exposures_ignored": duplicate_count}


def predict(root: Path, archive: Path, maps: Path) -> dict:
    plan, cohorts = _protocol(root)
    representations, provenance = features(root, archive, maps, cohorts)
    receipt = json.loads((root / "evidence" / "receipt.json").read_bytes())
    if receipt["checkpoint"] != plan["checkpoint"] or receipt["protocol_sha256"] != sha256_file(root / "protocol.json"):
        raise ValueError("The evidence reader used a different model or frozen protocol")
    rows = []
    for event in cohorts["held-out"]:
        key = event["event_id"]
        path = root / "evidence" / f"{key}.json"
        if sha256_file(path) != receipt["events"][key]:
            raise ValueError(f"Evidence reader result changed for {key}")
        readout = read_evidence(path, event)
        sources = event["sources"]
        ids = tuple(row["source_id"] for row in sources)
        if len(ids) != 4:
            raise ValueError("The frozen exposure schedule expects four sources")
        prior = readout["prior_yes"]

        def run(vectors=None, order=ids):
            data = [Evidence(source["source_id"], f"{source['publisher']}|{source['published_on']}",
                             LEVELS[readout["sources"][source["source_id"]]["direction"]],
                             None if vectors is None else vectors[assignment])
                    for source, assignment in zip(sources, order, strict=True)]
            return exposure_run(prior, data, plan["neural_discount"], plan["max_log_odds_move"])

        provenance_only = run()
        arms = {"prior": prior, "private-crowd": provenance_only["private_crowd"], "provenance": provenance_only["p_yes"]}
        traces = {name: run(values) for name, values in representations.items()}
        arms.update({name: result["p_yes"] for name, result in traces.items()})
        arms["shuffled-tribe"] = [run(representations["matched-tribe"], order)["p_yes"] for order in permutations(ids)
                                 if all(a != b for a, b in zip(ids, order, strict=True))]
        rows.append({"event_id": key, "source_pack": sorted(ids), "arms": arms, "observed": traces,
                     "directional_sources": sum(row["direction"] != "neutral" for row in readout["sources"].values()),
                     "decisions": {source: row["direction"] for source, row in readout["sources"].items()}})
    return {"protocol_sha256": sha256_file(root / "protocol.json"), "representation_provenance": provenance,
            "synthetic": synthetic(), "events": rows}


def score(root: Path, prediction_path: Path) -> dict:
    plan, cohorts = _protocol(root)
    frozen = json.loads(prediction_path.read_bytes())
    if frozen["protocol_sha256"] != sha256_file(root / "protocol.json"):
        raise ValueError("Predictions used a different protocol")
    events, by_pack = [], defaultdict(list)
    for event, row in zip(cohorts["held-out"], frozen["events"], strict=True):
        if (event["event_id"] != row["event_id"]
                or row["source_pack"] != sorted(s["source_id"] for s in event["sources"])
                or set(row["arms"]) != set(plan["arm_names"]) or len(row["arms"]["shuffled-tribe"]) != 9):
            raise ValueError("Predictions do not correspond to the frozen test event")
        result = read_resolution(root / "outcomes" / f"{row['event_id']}.json", question=event["question"],
                                 settlement_rule=event["settlement_rule"])
        if result["status"] != "resolved":
            raise ValueError(f"Missing complete resolution for {row['event_id']}")
        outcome = result["outcome"]
        losses = {name: fmean(binary_brier(p, outcome) for p in value) if isinstance(value, list)
                  else binary_brier(value, outcome) for name, value in row["arms"].items()}
        events.append({**row, "outcome": outcome, "brier": losses})
        by_pack[tuple(row["source_pack"])].append(losses)
    means = {name: fmean(fmean(losses[name] for losses in pack) for pack in by_pack.values()) for name in events[0]["brier"]}
    wins = sum(row["brier"]["matched-tribe"] < row["brier"]["text"] - 1e-12 for row in events)
    changes = sum(row["observed"]["matched-tribe"]["discounted_updates"] for row in events)
    improved = all(means["matched-tribe"] < score - 1e-12 for name, score in means.items() if name != "matched-tribe")
    return {"prediction_sha256": sha256_file(prediction_path), "synthetic": frozen["synthetic"], "events": events,
            "unique_source_packs": len(by_pack), "primary_brier": means, "matched_tribe_wins_vs_text": wins,
            "matched_tribe_discounted_updates": changes,
            "scale_gate_passed": bool(frozen["synthetic"]["passed"] and improved and wins >= 2 and changes > 0)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--synthetic", action="store_true")
    modes.add_argument("--predict", action="store_true")
    modes.add_argument("--score", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.synthetic:
        result = synthetic()
    elif args.predict and args.experiment and args.archive and args.maps:
        result = predict(args.experiment, args.archive, args.maps)
    elif args.score and args.experiment:
        result = score(args.experiment, args.score)
    else:
        parser.error("Prediction needs --experiment, --archive and --maps. Scoring needs --experiment.")
    write_json(args.output, result)
    print(args.output)
