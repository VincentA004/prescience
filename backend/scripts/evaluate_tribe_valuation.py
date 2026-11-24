"""Test whether an anatomically defined ventral striatal readout adds signal."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_recorded_sharing import rank_correlation
from scripts.evaluate_tribe_fusion import errors, predict, read_dataset, shuffle_index
from scripts.run_tribe_clips import sha256_file, write_json

BASE = "native+cortex+vmpfc"
VALUATION = BASE + "+striatum"
SHUFFLED = BASE + "+shuffled-striatum"
SPATIAL = BASE + "+thalamus"
COMPARISONS = (BASE, SHUFFLED, SPATIAL)
PROTOCOL = {
    "primary": "Paired held-out log1p share-count MAE on the 80 originally recorded articles.",
    "secondary": "Transfer from health/climate to the untouched COVID sharing-intention survey; "
                 "decode measured human valuation as a separate check.",
    "models": "Equal-variance feature blocks, ridge regularization selected only on training articles. "
              "Five outer article folds with seed 33 for logged shares and measured valuation.",
    "controls": "Identical text/audio, global cortex, and vmPFC in all primary arms. Add either the "
                "published ventral striatal mask mean, a deranged mean within topic and partition, "
                "or an equally sized thalamic mask mean.",
    "uncertainty": "Paired percentile bootstrap over held-out articles, conditional on fitted predictions.",
    "integration_gate": "Require a negative upper interval bound against each primary control, lower "
                        "independent sharing-intent MAE than each control, and lower cohort-1 "
                        "valuation MAE with improved rank correlation against cohort 2. "
                        "Passing permits shadow evaluation only. A market forecast needs its own validation.",
}


def roi_means(full, geometry):
    regions = {name: geometry[name] for name in ("valuation", "thalamus")}
    if any(indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
           or len(np.unique(indices)) != len(indices) or np.any(indices < 0)
           or np.any(indices >= full.shape[1]) for indices in regions.values()):
        raise ValueError("Invalid subcortical voxel indices")
    valuation, thalamus = regions.values()
    if len(valuation) != len(thalamus) or np.intersect1d(valuation, thalamus).size:
        raise ValueError("The control must match the valuation ROI size without overlapping")
    return {name: full[:, indices].mean(axis=1, keepdims=True) for name, indices in regions.items()}


def read_valuation_study(study, cortical, capture, maps, surface, *, survey):
    features, targets, groups, metadata = read_dataset(study, cortical, maps, survey=survey)
    receipt_path = study / "inference/inference.json"
    original = json.loads(receipt_path.read_bytes())
    proof_path = capture / "inference.json"
    proof = json.loads(proof_path.read_bytes())
    data, geometry = capture / "representations.npz", capture / "geometry.npz"
    if (proof["original_receipt_sha256"] != sha256_file(receipt_path)
            or proof["representations_sha256"] != sha256_file(data)
            or proof["geometry_sha256"] != sha256_file(geometry)
            or proof["source_commit"] != original["source_commit"]
            or proof["aligned_seconds"] != sum(len(item["segments"]) for item in original["samples"].values())):
        raise ValueError("The subcortical capture does not match the frozen study")
    posts = json.loads((study / "frozen/posts.json").read_bytes())
    ids = [post["id"] for post in posts]
    with np.load(data, allow_pickle=False) as bundle:
        received = bundle["source_ids"].tolist()
        if (len(received) != len(ids) or set(received) != set(ids)
                or set(bundle.files) != {"source_ids", *proof["layout"]}):
            raise ValueError("Subcortical rows or features do not match their receipt")
        row_by_id = {key: i for i, key in enumerate(received)}
        order = [row_by_id[key] for key in ids]
        sub = {key: bundle[key][order] for key in proof["layout"]}
    if any(block.shape != (len(ids), proof["layout"][key]) or not np.isfinite(block).all()
           for key, block in sub.items()):
        raise ValueError("Subcortical features need finite, article-aligned rows")
    with np.load(geometry, allow_pickle=False) as volume:
        means = roi_means(sub["subcortex"], volume)
    if any(not np.allclose(sub[name], means[name], rtol=0, atol=1e-12) for name in means):
        raise ValueError("Stored region means differ from the voxel data")
    with np.load(surface, allow_pickle=False) as region, np.load(
        cortical / "representations.npz", allow_pickle=False,
    ) as cortex:
        hemi_width = cortex["cortex"].shape[1] // 2
        left, right = region["left"], region["right"]
        if (region["mask_sha256"].item() != proof["valuation_mask_sha256"]
                or any(hemi.shape != (hemi_width,) or hemi.dtype != np.bool_ or not hemi.any()
                       for hemi in (left, right))):
            raise ValueError("The vmPFC vertices must match the frozen published valuation mask")
        row_by_id = {key: i for i, key in enumerate(cortex["source_ids"].tolist())}
        selected = cortex["cortex"][[row_by_id[key] for key in ids]][:, np.r_[left, right]]
    media = {key: sub[key] for key in ("native_text", "native_audio")}
    if any(block.shape != features[key].shape or not np.allclose(block, features[key], rtol=2e-4, atol=2e-5)
           for key, block in media.items()):
        raise ValueError("The cortical and subcortical runs need matched native embeddings")
    return {
        **media, **means, "vmpfc": selected.mean(axis=1, keepdims=True),
        "cortex": features["cortex"], "subcortex": sub["subcortex"],
    }, targets, groups, ids, {
        **metadata, "subcortical_receipt_sha256": sha256_file(proof_path),
        "geometry_sha256": proof["geometry_sha256"], "roi_voxels": proof["roi_voxels"],
        "valuation_atlas_overlap": proof["valuation_atlas_overlap"],
        "subcortical_checkpoint_sha256": proof["checkpoint_sha256"],
        "valuation_mask_sha256": proof["valuation_mask_sha256"],
        "surface_sha256": sha256_file(surface), "surface_vertices": selected.shape[1],
    }


def models(features, groups, train, test, seed):
    native = [features["native_text"], features["native_audio"]]
    cortex = [*native, features["cortex"]]
    media_vm = [*native, features["vmpfc"]]
    base = [*cortex, features["vmpfc"]]
    valuation = features["valuation"]
    shuffled = valuation[shuffle_index(groups, train, test, seed)]
    return {
        "native": native, "native+cortex": cortex, "native+vmpfc": media_vm,
        "native+vmpfc+striatum": [*media_vm, valuation],
        BASE: base, VALUATION: [*base, valuation], SHUFFLED: [*base, shuffled],
        SPATIAL: [*base, features["thalamus"]],
        BASE + "+full-subcortex": [*base, features["subcortex"]],
    }


def evaluate(features, targets, groups, splits, *, survey, external_targets=None):
    metric = ("intent_mae_points", "above_midpoint_brier") if survey else ("mae",)
    scores, predictions, by_fold = {}, {}, []
    evaluated = []
    for fold, (train, test) in enumerate(splits):
        evaluated.extend(test)
        penalties = {}
        constant = np.median(targets[train], axis=0)
        if survey:
            constant[1] = targets[train, 1].mean()
        estimates = {"constant": np.broadcast_to(constant, targets[test].shape)}
        for name, blocks in models(features, groups, train, test, 33 + fold).items():
            estimates[name], penalties[name] = predict(blocks, targets, train, test, groups, survey)
        for name, estimate in estimates.items():
            scores.setdefault(name, []).append(errors(estimate, targets[test], survey))
            predictions.setdefault(name, []).append(estimate.reshape(targets[test].shape)[:, 0])
        by_fold.append({"test_indices": test.tolist(), "penalties": penalties})
    evaluated = np.asarray(evaluated)
    if len(set(evaluated)) != len(evaluated):
        raise ValueError("An article must be scored on exactly one held-out fold")
    scores = {name: np.concatenate(rows) for name, rows in scores.items()}
    rng = np.random.default_rng(34)
    resamples = rng.integers(len(evaluated), size=(4000, len(evaluated)))
    differences = {}
    for base in COMPARISONS:
        delta = scores[VALUATION] - scores[base]
        bounds = np.quantile(delta[resamples].mean(axis=1), (0.025, 0.975), axis=0)
        differences[base] = {
            key: {"delta": float(delta[:, i].mean()), "approx_95pct_interval": bounds[:, i].tolist()}
            for i, key in enumerate(metric)
        }
    report = {
        "evaluated_articles": len(evaluated), "folds": by_fold,
        "overall": {name: dict(zip(metric, score.mean(axis=0).tolist(), strict=True))
                    for name, score in scores.items()},
        "valuation_minus_control": differences,
        "spearman": {
            name: rank_correlation(np.concatenate(rows), targets[evaluated, 0])
            for name, rows in predictions.items()
        },
    }
    if external_targets is not None:
        observed = external_targets[evaluated]
        available = np.isfinite(observed)
        report["external_raters_articles"] = int(available.sum())
        report["spearman_external_raters"] = {
            name: rank_correlation(np.concatenate(rows)[available], observed[available])
            for name, rows in predictions.items()
        }
    return report


def gate(logged, transfer, measured):
    primary = logged["valuation_minus_control"]
    independent = transfer["valuation_minus_control"]
    anatomical = measured["valuation_minus_control"][BASE]["mae"]["delta"]
    cohort_two = measured["spearman_external_raters"]
    rho = cohort_two[VALUATION]
    checks = {
        "logged_shares": all(primary[name]["mae"]["approx_95pct_interval"][1] < 0 for name in COMPARISONS),
        "survey_transfer": all(independent[name]["intent_mae_points"]["delta"] < 0 for name in COMPARISONS),
        "measured_valuation": anatomical < 0 and rho is not None
        and cohort_two[BASE] is not None and rho > cohort_two[BASE],
    }
    return {"checks": checks, "shadow_integration_warranted": all(checks.values())}


def run(uploads, captures, maps, surface, fresh):
    studies = {
        "recorded": (uploads / "recorded-sharing-validation", uploads / "tribe-fusion-validation/recorded-sharing-validation"),
        "survey": (uploads / "pooled-sharing-validation", uploads / "tribe-fusion-validation/pooled-sharing-validation"),
        "fresh": (fresh, fresh / "representations"),
    }
    datasets = {
        key: read_valuation_study(study, cortex, captures / key, maps, surface, survey=key != "recorded")
        for key, (study, cortex) in studies.items()
    }
    receipts = {key: dataset[4] for key, dataset in datasets.items()}
    if any(len({receipt[field] for receipt in receipts.values()}) != 1
           for field in ("valuation_mask_sha256", "checkpoint_sha256", "subcortical_checkpoint_sha256",
                         "geometry_sha256")):
        raise ValueError("All studies must share the same masks and checkpoint geometry")
    x, shares, groups, ids, _ = datasets["recorded"]
    labels = json.loads((studies["recorded"][0] / "frozen/ratings.json").read_bytes())
    cohort1 = np.array([[labels[key]["measured_regions"]["cohort1-value"]] for key in ids])
    cohort2 = np.array([labels[key]["measured_regions"].get("cohort2-value") for key in ids], dtype=float)
    splits = list(KFold(5, shuffle=True, random_state=33).split(shares))
    logged = evaluate(x, shares, groups, splits, survey=False)
    measured = evaluate(x, cohort1, groups, splits, survey=False, external_targets=cohort2)
    measured["log_shares_spearman_using_observed_cohort1"] = rank_correlation(cohort1[:, 0], shares[:, 0])
    valid = np.isfinite(cohort2)
    measured["log_shares_spearman_using_observed_cohort2"] = rank_correlation(cohort2[valid], shares[valid, 0])

    train_x, train_y, train_groups, train_ids, _ = datasets["survey"]
    test_x, test_y, test_groups, test_ids, _ = datasets["fresh"]
    if set(train_ids) & set(test_ids) or set(train_groups) & set(test_groups):
        raise ValueError("Survey transfer needs disjoint articles and topics")
    pooled_x = {key: np.concatenate((train_x[key], test_x[key])) for key in train_x}
    pooled_y = np.concatenate((train_y, test_y))
    pooled_groups = np.concatenate((train_groups, test_groups))
    transfer = evaluate(pooled_x, pooled_y, pooled_groups, [
        (np.arange(len(train_y)), np.arange(len(train_y), len(pooled_y))),
    ], survey=True)
    return {
        "input_receipts": receipts, "logged_shares": logged, "measured_valuation": measured,
        "independent_survey_transfer": transfer, "integration_gate": gate(logged, transfer, measured),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("uploads", "captures", "maps", "surface", "fresh", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    write_json(args.output / "protocol.json", PROTOCOL)
    report = run(args.uploads, args.captures, args.maps, args.surface, args.fresh)
    write_json(args.output / "report.json", {"protocol": PROTOCOL, **report})
