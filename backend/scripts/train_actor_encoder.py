"""Train and compare recurrent behavior and task-fMRI encoders on participant holdouts."""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.actor_encoder import (
    CONTEXT_WIDTH, FEEDBACK_WIDTH, HIDDEN, PARTNERS, ActorEncoder, context_features, feedback_features,
)

BURN_IN = 12
AUX_WEIGHT = 0.15
ARMS = ("behavior", "fmri", "shuffled_fmri")
PROTOCOL = {
    "split": "Five participant-held-out folds with seed 33. An inner participant split picks training epochs.",
    "primary": "Brier score for each participant's high versus low investment after the first 12 choices.",
    "timing": "Current options and partner plus recurrent state through previous feedback predict each choice. "
              "Current choice and feedback update state afterward. The fMRI maps are targets for that updated state.",
    "controls": "Offer-only logistic regression, fixed and updated beta trust estimates, a linear model "
                "that sees past choices as well as outcomes, identical recurrent encoder trained with behavior "
                "alone, and a shuffled neural target within each training participant.",
    "brain_loss": "Seven eight-mm sphere means standardized on training participants only. "
                  "Auxiliary mean squared error weighted by 0.15; fMRI is never an input to the encoder.",
}


def read_data(data):
    subjects = defaultdict(list)
    for row in sorted(data["runs"], key=lambda row: (row["person"], row["run"])):
        subjects[row["person"]].extend(row["trials"])
    if len(subjects) != 50 or tuple(data["partners"]) != PARTNERS:
        raise ValueError("Expected the pinned 50-person trust cohort")
    sequence = max(map(len, subjects.values()))
    shape = (len(subjects), sequence)
    context = np.zeros((*shape, CONTEXT_WIDTH), dtype=np.float32)
    feedback = np.zeros((*shape, FEEDBACK_WIDTH), dtype=np.float32)
    choice = np.zeros(shape, dtype=np.float32)
    brain = np.zeros((*shape, len(data["roi_mni"])), dtype=np.float32)
    observed = np.zeros(shape, dtype=bool)
    has_map = np.zeros(shape, dtype=bool)
    fixed, dynamic = np.zeros((*shape, 2)), np.zeros((*shape, 2))
    choice_history = np.zeros((*shape, 6))
    for i, trials in enumerate(subjects.values()):
        counts = np.ones((len(PARTNERS), 2))
        choices = np.ones_like(counts)
        recent_choices = []
        last_outcome = np.full(len(PARTNERS), 0.5)
        for t, row in enumerate(trials):
            partner, low, high, decision, truth = (row[k] for k in ("partner", "low", "high", "choice", "reciprocated"))
            context[i, t] = context_features(partner, low, high)
            feedback[i, t] = feedback_features(partner, decision, high if decision else low, truth)
            choice[i, t], observed[i, t] = decision, True
            dynamic[i, t] = [counts[partner, 1] / counts[partner].sum(), np.log(counts[partner].sum())]
            if t == BURN_IN:
                initialized = counts.copy()
            if t >= BURN_IN:
                fixed[i, t] = [initialized[partner, 1] / initialized[partner].sum(), np.log(initialized[partner].sum())]
                choice_history[i, t] = [
                    choices[:, 1].sum() / choices.sum(), choices[partner, 1] / choices[partner].sum(),
                    np.mean(recent_choices[-3:]), np.mean(recent_choices[-12:]),
                    recent_choices[-1], last_outcome[partner],
                ]
            choices[partner, decision] += 1
            recent_choices.append(decision)
            if truth is not None:
                counts[partner, truth] += 1
                last_outcome[partner] = truth
            if row["fmri"] is not None:
                brain[i, t], has_map[i, t] = row["fmri"], True
    score = observed.copy()
    score[:, :BURN_IN] = False
    if not score.any(axis=1).all() or not np.isfinite(brain).all():
        raise ValueError("Invalid participant histories or fMRI targets")
    return {
        "people": list(subjects), "context": context, "feedback": feedback, "choice": choice,
        "brain": brain, "has_map": has_map, "score": score,
        "fixed_bayes": np.concatenate((context, fixed), axis=-1),
        "dynamic_bayes": np.concatenate((context, dynamic), axis=-1),
        "actor_history": np.concatenate((context, dynamic, choice_history), axis=-1),
    }


class Encoder(nn.Module):
    def __init__(self, fmri_width):
        super().__init__()
        self.state = nn.RNN(FEEDBACK_WIDTH, HIDDEN, batch_first=True)
        self.choice = nn.Linear(HIDDEN + CONTEXT_WIDTH, 1)
        self.brain = nn.Linear(HIDDEN, fmri_width)

    def forward(self, context, feedback):
        updated, _ = self.state(feedback)
        previous = torch.cat((torch.zeros_like(updated[:, :1]), updated[:, :-1]), dim=1)
        return self.choice(torch.cat((previous, context), dim=-1)).squeeze(-1), self.brain(updated)


def fit(data, train, valid, arm, epochs, seed):
    torch.manual_seed(seed)
    model = Encoder(data["brain"].shape[-1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.01)
    fit_maps = data["brain"][train][data["has_map"][train]]
    center = fit_maps.mean(dim=0)
    scale = fit_maps.std(dim=0).clamp_min(1e-6)
    targets = ((data["brain"][train] - center) / scale).clamp(-5, 5)
    active = data["has_map"][train]
    if arm == "shuffled_fmri":
        rng = np.random.default_rng(seed)
        for i, row in enumerate(active):
            samples = torch.nonzero(row, as_tuple=True)[0]
            offset = int(rng.integers(1, len(samples)))
            targets[i, samples] = targets[i, samples.roll(offset)]
    best, selected, state = float("inf"), epochs, None
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        logits, predicted_brain = model(data["context"][train], data["feedback"][train])
        mask = data["score"][train]
        loss = F.binary_cross_entropy_with_logits(logits[mask], data["choice"][train][mask])
        if arm != "behavior":
            loss = loss + AUX_WEIGHT * F.mse_loss(predicted_brain[active], targets[active])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if valid is not None:
            with torch.no_grad():
                mask = data["score"][valid]
                choices, _ = model(data["context"][valid], data["feedback"][valid])
                brier = ((choices[mask].sigmoid() - data["choice"][valid][mask]) ** 2).mean().item()
            if brier < best:
                best, selected = brier, epoch
                state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if state is not None:
        model.load_state_dict(state)
    return model.eval(), selected, center, scale


def evaluate(arrays, tensors, epochs):
    losses = {arm: np.zeros(len(arrays["people"])) for arm in (
        "offers", "fixed_bayes", "dynamic_bayes", "actor_history", *ARMS,
    )}
    imaging = {arm: [] for arm in ARMS if arm != "behavior"}
    selected = {arm: [] for arm in ARMS}
    score, labels = arrays["score"], arrays["choice"]
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=33).split(score)):
        inner = np.random.default_rng(71 + fold).permutation(train)
        stop, fitting = inner[:8], inner[8:]
        gaps = {}
        for baseline in ("offers", "fixed_bayes", "dynamic_bayes", "actor_history"):
            x = arrays["context" if baseline == "offers" else baseline]
            model = LogisticRegression(max_iter=1000).fit(x[train][score[train]], labels[train][score[train]])
            for i in test:
                p = model.predict_proba(x[i][score[i]])[:, 1]
                losses[baseline][i] = np.mean((p - labels[i][score[i]]) ** 2)
        for arm in ARMS:
            _, n, _, _ = fit(tensors, fitting, stop, arm, epochs, 108 + fold)
            model, _, center, scale = fit(tensors, train, None, arm, n, 108 + fold)
            selected[arm].append(n)
            with torch.no_grad():
                predictions, brain = model(tensors["context"][test], tensors["feedback"][test])
                for i, person in enumerate(test):
                    p = predictions[i].sigmoid().cpu().numpy()
                    losses[arm][person] = np.mean((p[score[person]] - labels[person][score[person]]) ** 2)
                if arm in imaging:
                    mask = tensors["has_map"][test] & tensors["score"][test]
                    y = ((tensors["brain"][test] - center) / scale)[mask]
                    loss = (brain[mask] - y).square().sum(dim=0).cpu().numpy()
                    baseline = y.square().sum(dim=0).cpu().numpy()
                    imaging[arm].append((loss, baseline))
            gaps[arm] = float(losses[arm][test].mean())
        print(f"Fold {fold + 1}: {gaps}", flush=True)
    rng = np.random.default_rng(34)
    resample = rng.integers(len(score), size=(4000, len(score)))
    paired = {}
    for control in ("behavior", "shuffled_fmri", "actor_history", "dynamic_bayes", "fixed_bayes"):
        delta = losses["fmri"] - losses[control]
        paired[control] = {"delta": float(delta.mean()),
                           "interval_95": np.quantile(delta[resample].mean(axis=1), [0.025, 0.975]).tolist()}
    r2 = {}
    for arm, stats in imaging.items():
        sse, constant = np.sum(np.asarray(stats), axis=0)
        r2[arm] = (1 - sse / constant).tolist()
    return {"mean_brier": {arm: float(value.mean()) for arm, value in losses.items()},
            "fmri_minus_control": paired, "roi_r2_vs_training_mean_in_release_order": r2,
            "epochs": selected, "participant_brier": {arm: scores.tolist() for arm, scores in losses.items()}}


def export(model, arm, context, feedback, digest, epochs):
    state = model.state.state_dict()
    result = {
        "schema_version": 1, "variant": arm, "data_sha256": digest, "epochs": epochs,
        "weights": {
            "feedback": state["weight_ih_l0"].tolist(), "state": state["weight_hh_l0"].tolist(),
            "bias": (state["bias_ih_l0"] + state["bias_hh_l0"]).tolist(),
            "decision": model.choice.weight[0].tolist(), "decision_bias": model.choice.bias[0].item(),
        },
    }
    runtime = ActorEncoder.from_export(result)
    with torch.no_grad():
        p, _ = model(context, feedback)
    active = (0.0,) * HIDDEN
    errors = []
    for decision, outcome, expected in zip(context[0].tolist(), feedback[0].tolist(), p[0].sigmoid().tolist(), strict=True):
        errors.append(abs(runtime.predict(active, decision) - expected))
        active = runtime.advance(active, outcome)
    result["max_export_delta"] = max(errors)
    if result["max_export_delta"] > 1e-5:
        raise ValueError("Runtime inference differs from the trained CUDA model")
    return result


def run(trials, output, epochs):
    if not torch.cuda.is_available() or epochs < 1:
        raise ValueError("Training requires a CUDA GPU and positive epoch limit")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    record = trials.read_bytes()
    digest = hashlib.sha256(record).hexdigest()
    data = json.loads(record)
    arrays = read_data(data)
    tensors = {key: torch.as_tensor(arrays[key], device="cuda")
               for key in ("context", "feedback", "choice", "brain", "has_map", "score")}
    report = evaluate(arrays, tensors, epochs)
    output.mkdir(exist_ok=False, parents=True)
    for arm in ("behavior", "fmri"):
        n = int(np.median(report["epochs"][arm]))
        model, _, _, _ = fit(tensors, np.arange(len(arrays["score"])), None, arm, n, 108)
        result = export(model, arm, tensors["context"][:1], tensors["feedback"][:1], digest, n)
        (output / f"{arm}-encoder.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    details = {"protocol": PROTOCOL, "source_revision": data["revision"], "data_sha256": digest,
               "gpu": torch.cuda.get_device_name(), "participants": len(arrays["people"]), "runs": len(data["runs"]),
               "evaluated_choices": int(arrays["score"].sum()), "imaging_trials": int(arrays["has_map"].sum()),
               "roi_names": list(data["roi_mni"]), "participant_order": arrays["people"], **report}
    (output / "report.json").write_text(json.dumps(details, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=70)
    args = parser.parse_args()
    run(args.trials, args.output, args.epochs)
