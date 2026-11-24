"""Test joint evidence assessment on frozen Kalshi inputs before changing OASIS."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ollama import BASE_URL, MODEL, installed_model_digest
from app.prescience.forecast import BALLOT_PROMPT, _decode_ballot
from app.prescience.forecast_report import binary_brier
from app.prescience.joint_forecast import RESPONSE_SCHEMA, joint_request
from scripts.collect_source_forecasts import body_digest, read_cohorts, read_saved_forecast
from scripts.evaluate_belief_replay import _resolution
from scripts.run_tribe_clips import sha256_file, write_json

RATES = (0, 0.25, 0.5, 0.75, 1)
ACTOR = "An independent, probability-calibrated forecaster."
OPTIONS = {"temperature": 0, "seed": 1904, "num_predict": 384, "num_ctx": 4096}
STOCK_SCHEMA = {
    **RESPONSE_SCHEMA,
    "required": ["probability_yes", "supporting_observation_ids"],
    "properties": {k: v for k, v in RESPONSE_SCHEMA["properties"].items() if k != "assessment"},
}


def request_inputs(event, forecasts):
    observed = {source["source_id"]: source["post"] for source in event["sources"]}
    prior = forecasts["prior"]["probability_yes"]
    revision = joint_request(question=event["question"], settlement_rule=event["settlement_rule"],
                             as_of=event["source_cutoff_at"], actor=ACTOR, prior=prior,
                             initial_sources=set(), observed=observed)
    stock = {"question": event["question"], "settlement_rule": event["settlement_rule"], "persona": ACTOR,
             "memory": [], "as_of": event["source_cutoff_at"],
             "observed_sources": [{"observation_id": key, "content": value} for key, value in sorted(observed.items())]}
    stock_prompt = BALLOT_PROMPT + " Treat this as a forecast made at the supplied as_of time, using information available by then."
    stock_messages = [{"role": "system", "content": stock_prompt},
                      {"role": "user", "content": json.dumps(stock, ensure_ascii=False)}]
    common = {"model": MODEL, "stream": False, "think": False, "options": OPTIONS}
    return (
        revision,
        {**common, "messages": revision.messages, "format": RESPONSE_SCHEMA},
        {**common, "messages": stock_messages, "format": STOCK_SCHEMA},
    )


def complete(client, body):
    data = client.post("/api/chat", json=body).raise_for_status().json()
    if data["model"] != MODEL:
        raise ValueError("Ollama returned a different model")
    return {"request_sha256": body_digest(body), "raw": data["message"]["content"], "finish_reason": data["done_reason"]}


def read_event(path, event, forecasts):
    request, joint_body, stock_body = request_inputs(event, forecasts)
    saved = json.loads(path.read_bytes())
    if saved["event"] != event["event_id"]:
        raise ValueError("Wrong forecast event")
    proposal, stock = saved["joint"], saved["stock_style"]
    if (proposal["request_sha256"] != body_digest(joint_body)
            or stock["request_sha256"] != body_digest(stock_body)):
        raise ValueError("Cached completion does not match the frozen prompt")
    revised = request.revise(proposal["raw"], proposal["finish_reason"], 1)
    control = _decode_ballot(stock["raw"], stock["finish_reason"], request.new_source_ids)
    return request.prior, revised["probability_yes"], control["probability_yes"], revised


def collect(archive, priors, output, workers):
    cohorts = read_cohorts(archive)
    with httpx.Client(base_url=BASE_URL, timeout=180, trust_env=False) as client:
        model = installed_model_digest(client)
        if json.loads((priors / "forecaster.json").read_bytes())["model_digest"] != model:
            raise ValueError("Joint forecasts must use the original model digest")
        receipt = {"model": MODEL, "model_digest": model, "options": OPTIONS,
                   "cohorts": {name: sha256_file(archive / f"{name}.json") for name in cohorts}}
        output.mkdir(parents=True, exist_ok=True)
        metadata = output / "receipt.json"
        if metadata.exists() and json.loads(metadata.read_bytes()) != receipt:
            raise ValueError("Joint forecast receipt changed")
        write_json(metadata, receipt)

        def one(event):
            key = event["event_id"]
            target = output / f"{key}.json"
            original = read_saved_forecast(priors / f"{key}.json", event, "reasoned")
            if not target.is_file():
                _, joint, stock = request_inputs(event, original)
                write_json(target, {"event": key, "joint": complete(client, joint), "stock_style": complete(client, stock)})
            read_event(target, event, original)
            print(f"{key}: verified both completions", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for events in cohorts.values():
                list(pool.map(one, events))
        if installed_model_digest(client) != model:
            raise ValueError("The local model digest changed")


def score(archive, priors, cache, report):
    cohorts = read_cohorts(archive)
    receipt = json.loads((cache / "receipt.json").read_bytes())
    if receipt["cohorts"] != {name: sha256_file(archive / f"{name}.json") for name in cohorts}:
        raise ValueError("Joint forecast cohort changed")

    def cohort_rows(cohort):
        rows = []
        for event in cohorts[cohort]:
            key = event["event_id"]
            original = read_saved_forecast(priors / f"{key}.json", event, "reasoned")
            prior, joint, stock, details = read_event(cache / f"{key}.json", event, original)
            outcome = _resolution(archive / "outcomes" / f"{key}.json", event)
            rows.append({"event": key, "outcome": outcome, "starting": prior, "joint_raw": joint,
                         "stock_style": stock, "assessment": details["assessment"],
                         "source_ids": details["supporting_observation_ids"]})
        return rows

    development = cohort_rows("development")
    losses = {rate: fmean(binary_brier((1 - rate) * r["starting"] + rate * r["joint_raw"], r["outcome"])
                          for r in development) for rate in RATES}
    rate = min(RATES, key=lambda x: (losses[x], x))
    write_json(report.with_name("joint-calibration.json"), {
        "rate": rate, "candidate_brier": losses, "events": [r["event"] for r in development],
        "development_sha256": receipt["cohorts"]["development"], "model_digest": receipt["model_digest"],
    })
    data = {"design": "Retrospective prompt comparison with identical frozen evidence. Stock-style is a single "
            "ballot prompt with no simulation or conversation history.", "development_rate": rate}
    for name, rows in (("development", development), ("held-out", cohort_rows("held-out"))):
        for row in rows:
            row["joint_calibrated"] = (1 - rate) * row["starting"] + rate * row["joint_raw"]
            row["brier"] = {arm: binary_brier(row[arm], row["outcome"])
                            for arm in ("starting", "joint_raw", "stock_style", "joint_calibrated")}
        means = {arm: fmean(row["brier"][arm] for row in rows) for arm in rows[0]["brier"]}
        data[name] = {"brier": means, "events": rows}
        print(name, means, flush=True)
    write_json(report, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "priors", "cache", "report"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    if not args.score_only:
        collect(args.archive, args.priors, args.cache, args.workers)
    score(args.archive, args.priors, args.cache, args.report)


if __name__ == "__main__":
    main()
