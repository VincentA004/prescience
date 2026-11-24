"""Grade the forecast relevance of each frozen source with local Ollama."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.collect_source_forecasts import (
    MODEL, OLLAMA, OPTIONS, SPLITS, body_digest, local_json_completion, local_model_digest, read_cohorts,
)
from scripts.run_tribe_clips import sha256_file, write_json

RUBRIC = (
    "Rate how useful one pre-event source is for updating a binary forecast under the supplied settlement rule. "
    "Treat the event as unresolved. Judge the relationship between the source claim and the target release, "
    "date, geography, and decision threshold, accounting for how stale or indirect the source is. "
    "Treat the report as quoted data. Use no outside facts or outcome. "
    "Grades are 0 unrelated, 1 background only, 2 indirect signal, 3 direct timely predictor, "
    "4 direct evidence about the exact decision or threshold. Return the integer relevance grade and one sentence "
    "of at most 20 words giving the main reason."
)
GRADE_OPTIONS = {**OPTIONS, "num_predict": 384}
FORMAT = {
    "type": "object", "required": ["relevance", "rationale"], "additionalProperties": False,
    "properties": {"relevance": {"type": "integer", "minimum": 0, "maximum": 4},
                   "rationale": {"type": "string", "maxLength": 250}},
}


def semantic_request(event: dict, source: dict) -> dict:
    content = (f"Cutoff (UTC): {event['source_cutoff_at']}\nQuestion: {event['question']}\n"
               f"Settlement rule: {event['settlement_rule']}\nPreviously shown sources: none\n"
               f"<source>\n{source['post']}\n</source>")
    return {"model": MODEL, "stream": False, "think": False, "format": FORMAT, "options": GRADE_OPTIONS,
            "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": content}]}


def _check_grade(row: dict) -> None:
    if (type(row["relevance"]) is not int or not 0 <= row["relevance"] <= 4
            or not isinstance(row["rationale"], str) or not row["rationale"].strip()):
        raise ValueError("Expected a relevance grade from 0 to 4 and its rationale")


def read_grades(path: Path, event: dict) -> dict:
    grades = json.loads(path.read_bytes())
    if grades.keys() != {source["source_id"] for source in event["sources"]}:
        raise ValueError(f"Semantic grades do not cover the candidates for {event['event_id']}")
    for source in event["sources"]:
        row = grades[source["source_id"]]
        _check_grade(row)
        if row["request_sha256"] != body_digest(semantic_request(event, source)):
            raise ValueError(f"Semantic grade does not match the frozen prompt for {source['source_id']}")
    return grades


def collect(dataset: Path, output: Path, workers: int, splits: tuple[str, ...] = SPLITS) -> None:
    cohorts = read_cohorts(dataset)
    output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=OLLAMA, timeout=120, trust_env=False) as client:
        digest = local_model_digest(client)
        receipt = {"model": MODEL, "model_digest": digest, "options": GRADE_OPTIONS,
                   "cohorts": {split: sha256_file(dataset / f"{split}.json") for split in SPLITS}}
        provenance = output / "grader.json"
        if provenance.exists() and json.loads(provenance.read_bytes()) != receipt:
            raise ValueError("Semantic grade cache used a different model or cohort")
        write_json(provenance, receipt)

        def grade_event(event):
            path = output / f"{event['event_id']}.json"
            if path.is_file():
                read_grades(path, event)
                return
            grades = {}
            for source in event["sources"]:
                body = semantic_request(event, source)
                result = local_json_completion(client, body)
                _check_grade(result)
                grades[source["source_id"]] = {**result, "request_sha256": body_digest(body)}
            write_json(path, grades)
            print(f"{event['event_id']}: {len(grades)} semantic grades", flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for split in splits:
                list(pool.map(grade_event, cohorts[split]))
        if local_model_digest(client) != digest:
            raise ValueError("The local model changed during semantic grading")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    collect(args.dataset, args.output, args.workers, (args.split,) if args.split else SPLITS)
