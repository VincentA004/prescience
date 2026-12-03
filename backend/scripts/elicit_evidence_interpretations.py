"""Cache blinded single-report LLM interpretations for the frozen macro cohort."""

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from app import ollama
from app.prescience.persona import FAMILY_QUESTIONS
from app.prescience.world_simulation import WorldSimulation
from app.prescience.persona_interpretation import LENSES, PROTOCOL, STANCE, prompt_key, source_topic, valid_readings
from scripts.artifact_io import write_json
from scripts.attention_experiment import DEADLINE
from scripts.demo_investigation import POLICY, archive

FOLLOW_UP = ("none", "prices", "jobs", "production", "regional")
CHOICES = {
    "type": "array", "minItems": 3, "maxItems": 3,
    "items": {"type": "integer", "minimum": 0, "maximum": 4},
}
COMPACT_FORMAT = {
    "type": "object", "required": [*LENSES, "observation"], "additionalProperties": False,
    "properties": dict.fromkeys(LENSES, CHOICES) | {"observation": {"type": "string", "minLength": 1, "maxLength": 90}},
}


def decode_choices(rows):
    if (not isinstance(rows, dict) or rows.keys() != {*LENSES, "observation"}
            or not isinstance(rows["observation"], str)):
        raise ValueError("Missing or invalid lenses")
    readings = {}
    for lens in LENSES:
        codes = rows[lens]
        if not isinstance(codes, list) or len(codes) != 3 or any(type(value) is not int for value in codes):
            raise ValueError("Expected three integer codes per lens")
        direction, share, search = codes
        if not (0 <= direction <= 2 and 0 <= share <= 2 and 0 <= search < len(FOLLOW_UP)):
            raise ValueError("Interpretation codes outside the protocol")
        readings[lens] = {"stance": tuple(STANCE)[direction], "share": share, "search": FOLLOW_UP[search],
                          "reason": rows["observation"]}
    return readings


def evidence_jobs(contracts):
    jobs = {}
    for contract in contracts:
        family = contract["family"]
        for future in contract["futures"]:
            for source in future["scenario"]["evidence"]:
                content = source["content"]
                topic = source_topic(source["id"])
                jobs[prompt_key(family, topic, content)] = family, topic, content
    return jobs


async def interpret_report(client, args, key, family, topic, content):
    prompt = (
        f"Target: {FAMILY_QUESTIONS[family]}\n"
        f"Report ({topic}): {json.dumps(content)}\n"
        f"Analysts: {json.dumps(LENSES)}\n"
        "As each analyst return [direction, sharing importance, next search]. Direction: 0 lowers "
        "chance of Yes, 1 supplies no clear clue, 2 raises chance of Yes. Indirect evidence can "
        "have a direction. Use the actual observation and keep uncertain evidence distinct from "
        "irrelevant evidence. Sharing: 0 skip, 1 useful, 2 high priority. Search: 0 none, 1 prices, "
        "2 jobs, 3 production, 4 regional. Search to resolve a gap the report leaves open. "
        "Also return one observation, a direct report-specific fact in at most 8 words."
    )
    for attempt in range(3):
        response = (await client.post("/api/chat", json={
            "model": args.model, "stream": False, "think": False, "format": COMPACT_FORMAT,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"seed": int(key[:7], 16) + attempt, "temperature": 0, "num_predict": 160,
                        "num_ctx": 2048},
        })).raise_for_status().json()
        try:
            rows = decode_choices(json.loads(response["message"]["content"]))
        except ValueError:
            continue
        if valid_readings(rows):
            return rows
    raise ValueError(f"Invalid interpretations for report {key}")


async def elicit(args):
    contracts = archive()["contracts"]
    selected = [contracts[args.event]] if args.event else contracts.values()
    async with httpx.AsyncClient(base_url=ollama.BASE_URL, timeout=180, trust_env=False) as client:
        models = (await client.get("/api/tags")).raise_for_status().json()["models"]
        digest, = [row["digest"] for row in models if row["name"] == args.model]
        design = {"model": args.model, "digest": digest, "protocol": PROTOCOL}
        artifact = json.loads(args.output.read_bytes()) if args.output.exists() else {"design": design, "readings": {}}
        if artifact["design"] != design or any(not valid_readings(row) for row in artifact["readings"].values()):
            raise ValueError("Use a valid cache for this exact model and interpretation protocol")
        cached = artifact["readings"]

        async def record(family, topic, content):
            key = prompt_key(family, topic, content)
            if key not in cached:
                cached[key] = await interpret_report(client, args, key, family, topic, content)
                write_json(args.output, artifact)
            return cached[key]

        if args.future is not None:
            contract = contracts[args.event]
            entry = contract["futures"][args.future - 1]
            scenario = entry["scenario"]
            simulation = WorldSimulation.from_scenario(scenario | {
                "evidence_interpretations": {},
                "investigation": scenario["investigation"] | {"protect_forecast_route": True},
            })
            await simulation.step()
            simulation.fork_future(int(entry["seed"]))
            simulation.apply_future_intervention({"search_policy": POLICY}, DEADLINE)

            async def interpret(source_id, content):
                return await record(contract["family"], source_topic(source_id), content)

            for _ in range(DEADLINE):
                transition = await simulation.step(interpret=interpret)
                read = sum(len(row["mental_state"]["new_readings"]) for row in transition["actors"].values())
                print(f"tick {transition['tick']}: applied {read} readings, forecast {transition['probability_yes']:.4%}",
                      flush=True)
            return
        jobs = evidence_jobs(selected)
        pending = [(key, job) for key, job in jobs.items() if key not in cached]
        print(f"{len(jobs) - len(pending)} cached, {len(pending)} reports to interpret", flush=True)
        for index, (key, (family, topic, content)) in enumerate(pending, 1):
            await record(family, topic, content)
            if index == 1 or index % 10 == 0 or index == len(pending):
                print(f"{index}/{len(pending)} reports interpreted", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=ollama.MODEL)
    parser.add_argument("--event", choices=archive()["contracts"])
    parser.add_argument("--future", type=int, choices=range(1, 17),
                        help="With --event, call the model on cache misses as a selected future runs")
    args = parser.parse_args()
    if args.future is not None and args.event is None:
        parser.error("--future requires --event")
    asyncio.run(elicit(args))
