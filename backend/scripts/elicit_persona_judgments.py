"""Elicit blinded role-only and biography judgments from Prescience's local model."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from app import ollama
from app.prescience.persona import ROSTER_VERSION, judgment_messages, make_roster, validate_judgments
from app.prescience.round_journal import fingerprint
from app.utils.openai_chat_compat import extract_chat_completion_text
from scripts.artifact_io import write_json
from scripts.compare_macro_attention import MACRO, MEASUREMENTS, PCE_HISTORY, TRAINING, calibrations, compile_cohort
from app.prescience.world_simulation import WorldSimulation


async def elicit(output, master_seed, count, roster_version=ROSTER_VERSION):
    roster = make_roster(master_seed, count, version=roster_version)
    events = json.loads((MACRO / "events.json").read_bytes())["events"]
    base_rates = {}
    for scenario, family, _ in compile_cohort(events, MEASUREMENTS, calibrations(TRAINING, PCE_HISTORY)):
        probability = WorldSimulation.from_scenario(scenario).forecaster.prior_probability
        if base_rates.setdefault(family, probability) != probability:
            raise ValueError("The blinded elicitation requires one historical prior per contract family")
    digest = await asyncio.to_thread(ollama.verify_local_model)
    design = {"model": ollama.MODEL, "model_digest": digest, "master_seed": master_seed,
              "roster": roster, "historical_base_rates": base_rates, "date_blinded": True}
    if roster_version != 1:
        design["roster_version"] = roster_version
    artifact = {"design": design, "families": {}}
    if output.exists():
        artifact = json.loads(output.read_bytes())
        if fingerprint(artifact["design"]) != fingerprint(design):
            raise ValueError("Existing judgments use a different model, roster or briefing")
    async with ollama.ballot_client() as client:
        for family, base in base_rates.items():
            arms = artifact["families"].setdefault(family, {})
            for arm in ("role", "profile"):
                previous = arms.setdefault(arm, {})
                entries = list(roster.items())
                for start in range(0, count, 8):
                    group = dict(entries[start:start + 8])
                    if group.keys() <= previous.keys():
                        continue
                    feedback = None
                    for attempt in range(3):
                        messages = judgment_messages(family, round(base, 6), group,
                                                     full_profile=arm == "profile", feedback=feedback)
                        seed = int(fingerprint([master_seed, family, start, attempt])[:7], 16)
                        response = await client.chat.completions.create(
                            model=ollama.MODEL, messages=messages, seed=seed, max_tokens=1100,
                            response_format={"type": "json_object"}, **ollama.CHAT_OPTIONS,
                        )
                        try:
                            if response.choices[0].finish_reason != "stop":
                                raise ValueError("Judgment generation did not finish")
                            parsed = json.loads(extract_chat_completion_text(response))
                            if not isinstance(parsed, dict) or parsed.keys() != {"judgments"}:
                                raise ValueError("Expected a judgments array")
                            judgments = validate_judgments(parsed["judgments"], group)
                            break
                        except ValueError as error:
                            if attempt == 2:
                                raise
                            feedback = str(error)
                    previous.update({actor: value | {"prompt_sha256": fingerprint(messages), "model_seed": seed}
                                     for actor, value in judgments.items()})
                    write_json(output, artifact)
                    print(f"{family}/{arm}: {len(previous)}/{count} judgments", flush=True)
                print(f"{family}/{arm}: mean prior {mean(j['probability_yes'] for j in previous.values()):.4f}",
                      flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--master-seed", type=int, default=1306)
    parser.add_argument("--agents", type=int, default=16)
    parser.add_argument("--roster-version", type=int, choices=(1, ROSTER_VERSION), default=ROSTER_VERSION)
    args = parser.parse_args()
    asyncio.run(elicit(args.output, args.master_seed, args.agents, args.roster_version))
