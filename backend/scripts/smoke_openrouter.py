"""Probe the configured model with concurrent, synthetic inference calls."""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.utils.openai_chat_compat import extract_chat_completion_text
from app.openrouter import FALLBACK_MODEL, OpenRouterAdapter, OpenRouterSettings
from app.prescience.forecast import _decode_ballot

NO_OP = {
    "type": "function",
    "function": {
        "name": "do_nothing", "description": "Record that the synthetic actor takes no social action.",
        "parameters": {"type": "object", "properties": {}},
    },
}
BALLOT = {"probability_yes": 0.5, "supporting_observation_ids": []}


async def _probe(settings: OpenRouterSettings) -> tuple[bool, bool]:
    adapter = OpenRouterAdapter(settings)
    model = adapter.camel_model()

    def message(content):
        return [{"role": "user", "content": content}]

    async with adapter.client() as client:
        async def plain():
            response = await adapter.complete(client, messages=message("Reply with exactly PRESCIENCE_OK."), max_tokens=128)
            return extract_chat_completion_text(response).strip() == "PRESCIENCE_OK"

        async def tool():
            response = await model.arun(message("Use the do_nothing tool now. Return only the tool call."), tools=[NO_OP])
            choice = response.choices[0]
            calls = choice.message.tool_calls or []
            return (
                choice.finish_reason == "tool_calls" and len(calls) == 1
                and calls[0].function.name == "do_nothing" and json.loads(calls[0].function.arguments) == {}
            )

        async def ballot():
            response = await adapter.complete(
                client, messages=message(f"Reply with only this JSON object: {json.dumps(BALLOT)}"),
                seed=1741, max_tokens=128,
            )
            decoded = _decode_ballot(
                extract_chat_completion_text(response), response.choices[0].finish_reason, set(), allow_json_fence=True,
            )
            return all(decoded[key] == value for key, value in BALLOT.items())

        async def check(name, call):
            start = time.monotonic()
            try:
                passed = await call()
                status, blocked = "passed" if passed else "invalid response", False
            except APIError as error:
                code = getattr(error, "status_code", None)
                status = f"HTTP {code}" if code is not None else type(error).__name__
                passed, blocked = False, code in {401, 402, 403, 429}
            except (ValueError, TypeError, AttributeError, IndexError):
                passed, blocked, status = False, False, "invalid response"
            print(f"{name}: {status} ({time.monotonic() - start:.2f}s)")
            return passed, blocked

        print(f"OpenRouter model: {settings.model} (parallel limit {settings.max_concurrency})")
        try:
            results = await asyncio.gather(check("text", plain), check("tool", tool), check("ballot", ballot))
        finally:
            await model.aclose()
    return all(passed for passed, _ in results), any(blocked for _, blocked in results)


async def _run(settings: OpenRouterSettings, try_fallback: bool) -> int:
    passed, blocked = await _probe(settings)
    if not passed and not blocked and try_fallback and settings.paid_provider is None and settings.model != FALLBACK_MODEL:
        fallback = replace(settings, model=FALLBACK_MODEL)
        passed, _ = await _probe(fallback)
        if passed:
            print(f"Set OPENROUTER_MODEL={fallback.model} before starting a matched run.")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--try-fallback", action="store_true", help="Try Ling if the first model fails its capability check")
    args = parser.parse_args()
    project_env = BACKEND.parent / ".env"
    load_dotenv(project_env if project_env.is_file() else BACKEND / ".env")
    try:
        settings = OpenRouterSettings.from_env()
    except ValueError as error:
        parser.error(str(error))
    return asyncio.run(_run(settings, args.try_fallback))


if __name__ == "__main__":
    raise SystemExit(main())
