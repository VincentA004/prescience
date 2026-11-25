"""Pinned local inference settings for the ranked OASIS validation."""

import os

import httpx
from openai import AsyncOpenAI


def _loopback_url() -> str:
    port = os.environ.get("PRESCIENCE_OLLAMA_PORT", "11434")
    if not port.isascii() or not port.isdecimal() or len(port) > 5 or not 1 <= int(port) <= 65535:
        raise ValueError("PRESCIENCE_OLLAMA_PORT must be a valid TCP port")
    return f"http://127.0.0.1:{int(port)}"


BASE_URL = _loopback_url()
MODEL = "qwen3.5:9b"
ACTION_CONTEXT_TOKENS = 24_576
OUTPUT_TOKENS = 384
CHAT_OPTIONS = {"temperature": 0, "reasoning_effort": "none"}
BALLOT_FORMAT = {
    "type": "json_schema", "json_schema": {
        "name": "forecast_ballot", "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False,
            "required": ["probability_yes", "supporting_observation_ids"],
            "properties": {
                "probability_yes": {"type": "number", "minimum": 0, "maximum": 1},
                "supporting_observation_ids": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}


def ollama_enabled() -> bool:
    return os.environ.get("LLM_PROVIDER", "").strip().lower() == "ollama"


def installed_model_digest(client: httpx.Client) -> str:
    models = client.get("/api/tags").raise_for_status().json()["models"]
    matches = [item["digest"] for item in models if item["name"] == MODEL and item["size"] > 0]
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"The local Ollama server must have {MODEL} installed")
    return matches[0]


def verify_local_model() -> str:
    with httpx.Client(base_url=BASE_URL, timeout=20, trust_env=False) as client:
        return installed_model_digest(client)


def ballot_client() -> AsyncOpenAI:
    return AsyncOpenAI(base_url=f"{BASE_URL}/v1", api_key="ollama", timeout=180, max_retries=0,
                       http_client=httpx.AsyncClient(trust_env=False))


def action_model():
    from camel.models import OpenAIModel

    class OllamaActionModel(OpenAIModel):
        @property
        def token_limit(self) -> int:
            # CAMEL otherwise treats the completion limit as the context limit.
            return ACTION_CONTEXT_TOKENS

        async def aclose(self):
            await self._async_client.close()
            self._client.close()

    return OllamaActionModel(model_type=MODEL, url=f"{BASE_URL}/v1", api_key="ollama", timeout=180, max_retries=0,
                             model_config_dict={**CHAT_OPTIONS, "max_tokens": OUTPUT_TOKENS})
