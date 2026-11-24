import hashlib

import httpx
import pytest

from app import ollama
from scripts.run_matched_twitter import _forecast_deadline


@pytest.mark.asyncio
async def test_local_action_context_is_independent_of_output_limit():
    model = ollama.action_model()
    try:
        assert model.token_limit == ollama.ACTION_CONTEXT_TOKENS
        assert model.model_config_dict["max_tokens"] == ollama.OUTPUT_TOKENS
        assert model.token_limit > model.model_config_dict["max_tokens"]
    finally:
        await model.aclose()


def test_local_model_check_requires_the_pinned_installed_checkpoint():
    def tags(request):
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": ollama.MODEL, "digest": "frozen", "size": 12}]})

    with httpx.Client(base_url=ollama.BASE_URL, transport=httpx.MockTransport(tags)) as client:
        assert ollama.installed_model_digest(client) == "frozen"


def test_local_validation_checks_frozen_model_and_evidence():
    sources = [{"source_id": str(i), "content": f"Frozen text {i}"} for i in range(4)]
    settings = {"model": ollama.MODEL, "forecast_deadline_at": "2020-06-01T00:00:00Z",
                "source_sha256": {source["source_id"]: hashlib.sha256(source["content"].encode()).hexdigest()
                                  for source in sources}}
    config = {"retrospective_benchmark": settings, "event_config": {"initial_posts": sources}}
    assert _forecast_deadline(config, None, False, local_model=ollama.MODEL) is None
    with pytest.raises(ValueError, match="frozen retrospective model"):
        _forecast_deadline(config, None, False, local_model="different-model")
    sources[0]["content"] = "Altered"
    with pytest.raises(ValueError, match="frozen benchmark evidence"):
        _forecast_deadline(config, None, False, local_model=ollama.MODEL)
