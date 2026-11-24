import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI, RateLimitError

from app import openrouter
from app.openrouter import BASE_URL, DEFAULT_MODEL, FALLBACK_MODEL, OpenRouterAdapter, OpenRouterSettings
from app.utils.openai_chat_compat import create_chat_completion

KEY = "mock-router-key"
MESSAGES = [{"role": "user", "content": "Do nothing"}]
TOOLS = [{
    "type": "function",
    "function": {"name": "do_nothing", "parameters": {"type": "object", "properties": {}}},
}]


def _response(model, *, text=None, tool=None):
    message = {"role": "assistant", "content": text}
    if tool:
        message["tool_calls"] = [{
            "id": "call-1", "type": "function", "function": {"name": tool, "arguments": "{}"},
        }]
    return {
        "id": "completion-1", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": message}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


@pytest.fixture(autouse=True)
def clear_rate_state():
    openrouter._request_starts.cache_clear()
    yield
    openrouter._request_starts.cache_clear()


def test_config_requires_a_pinned_free_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    assert OpenRouterSettings.from_env().model == DEFAULT_MODEL
    assert KEY not in repr(OpenRouterSettings.from_env())
    monkeypatch.setenv("OPENROUTER_MODEL", FALLBACK_MODEL)
    assert OpenRouterSettings.from_env().model == FALLBACK_MODEL
    for model in ("openrouter/free", DEFAULT_MODEL.removesuffix(":free")):
        monkeypatch.setenv("OPENROUTER_MODEL", model)
        with pytest.raises(ValueError, match="model ID ending in :free"):
            OpenRouterSettings.from_env()


def test_paid_model_requires_opt_in_and_provider(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("OPENROUTER_MODEL", DEFAULT_MODEL.removesuffix(":free"))
    monkeypatch.setenv("OPENROUTER_PAID_PROVIDER", "darkbloom/int4")
    monkeypatch.delenv("OPENROUTER_ALLOW_PAID", raising=False)
    with pytest.raises(ValueError, match="ending in :free"):
        OpenRouterSettings.from_env()
    monkeypatch.setenv("OPENROUTER_ALLOW_PAID", "1")
    monkeypatch.setenv("OPENROUTER_REQUESTS_PER_MINUTE", "60")
    assert OpenRouterSettings.from_env().paid_provider == "darkbloom/int4"
    assert OpenRouterSettings.from_env().requests_per_minute == 60
    monkeypatch.delenv("OPENROUTER_PAID_PROVIDER")
    with pytest.raises(ValueError, match="Set OPENROUTER_PAID_PROVIDER"):
        OpenRouterSettings.from_env()


def test_sync_backend_preserves_json_intent_for_nemotron(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    bodies = []

    def handle(request):
        assert request.url.path == "/api/v1/chat/completions"
        body = json.loads(request.content)
        bodies.append(body)
        return httpx.Response(200, json=_response(body["model"], text='{"yes":true}'))

    with OpenAI(base_url=BASE_URL, api_key=KEY, http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
        response = create_chat_completion(
            client, model=DEFAULT_MODEL, messages=MESSAGES, response_format={"type": "json_object"},
        )

    assert response.choices[0].message.content == '{"yes":true}'
    [body] = bodies
    assert "response_format" not in body
    assert "single JSON object" in body["messages"][-1]["content"]
    assert body["provider"] == {"require_parameters": True}
    assert MESSAGES == [{"role": "user", "content": "Do nothing"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "provider"), [
    (DEFAULT_MODEL, None), (FALLBACK_MODEL, None), (DEFAULT_MODEL.removesuffix(":free"), "darkbloom/int4"),
])
async def test_camel_tools_and_ballots_share_a_real_async_request_limit(monkeypatch, model, provider):
    from camel.models import openai_compatible_model

    in_flight = peak = 0
    bodies = []

    async def handle(request):
        nonlocal in_flight, peak
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        body = json.loads(request.content)
        bodies.append(body)
        in_flight += 1
        peak = max(peak, in_flight)
        try:
            await asyncio.sleep(0.015)
            tool = "do_nothing" if body.get("tools") else None
            return httpx.Response(200, json=_response(model, text=None if tool else "OK", tool=tool))
        finally:
            in_flight -= 1

    def async_client(**kwargs):
        return AsyncOpenAI(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)), **kwargs)

    monkeypatch.setattr(openai_compatible_model, "AsyncOpenAI", async_client)
    monkeypatch.setattr(openrouter, "AsyncOpenAI", async_client)
    adapter = OpenRouterAdapter(OpenRouterSettings(KEY, model, max_concurrency=2, paid_provider=provider))
    camel_model = adapter.camel_model()
    try:
        async with adapter.client() as client:
            action, *ballots = await asyncio.gather(
                camel_model.arun(MESSAGES, tools=TOOLS),
                *(adapter.complete(client, messages=MESSAGES, seed=seed) for seed in range(4)),
            )
    finally:
        await camel_model.aclose()

    assert peak == 2
    assert len(bodies) == 5 and {body["model"] for body in bodies} == {model}
    assert len([body for body in bodies if "tools" in body]) == 1
    assert {body["seed"] for body in bodies if "seed" in body} == set(range(4))
    routing = {"require_parameters": True}
    if provider:
        routing.update(only=[provider], allow_fallbacks=False)
    assert all(body["provider"] == routing for body in bodies)
    assert action.choices[0].message.tool_calls[0].function.name == "do_nothing"
    assert all(ballot.choices[0].message.content == "OK" for ballot in ballots)


@pytest.mark.asyncio
async def test_rate_limiting_is_exposed_without_retries_or_model_switch():
    models = []

    async def handle(request):
        models.append(json.loads(request.content)["model"])
        return httpx.Response(429, json={"error": {"message": "quota"}}, headers={"Retry-After": "1"})

    adapter = OpenRouterAdapter(OpenRouterSettings(KEY))
    async with AsyncOpenAI(
        base_url=BASE_URL, api_key=KEY, max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    ) as client:
        with pytest.raises(RateLimitError):
            await adapter.complete(client, messages=MESSAGES)
    assert models == [DEFAULT_MODEL]


def test_rate_window_reserves_starts_atomically(monkeypatch):
    now = 100.0
    monkeypatch.setattr(openrouter, "time", SimpleNamespace(monotonic=lambda: now))
    starts = openrouter._RequestStarts(2)
    assert starts.delay_or_reserve() == 0
    now += 10
    assert starts.delay_or_reserve() == 0
    assert starts.delay_or_reserve() == 50
    now += 50
    assert starts.delay_or_reserve() == 0
    assert starts.delay_or_reserve() == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", [False, True], ids=["model-failure", "account-error"])
async def test_smoke_uses_free_fallback_only_for_model_failure(monkeypatch, blocked):
    from scripts import smoke_openrouter

    models = []

    async def probe(settings):
        models.append(settings.model)
        return (False, blocked) if settings.model == DEFAULT_MODEL else (True, False)

    monkeypatch.setattr(smoke_openrouter, "_probe", probe)
    result = await smoke_openrouter._run(OpenRouterSettings(KEY), try_fallback=True)
    assert (result, models) == ((1, [DEFAULT_MODEL]) if blocked else (0, [DEFAULT_MODEL, FALLBACK_MODEL]))
