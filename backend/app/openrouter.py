"""OpenRouter inference for CAMEL actions, ballots, and backend chat."""

import asyncio
import os
import re
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from threading import BoundedSemaphore, Lock
from weakref import WeakKeyDictionary, WeakValueDictionary

from openai import AsyncOpenAI

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"
FALLBACK_MODEL = "inclusionai/ling-3.2-flash:free"
FREE_RPM = 20
_async_pools = WeakKeyDictionary()
_async_pool_lock = Lock()


def openrouter_enabled() -> bool:
    return os.environ.get("LLM_PROVIDER", "").strip().lower() == "openrouter"


def _positive_env(env: Mapping[str, str], name: str, default: int, *, limit: int | None = None) -> int:
    try:
        value = int(env.get(name, str(default)))
        if value < 1 or (limit is not None and value > limit):
            raise ValueError
    except ValueError as error:
        range_text = f"1 to {limit}" if limit is not None else "a positive integer"
        raise ValueError(f"{name} must be {range_text}") from error
    return value


@dataclass(frozen=True)
class OpenRouterSettings:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    max_concurrency: int = 3
    requests_per_minute: int = FREE_RPM
    paid_provider: str | None = None

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("Set OPENROUTER_API_KEY for OpenRouter inference")
        rpm_limit = FREE_RPM if self.paid_provider is None else None
        if (self.max_concurrency < 1 or self.requests_per_minute < 1
                or (rpm_limit is not None and self.requests_per_minute > rpm_limit)):
            raise ValueError("OpenRouter concurrency and request limits are out of range")
        model_pattern = r"[a-z0-9_.-]+/[a-z0-9_.-]+"
        if self.paid_provider is None:
            if re.fullmatch(model_pattern + r":free", self.model, re.IGNORECASE | re.ASCII):
                return
            raise ValueError("OPENROUTER_MODEL must be a specific OpenRouter model ID ending in :free")
        if (not re.fullmatch(model_pattern, self.model, re.IGNORECASE | re.ASCII)
                or self.model.lower().startswith("openrouter/")):
            raise ValueError("Paid OpenRouter inference requires a specific paid model ID")
        if not re.fullmatch(r"[a-z0-9_-]+(?:/[a-z0-9_-]+)*", self.paid_provider):
            raise ValueError("Paid OpenRouter inference requires a provider endpoint slug")

    @classmethod
    def from_env(cls) -> "OpenRouterSettings":
        allow_paid = os.environ.get("OPENROUTER_ALLOW_PAID", "").strip() == "1"
        paid_provider = os.environ.get("OPENROUTER_PAID_PROVIDER", "").strip()
        if allow_paid and not paid_provider:
            raise ValueError("Set OPENROUTER_PAID_PROVIDER when enabling paid inference")
        return cls(
            api_key=os.environ.get("OPENROUTER_API_KEY", "").strip(),
            model=os.environ.get("OPENROUTER_MODEL", "").strip() or DEFAULT_MODEL,
            max_concurrency=_positive_env(os.environ, "OPENROUTER_MAX_CONCURRENCY", 3),
            requests_per_minute=_positive_env(
                os.environ, "OPENROUTER_REQUESTS_PER_MINUTE", FREE_RPM, limit=None if allow_paid else FREE_RPM,
            ),
            paid_provider=paid_provider if allow_paid else None,
        )


class _RequestStarts:
    """Reserve starts against a shared rolling window, including failed requests."""

    def __init__(self, limit: int):
        self.limit = limit
        self._starts: deque[float] = deque()
        self._lock = Lock()

    def delay_or_reserve(self) -> float:
        with self._lock:
            now = time.monotonic()
            while self._starts and now - self._starts[0] >= 60:
                self._starts.popleft()
            if len(self._starts) >= self.limit:
                return self._starts[0] + 60 - now
            self._starts.append(now)
            return 0.0


@lru_cache
def _request_starts(limit: int) -> _RequestStarts:
    return _RequestStarts(limit)


@lru_cache
def _sync_slots(limit: int) -> BoundedSemaphore:
    return BoundedSemaphore(limit)


def _async_slots(limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    with _async_pool_lock:
        pool = _async_pools.setdefault(loop, WeakValueDictionary())
        slots = pool.get(limit)
        if slots is None:
            slots = pool[limit] = asyncio.Semaphore(limit)
        return slots


def _extra_body(settings: OpenRouterSettings) -> dict:
    provider = {"require_parameters": True}
    if settings.paid_provider is not None:
        provider.update(only=[settings.paid_provider], allow_fallbacks=False)
    return {"provider": provider, "reasoning": {"enabled": False}}


def _prepare_request(kwargs: dict, settings: OpenRouterSettings) -> dict:
    # The supported models can follow JSON instructions even when the
    # endpoint lacks response_format. The caller still validates the result.
    response_format = kwargs.pop("response_format", None)
    if response_format is not None:
        if response_format != {"type": "json_object"}:
            raise ValueError("OpenRouter supports prompt-based JSON objects through this adapter")
        kwargs["messages"] = [
            *kwargs["messages"], {"role": "user", "content": "Reply with a single JSON object and no surrounding text."},
        ]
    kwargs["extra_body"] = _extra_body(settings)
    return kwargs


def complete_openrouter(client, **kwargs):
    """Send a synchronous backend request using the process's request budget."""
    settings = OpenRouterSettings.from_env()
    if kwargs["model"] != settings.model:
        raise ValueError("OpenRouter requests must use OPENROUTER_MODEL for this run")
    kwargs = _prepare_request(kwargs, settings)
    starts = _request_starts(settings.requests_per_minute)
    with _sync_slots(settings.max_concurrency):
        while delay := starts.delay_or_reserve():
            time.sleep(delay)
        return client.with_options(max_retries=0).chat.completions.create(**kwargs)


class OpenRouterAdapter:
    """One async request pool shared by the action model and forecast client."""

    def __init__(self, settings: OpenRouterSettings):
        self.settings = settings
        self._starts = _request_starts(settings.requests_per_minute)

    def client(self) -> AsyncOpenAI:
        return AsyncOpenAI(base_url=BASE_URL, api_key=self.settings.api_key, max_retries=0, timeout=60)

    async def _reserve_start(self) -> None:
        while delay := self._starts.delay_or_reserve():
            await asyncio.sleep(delay)

    async def complete(self, client, *, messages, seed=None, max_tokens=1024):
        request = _prepare_request({
            "model": self.settings.model, "messages": messages, "max_tokens": max_tokens,
        }, self.settings)
        if seed is not None:
            request["seed"] = seed
        async with _async_slots(self.settings.max_concurrency):
            await self._reserve_start()
            return await client.chat.completions.create(**request)

    def camel_model(self):
        from camel.models import OpenRouterModel

        adapter = self

        class ConcurrentOpenRouterModel(OpenRouterModel):
            async def _arun(self, messages, response_format=None, tools=None):
                async with _async_slots(adapter.settings.max_concurrency):
                    await adapter._reserve_start()
                    return await super()._arun(messages, response_format, tools)

            def _run(self, messages, response_format=None, tools=None):
                with _sync_slots(adapter.settings.max_concurrency):
                    while delay := adapter._starts.delay_or_reserve():
                        time.sleep(delay)
                    return super()._run(messages, response_format, tools)

            async def aclose(self):
                await self._async_client.close()
                self._client.close()

        return ConcurrentOpenRouterModel(
            model_type=self.settings.model,
            model_config_dict={"max_completion_tokens": 1024, "extra_body": _extra_body(self.settings)},
            api_key=self.settings.api_key,
            url=BASE_URL,
            timeout=60,
            max_retries=0,
        )
