"""UnifiedLLMGateway: one async streaming interface over OpenAI and Anthropic.

Design notes
- Official async SDK clients (AsyncOpenAI / AsyncAnthropic), created once per gateway
  instance and reused, so connection pooling works and no call blocks the event loop.
- Provider-specific stream events are normalized into StreamChunk objects.
- Time-to-first-token is measured to the first NON-EMPTY text delta, not the handshake.
- Cost is computed with Decimal math in pricing.py.
- Every error is translated to a typed domain exception, with API keys redacted.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional

import anthropic
import openai

from .pricing import calculate_cost, get_provider
from .schemas import (
    AuthenticationError,
    ChunkTelemetry,
    GatewayConnectionError,
    GatewayError,
    GatewayProviderError,
    RateLimitExceededError,
    StreamChunk,
)

# --------------------------------------------------------------------------- #
# Secret redaction
# --------------------------------------------------------------------------- #
# Matches OpenAI-style (sk-..., sk-proj-...) and Anthropic-style (sk-ant-...) keys,
# including the partially masked form providers echo back ("sk-proj-****abcd").
_SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-\*\.]{6,}")


def redact_secrets(text: str) -> str:
    """Replace anything that looks like an API key with [REDACTED]."""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


class _RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_secrets(record.getMessage())
        record.args = ()
        return True


logger = logging.getLogger("llm_gateway")
logger.addFilter(_RedactingFilter())

# --------------------------------------------------------------------------- #
# Key validation
# --------------------------------------------------------------------------- #
_KEY_RULES = {
    "openai": ("OPENAI_API_KEY", "sk-"),
    "anthropic": ("ANTHROPIC_API_KEY", "sk-ant-"),
}


def _validate_key(provider: str, key: Optional[str]) -> str:
    """Return a cleaned key or raise a descriptive AuthenticationError (never echoes the key)."""
    env_name, prefix = _KEY_RULES[provider]
    if key is None or not key.strip():
        raise AuthenticationError(
            f"{env_name} is not set. Copy .env.example to .env and add your {provider} key."
        )
    key = key.strip()
    if not key.startswith(prefix) or len(key) < 20 or any(c.isspace() for c in key):
        raise AuthenticationError(
            f"{env_name} is malformed: expected it to start with '{prefix}' and contain no spaces."
        )
    return key


# --------------------------------------------------------------------------- #
# Local token counting (verification only; provider usage is the source of truth)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def _encoding_for(model: str) -> Any:
    import tiktoken

    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:  # non-OpenAI model names: use GPT-4o's encoding as an approximation
        return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str, model: str) -> int:
    """tiktoken count. Exact for OpenAI models, an approximation for Anthropic models."""
    try:
        return len(_encoding_for(model).encode(text))
    except Exception as exc:  # tiktoken missing, or encoding file could not be fetched offline
        logger.debug("tiktoken unavailable (%s); using word-count estimate", type(exc).__name__)
        return max(1, round(len(text.split()) * 1.3))


# --------------------------------------------------------------------------- #
# Gateway
# --------------------------------------------------------------------------- #
@dataclass
class _RunState:
    """Mutable per-request state shared between a provider generator and stream()."""

    started: float = field(default_factory=time.perf_counter)
    first_token_at: Optional[float] = None
    input_tokens: int = 0
    output_tokens: int = 0
    parts: list[str] = field(default_factory=list)


class UnifiedLLMGateway:
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        *,
        openai_client: Any = None,
        anthropic_client: Any = None,
    ) -> None:
        # Keys are read at construction but only validated when that provider is used,
        # so an OpenAI-only user never needs an Anthropic key.
        self._openai_key = openai_api_key if openai_api_key is not None else os.getenv("OPENAI_API_KEY")
        self._anthropic_key = (
            anthropic_api_key if anthropic_api_key is not None else os.getenv("ANTHROPIC_API_KEY")
        )
        self._openai: Any = openai_client  # injectable for tests
        self._anthropic: Any = anthropic_client

    # -- client management (persistent, connection-pooled) ------------------ #
    def _get_client(self, provider: str) -> Any:
        if provider == "openai":
            if self._openai is None:
                key = _validate_key("openai", self._openai_key)
                self._openai = openai.AsyncOpenAI(api_key=key, max_retries=1, timeout=60.0)
            return self._openai
        if self._anthropic is None:
            key = _validate_key("anthropic", self._anthropic_key)
            self._anthropic = anthropic.AsyncAnthropic(api_key=key, max_retries=1, timeout=60.0)
        return self._anthropic

    async def aclose(self) -> None:
        for client in (self._openai, self._anthropic):
            if client is not None and hasattr(client, "close"):
                await client.close()

    # -- public API --------------------------------------------------------- #
    async def stream(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncGenerator[StreamChunk, None]:
        provider = get_provider(model)  # raises UnsupportedModelError
        if not prompt or not prompt.strip():
            raise GatewayError("Prompt must not be empty.")
        client = self._get_client(provider)  # raises AuthenticationError before any network I/O

        state = _RunState()  # clock starts right before the request is dispatched
        source = (
            self._openai_deltas(client, prompt, model, temperature, max_tokens, state)
            if provider == "openai"
            else self._anthropic_deltas(client, prompt, model, temperature, max_tokens, state)
        )
        try:
            async for delta in source:
                if not delta:  # role-only chunks, keep-alives, usage-only tails
                    continue
                if state.first_token_at is None:
                    state.first_token_at = time.perf_counter()
                state.parts.append(delta)
                yield StreamChunk(delta_text=delta, provider=provider, model=model)
        except GatewayError:
            raise
        except Exception as exc:
            raise self._translate(exc, provider) from None  # `from None`: no key-bearing chain

        yield await self._final_chunk(prompt, model, provider, state)

    # -- provider adapters --------------------------------------------------- #
    async def _openai_deltas(
        self, client: Any, prompt: str, model: str, temperature: float, max_tokens: int, state: _RunState
    ) -> AsyncIterator[str]:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for event in response:
            usage = getattr(event, "usage", None)
            if usage is not None:  # arrives once, on the tail chunk
                state.input_tokens = usage.prompt_tokens
                state.output_tokens = usage.completion_tokens
            if not event.choices:  # the usage chunk has an empty choices array
                continue
            yield event.choices[0].delta.content or ""  # content is None on role/finish chunks

    async def _anthropic_deltas(
        self, client: Any, prompt: str, model: str, temperature: float, max_tokens: int, state: _RunState
    ) -> AsyncIterator[str]:
        kwargs: dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        try:
            response = await client.messages.create(
                **kwargs, temperature=min(max(temperature, 0.0), 1.0)  # Anthropic accepts 0..1, OpenAI 0..2
            )
        except TypeError as exc:
            # Some SDK versions no longer accept `temperature` on create(). The TypeError is raised
            # client-side before any network call, so it is safe to retry without it.
            if "temperature" not in str(exc):
                raise
            logger.debug("anthropic SDK rejected temperature; retrying without it")
            response = await client.messages.create(**kwargs)
        async for event in response:
            etype = event.type
            if etype == "message_start":
                state.input_tokens = event.message.usage.input_tokens
                state.output_tokens = event.message.usage.output_tokens
            elif etype == "content_block_delta":
                if getattr(event.delta, "type", None) == "text_delta":
                    yield event.delta.text
            elif etype == "message_delta":
                # usage.output_tokens here is cumulative for the whole message
                state.output_tokens = event.usage.output_tokens
            # content_block_start / content_block_stop / message_stop / ping carry no text

    # -- finalization --------------------------------------------------------- #
    async def _final_chunk(self, prompt: str, model: str, provider: str, state: _RunState) -> StreamChunk:
        ended = time.perf_counter()
        text = "".join(state.parts)
        # Local counting happens AFTER the stream, so it can never inflate TTFT.
        local_prompt = await asyncio.to_thread(count_tokens, prompt, model)
        input_tokens = state.input_tokens or local_prompt
        output_tokens = state.output_tokens or await asyncio.to_thread(count_tokens, text, model)

        latency = ended - state.started
        first = state.first_token_at if state.first_token_at is not None else ended
        gen_window = ended - first
        if gen_window < 1e-6:  # everything arrived at once (or no text): fall back to total latency
            gen_window = max(latency, 1e-6)

        telemetry = ChunkTelemetry(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            prompt_tokens_local=local_prompt,
            total_tokens=input_tokens + output_tokens,
            total_latency_s=round(latency, 6),
            ttft_ms=round((first - state.started) * 1000.0, 4),
            tokens_per_second=round(output_tokens / gen_window, 3),
            total_cost_usd=calculate_cost(model, input_tokens, output_tokens),
        )
        return StreamChunk(delta_text="", provider=provider, model=model, is_final=True, telemetry=telemetry)

    # -- error translation ----------------------------------------------------- #
    @staticmethod
    def _translate(exc: Exception, provider: str) -> GatewayError:
        safe = redact_secrets(str(exc))
        logger.error("%s request failed: %s: %s", provider, type(exc).__name__, safe)
        sdk = openai if provider == "openai" else anthropic
        env_name = _KEY_RULES[provider][0]

        if isinstance(exc, (sdk.AuthenticationError, sdk.PermissionDeniedError)):
            return AuthenticationError(f"{provider} rejected the API key. Check {env_name}.")
        if isinstance(exc, sdk.RateLimitError):
            return RateLimitExceededError(f"{provider} rate limit exceeded. Wait a moment and retry.")
        if isinstance(exc, sdk.APIConnectionError):  # includes APITimeoutError
            return GatewayConnectionError(f"Could not reach {provider}. Check your network connection.")
        if isinstance(exc, sdk.APIStatusError):
            return GatewayProviderError(f"{provider} returned HTTP {exc.status_code}: {safe}")
        return GatewayProviderError(f"Unexpected {provider} failure ({type(exc).__name__}).")
