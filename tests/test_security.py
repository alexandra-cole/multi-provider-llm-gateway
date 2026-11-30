"""Security tests: key handling, typed errors, and secret redaction."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anthropic
import httpx
import openai
import pytest

from src.gateway import UnifiedLLMGateway, redact_secrets
from src.schemas import (
    AuthenticationError,
    GatewayConnectionError,
    GatewayProviderError,
    RateLimitExceededError,
)

SECRET = "sk-proj-SUPERSECRET1234567890abcdef"
REQ = httpx.Request("POST", "https://api.example.com/v1/x")


def _status_error(sdk, cls_name: str, status: int, message: str):
    return getattr(sdk, cls_name)(message, response=httpx.Response(status, request=REQ), body=None)


async def _drain(gw: UnifiedLLMGateway, model: str) -> None:
    async for _ in gw.stream("hello", model):
        pass


def _gateway_raising(provider: str, exc: Exception) -> UnifiedLLMGateway:
    failing = AsyncMock(side_effect=exc)
    if provider == "openai":
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=failing)))
        return UnifiedLLMGateway(openai_client=client)
    client = SimpleNamespace(messages=SimpleNamespace(create=failing))
    return UnifiedLLMGateway(anthropic_client=client)


# ------------------------- Test 4: missing / malformed keys ------------------------- #
@pytest.mark.parametrize(
    "model,env_name",
    [("gpt-4o-mini", "OPENAI_API_KEY"), ("claude-haiku-4-5", "ANTHROPIC_API_KEY")],
)
async def test_4_missing_key_raises_descriptive_authentication_error(monkeypatch, model, env_name) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AuthenticationError, match=env_name):
        await _drain(UnifiedLLMGateway(), model)


@pytest.mark.parametrize(
    "model,env_name,bad_key",
    [
        ("gpt-4o-mini", "OPENAI_API_KEY", "your_openai_key_here"),  # the .env.example placeholder
        ("gpt-4o-mini", "OPENAI_API_KEY", "sk-has whitespace inside-0000000000"),
        ("claude-haiku-4-5", "ANTHROPIC_API_KEY", "sk-short"),
        ("claude-haiku-4-5", "ANTHROPIC_API_KEY", "sk-wrongprefix-00000000000000000"),
    ],
)
async def test_4_malformed_key_raises_authentication_error(model, env_name, bad_key) -> None:
    gw = UnifiedLLMGateway(openai_api_key=bad_key, anthropic_api_key=bad_key)
    with pytest.raises(AuthenticationError, match=f"{env_name} is malformed") as info:
        await _drain(gw, model)
    assert bad_key not in str(info.value)  # the bad key itself is never echoed


# ----------------------------- Test 5: secret redaction ----------------------------- #
def test_5_redact_secrets_helper() -> None:
    masked = "Incorrect API key provided: sk-proj-********abcd. See docs."
    for text in (f"key={SECRET}", masked, f"Bearer {SECRET} failed"):
        out = redact_secrets(text)
        assert "SUPERSECRET" not in out and "********abcd" not in out
        assert "[REDACTED]" in out


@pytest.mark.parametrize("provider,model,sdk", [("openai", "gpt-4o-mini", openai), ("anthropic", "claude-haiku-4-5", anthropic)])
async def test_5_provider_401_is_typed_and_never_leaks_key(provider, model, sdk, caplog) -> None:
    exc = _status_error(sdk, "AuthenticationError", 401, f"Incorrect API key provided: {SECRET}")
    gw = _gateway_raising(provider, exc)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(AuthenticationError) as info:
            await _drain(gw, model)

    err = info.value
    assert "SUPERSECRET" not in str(err) and "SUPERSECRET" not in repr(err)
    assert err.__cause__ is None and err.__suppress_context__  # no key-bearing exception chain
    assert "SUPERSECRET" not in caplog.text  # nor in logs


@pytest.mark.parametrize("provider,model,sdk", [("openai", "gpt-4o-mini", openai), ("anthropic", "claude-haiku-4-5", anthropic)])
async def test_provider_errors_map_to_typed_exceptions(provider, model, sdk) -> None:
    rate = _status_error(sdk, "RateLimitError", 429, "slow down")
    with pytest.raises(RateLimitExceededError):
        await _drain(_gateway_raising(provider, rate), model)

    conn = sdk.APIConnectionError(request=REQ)
    with pytest.raises(GatewayConnectionError):
        await _drain(_gateway_raising(provider, conn), model)

    server = _status_error(sdk, "InternalServerError", 500, f"boom {SECRET}")
    with pytest.raises(GatewayProviderError) as info:
        await _drain(_gateway_raising(provider, server), model)
    assert "SUPERSECRET" not in str(info.value)

    weird = _gateway_raising(provider, RuntimeError(f"unexpected {SECRET}"))
    with pytest.raises(GatewayProviderError) as info:
        await _drain(weird, model)
    assert "SUPERSECRET" not in str(info.value)
