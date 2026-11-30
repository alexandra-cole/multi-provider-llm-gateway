"""Gateway reliability tests. All provider traffic is mocked: no keys or network needed."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.gateway import UnifiedLLMGateway, count_tokens
from src.pricing import calculate_cost
from src.schemas import StreamChunk, UnsupportedModelError

WORDS = ["Streaming ", "makes ", "apps ", "feel ", "instant."]
EXPECTED = "".join(WORDS)


# ----------------------------- fake provider streams ----------------------------- #
def _openai_stream(prompt_tokens: int = 40, completion_tokens: int = 25):
    async def gen():
        # role-only first chunk: delta.content is None (the AI draft crashed on this)
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))], usage=None)
        for w in WORDS:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=w))], usage=None)
        # final usage-only chunk: EMPTY choices array
        yield SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        )

    return gen()


def _anthropic_stream(input_tokens: int = 40, output_tokens: int = 25):
    async def gen():
        yield SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=1)),
        )
        yield SimpleNamespace(type="content_block_start")
        yield SimpleNamespace(type="ping")
        for w in WORDS:
            yield SimpleNamespace(
                type="content_block_delta", delta=SimpleNamespace(type="text_delta", text=w)
            )
        yield SimpleNamespace(type="content_block_stop")
        yield SimpleNamespace(type="message_delta", usage=SimpleNamespace(output_tokens=output_tokens))
        yield SimpleNamespace(type="message_stop")

    return gen()


def make_gateway(prompt_tokens: int = 40, completion_tokens: int = 25) -> UnifiedLLMGateway:
    oa = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(side_effect=lambda **_: _openai_stream(prompt_tokens, completion_tokens))
            )
        )
    )
    an = SimpleNamespace(
        messages=SimpleNamespace(
            create=AsyncMock(side_effect=lambda **_: _anthropic_stream(prompt_tokens, completion_tokens))
        )
    )
    return UnifiedLLMGateway(openai_client=oa, anthropic_client=an)


async def collect(gw: UnifiedLLMGateway, prompt: str, model: str) -> list[StreamChunk]:
    return [c async for c in gw.stream(prompt, model)]


CASES = [("gpt-4o-mini", "openai"), ("claude-haiku-4-5", "anthropic")]


# ----------------------------------- tests ----------------------------------- #
@pytest.mark.parametrize("model,provider", CASES)
async def test_1_unified_stream_protocol(model: str, provider: str) -> None:
    """Both providers yield valid StreamChunk objects that concatenate to the expected text."""
    chunks = await collect(make_gateway(), "hello", model)

    assert all(isinstance(c, StreamChunk) for c in chunks)
    assert all(c.provider == provider and c.model == model for c in chunks)
    assert "".join(c.delta_text for c in chunks) == EXPECTED
    assert [c.is_final for c in chunks].count(True) == 1 and chunks[-1].is_final
    assert all(c.telemetry is None for c in chunks[:-1])


async def test_2_token_count_validation() -> None:
    """Provider-reported prompt tokens match a local tiktoken count within +/-10%."""
    pytest.importorskip("tiktoken")
    prompt = " ".join(["hello"] * 50)  # deterministic 50-word prompt
    local = count_tokens(prompt, "gpt-4o-mini")
    framing_overhead = 3  # chat-format framing tokens the API adds around a single user message
    gw = make_gateway(prompt_tokens=local + framing_overhead)

    final = (await collect(gw, prompt, "gpt-4o-mini"))[-1]

    reported = final.telemetry.input_tokens
    assert reported == local + framing_overhead
    assert abs(reported - local) / local <= 0.10
    assert final.telemetry.prompt_tokens_local == local


@pytest.mark.parametrize("model,provider", CASES)
async def test_3_telemetry_sanity(model: str, provider: str) -> None:
    final = (await collect(make_gateway(120, 80), "hello", model))[-1]
    tel = final.telemetry

    assert final.is_final is True
    assert tel.total_cost_usd > 0
    assert tel.tokens_per_second > 0
    assert tel.ttft_ms > 0
    assert tel.input_tokens == 120 and tel.output_tokens == 80
    assert tel.total_tokens == 200
    assert tel.total_cost_usd == pytest.approx(calculate_cost(model, 120, 80), abs=1e-9)


def test_cost_is_exact_to_micro_cents() -> None:
    # 1000*0.15/1e6 + 500*0.60/1e6 = 0.00015 + 0.0003
    assert calculate_cost("gpt-4o-mini", 1000, 500) == pytest.approx(0.00045, abs=1e-12)
    # 1 token must not round to zero (the AI draft used round(cost, 6) -> 0.0)
    assert calculate_cost("gpt-4o-mini", 1, 0) > 0
    assert calculate_cost("claude-haiku-4-5", 0, 0) == 0


def test_unsupported_model_raises_typed_error() -> None:
    with pytest.raises(UnsupportedModelError):
        calculate_cost("not-a-model", 1, 1)


async def test_clients_are_persistent_not_recreated_per_call() -> None:
    gw = make_gateway()
    first = gw._get_client("openai")
    await collect(gw, "one", "gpt-4o-mini")
    await collect(gw, "two", "gpt-4o-mini")
    assert gw._get_client("openai") is first
    assert first.chat.completions.create.await_count == 2


async def test_anthropic_temperature_is_clamped() -> None:
    gw = make_gateway()
    async for _ in gw.stream("hi", "claude-haiku-4-5", temperature=1.8):
        pass
    kwargs = gw._anthropic.messages.create.await_args.kwargs
    assert kwargs["temperature"] == 1.0


async def test_anthropic_sdk_without_temperature_param_still_streams() -> None:
    """Newer SDKs reject `temperature` with a TypeError; the gateway must retry without it."""

    async def create(**kwargs):
        if "temperature" in kwargs:
            raise TypeError("AsyncMessages.create() got an unexpected keyword argument 'temperature'")
        return _anthropic_stream()

    gw = UnifiedLLMGateway(
        anthropic_client=SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=create)))
    )
    chunks = await collect(gw, "hello", "claude-haiku-4-5")

    assert "".join(c.delta_text for c in chunks) == EXPECTED
    assert chunks[-1].is_final
    assert "temperature" not in gw._anthropic.messages.create.await_args.kwargs
