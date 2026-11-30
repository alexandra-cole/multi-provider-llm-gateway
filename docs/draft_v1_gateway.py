"""FIRST-PASS DRAFT (v1) -- kept ONLY for the audit in ai_prompt_log.md. Do not import or run.

A literal implementation of the sample prompt, before the audit. The BUG comments mark the
audit findings documented in ai_prompt_log.md.
"""
import time
from typing import AsyncGenerator, Optional

from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from pydantic import BaseModel

PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-3-5-haiku-latest": {"input": 0.80, "output": 4.00},
}


class ChunkTelemetry(BaseModel):
    input_tokens: int
    output_tokens: int
    ttft: float
    tokens_per_second: float
    cost: float


class StreamChunk(BaseModel):
    delta_text: str
    provider: str
    model: str
    is_final: bool
    telemetry: Optional[ChunkTelemetry] = None


class UnifiedLLMGateway:
    async def stream(self, prompt: str, model: str, temperature: float = 0.7) -> AsyncGenerator[StreamChunk, None]:
        start = time.time()
        first = None
        out_tokens = 0
        if model.startswith("gpt"):
            client = AsyncOpenAI()  # BUG 1: new client (new connection pool) on every call
            stream = await client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=temperature, stream=True, stream_options={"include_usage": True},
            )
            async for event in stream:
                text = event.choices[0].delta.content  # BUG 2: IndexError on the usage-only chunk; None content
                if first is None:
                    first = time.time()
                yield StreamChunk(delta_text=text, provider="openai", model=model, is_final=False)
                out_tokens += 1  # BUG 3: counts chunks, not tokens
                in_tokens = event.usage.prompt_tokens if event.usage else 0
        else:
            client = AsyncAnthropic()
            async with client.messages.stream(
                model=model, max_tokens=1024, temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for text in stream.text_stream:
                    if first is None:
                        first = time.time()
                    yield StreamChunk(delta_text=text, provider="anthropic", model=model, is_final=False)
                    out_tokens += 1
            in_tokens = 0  # BUG 4: input tokens never read from message_start
        end = time.time()
        cost = (in_tokens * PRICING[model]["input"] + out_tokens * PRICING[model]["output"]) / 1_000_000
        yield StreamChunk(  # BUG 5: float math + round(cost, 6) hides sub-cent costs
            delta_text="", provider="x", model=model, is_final=True,
            telemetry=ChunkTelemetry(
                input_tokens=in_tokens, output_tokens=out_tokens, ttft=first - start,
                tokens_per_second=out_tokens / (end - start), cost=round(cost, 6),
            ),
        )
        # BUG 6: no error handling at all -> raw SDK exceptions (with key fragments) reach the UI
