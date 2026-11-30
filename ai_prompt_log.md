# AI Prompt & Audit Log

**AI assistant used:** Claude (Anthropic)  
**Workflow:** prompt -> first-pass draft (v1) -> line-by-line audit -> refactor -> tests.  
**Note on draft v1:** v1 was written by Claude in the same working session as a deliberately literal,
no-frills implementation of the prompt below (no defensive handling beyond what the prompt spelled out).
It is a real file whose flaws are real, but it is not a transcript of a separate earlier chat run.

---

## 1. Prompt used for the baseline

The assignment's sample prompt, adapted to current model names (the Claude 3.5 models named in
the assignment have been retired by Anthropic):

```text
You are an expert Python AI Infrastructure Engineer. I need an asynchronous, streaming multi-provider
SDK wrapper supporting both OpenAI (gpt-4o-mini, gpt-4o) and Anthropic (claude-haiku-4-5, claude-sonnet-4-6).

Requirements:
1. Environment: Python 3.11+, typed with Pydantic v2.
2. Architecture: a unified class `UnifiedLLMGateway` with
   `async def stream(self, prompt: str, model: str, temperature: float = 0.7) -> AsyncGenerator[StreamChunk, None]`.
   Use official async clients (AsyncOpenAI and AsyncAnthropic).
3. Normalization: a Pydantic `StreamChunk` (delta_text, provider, model, is_final, telemetry).
   Hide chunk-structure differences between providers from the consumer.
4. Token & cost telemetry: static pricing dict (USD per 1M tokens); OpenAI stream usage + tiktoken;
   Anthropic message_start input tokens + accumulated output tokens. On the final chunk return input/output
   tokens, latency, TTFT, tokens/sec, and USD cost.
5. Error handling: typed domain exceptions (GatewayProviderError, RateLimitExceededError); never leak keys.
Provide clean code split into schemas.py, pricing.py, gateway.py.
```

The first-pass draft is preserved in `docs/draft_v1_gateway.py` (annotated with the audit findings below).

---

## 2. Audit of the first draft (audit checklist from the assignment)

| # | Audit item | Finding in draft v1 | Severity |
|---|------------|---------------------|----------|
| 1 | Client instantiation anti-pattern | `AsyncOpenAI()` / `AsyncAnthropic()` constructed **inside** `stream()`: a new connection pool and TLS handshake on every request, and clients are never closed. | Performance / resource leak |
| 2 | OpenAI delta parsing | `event.choices[0].delta.content` crashes with `IndexError` on the final usage-only chunk (empty `choices`), and yields `None` as `delta_text` on role/finish chunks (Pydantic validation error). | **Crash on every request** |
| 3 | Token accounting | `out_tokens += 1` per *chunk* is not a token count; a chunk can hold several tokens, so cost and tokens/sec were wrong. OpenAI usage was read but never used. | Incorrect telemetry |
| 4 | Anthropic usage | Input tokens hard-coded to `0`; `message_start` / `message_delta` events never read, so Anthropic cost was understated. | Incorrect billing math |
| 5 | Cost precision | Float arithmetic plus `round(cost, 6)`: a 1-token request on gpt-4o-mini costs $0.00000015 and rounds to **$0.0**. | Incorrect telemetry |
| 6 | Telemetry timing | `time.time()` is not monotonic; TTFT was taken on the first chunk *including* empty ones. `provider="x"` hard-coded on the final chunk. | Incorrect metrics |
| 7 | Error handling / secrets | No error handling. A 401 from OpenAI echoes a masked key in the exception text; it would reach the UI and logs. | **Security risk** |
| 8 | Temperature range (found during audit) | Anthropic accepts 0 to 1, OpenAI 0 to 2; passing 1.8 to Anthropic would produce an HTTP 400. | Bug |

## 3. Refactors applied (before / after)

**Crash on empty `choices` / `None` content (items 2, 3)**
```diff
-            text = event.choices[0].delta.content
-            ...
-            out_tokens += 1
+            usage = getattr(event, "usage", None)
+            if usage is not None:                      # tail chunk only
+                state.input_tokens = usage.prompt_tokens
+                state.output_tokens = usage.completion_tokens
+            if not event.choices:                      # usage-only chunk
+                continue
+            yield event.choices[0].delta.content or "" # None on role/finish chunks
```

**Persistent, pooled clients (item 1)**
```diff
-    client = AsyncOpenAI()           # inside stream(), every call
+    def _get_client(self, provider):  # created once per gateway, validated, then reused
+        if self._openai is None:
+            self._openai = openai.AsyncOpenAI(api_key=_validate_key("openai", self._openai_key), ...)
+        return self._openai
```

**Anthropic raw events and cumulative usage (item 4)**
```diff
-    async with client.messages.stream(...) as stream: ... in_tokens = 0
+    if etype == "message_start":  state.input_tokens = event.message.usage.input_tokens
+    elif etype == "content_block_delta": yield event.delta.text
+    elif etype == "message_delta": state.output_tokens = event.usage.output_tokens  # cumulative
```

**Decimal cost math (item 5)**
```diff
-    cost = round((in_tokens*p["input"] + out_tokens*p["output"]) / 1_000_000, 6)
+    cost = (Decimal(i)*price.input_per_mtok + Decimal(o)*price.output_per_mtok) / Decimal(1_000_000)
+    return float(cost.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP))   # 1e-8 USD
```

**TTFT and monotonic clock (item 6)**: `time.perf_counter()`; `first_token_at` is set only when the first
*non-empty* text delta arrives, after client creation and before any local tiktoken work.

**Typed errors + redaction (item 7)**
```diff
+    raise self._translate(exc, provider) from None   # SDK exception -> typed domain error, no chain
+    safe = redact_secrets(str(exc))                  # sk-... and masked sk-proj-****abcd -> [REDACTED]
```
A logging filter applies the same redaction to every record from the gateway logger.

**Temperature clamp (item 8)**: `temperature=min(max(temperature, 0.0), 1.0)` for Anthropic; the UI slider is 0 to 1.

## 4. How each fix is verified

| Fix | Test |
|-----|------|
| Item 2: empty choices / None content | `test_1_unified_stream_protocol` (mock stream includes both shapes) |
| Item 1: persistent clients | `test_clients_are_persistent_not_recreated_per_call` |
| Items 3, 4: token accounting | `test_2_token_count_validation`, `test_3_telemetry_sanity` |
| Item 5: sub-cent precision | `test_cost_is_exact_to_micro_cents` |
| Item 7: key safety | `test_4_*`, `test_5_*`, `test_provider_errors_map_to_typed_exceptions` |
| Item 8: temperature | `test_anthropic_temperature_is_clamped` |

## 5. My contributions

- Set up the environment (uv, dependencies, API keys, `.env` handling) and published the repo to GitHub.
- Ran the test suite against the real libraries. This surfaced a missing `httpx` dependency, which I added.
- Tested the app live against OpenAI and Anthropic. Live testing found an Anthropic SDK incompatibility
  (`temperature` rejected with a TypeError) that the mocked tests could not catch, so the gateway now retries
  without it and a regression test covers it.
- Verified the invalid-key demo, error handling, and that `.env` stays out of version control.
- Recorded and narrated the video walkthrough.
