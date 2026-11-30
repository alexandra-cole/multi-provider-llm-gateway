# Multi-Provider LLM Gateway

A unified, **async streaming** gateway over OpenAI and Anthropic with a Streamlit UI and live
telemetry: time-to-first-token, tokens/second, token counts, and USD cost accurate to 1e-8.

**Author:** Alexandra Cole

## 1. Project overview & architecture

```mermaid
sequenceDiagram
    autonumber
    participant UI as Streamlit client (app.py)
    participant Bridge as Background event loop + queue
    participant GW as UnifiedLLMGateway
    participant OA as OpenAI (AsyncOpenAI)
    participant AN as Anthropic (AsyncAnthropic)

    UI->>Bridge: stream(prompt, model, temperature)
    Bridge->>GW: gateway.stream(...)
    GW->>GW: validate key, pick provider from pricing table
    alt provider = openai
        GW->>OA: chat.completions.create(stream=True, include_usage=True)
        OA-->>GW: delta chunks ... usage-only tail chunk
    else provider = anthropic
        GW->>AN: messages.create(stream=True)
        AN-->>GW: message_start, content_block_delta ..., message_delta, message_stop
    end
    GW-->>Bridge: StreamChunk(delta_text) ... normalized
    Bridge-->>UI: chunks rendered token-by-token
    GW-->>UI: final StreamChunk(is_final=True, telemetry)
    Note over GW,UI: Errors become typed exceptions with API keys redacted
```

```
multi-provider-llm-gateway/
├── pyproject.toml / requirements.txt
├── .env.example  .gitignore
├── README.md  ai_prompt_log.md
├── Dockerfile  docker-compose.yml
├── src/
│   ├── gateway.py    # UnifiedLLMGateway, provider adapters, error translation, redaction
│   ├── schemas.py    # StreamChunk, ChunkTelemetry, typed exceptions
│   ├── pricing.py    # price tables + Decimal cost math
│   └── app.py        # Streamlit UI
├── tests/
│   ├── test_gateway.py
│   └── test_security.py
└── docs/draft_v1_gateway.py   # first-pass draft used for the audit
```

## 2. Environment & prerequisites

- Python **3.11+** (3.12 recommended)
- [`uv`](https://docs.astral.sh/uv/) (or `pip`)
- An OpenAI key and/or an Anthropic key. Each provider is only needed if you use its models.
- Internet access on first run (tiktoken downloads its encoding files once, then caches them).

```bash
uv sync                 # creates .venv and installs everything from pyproject.toml
# or: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

## 3. Configuration & security

```bash
cp .env.example .env    # then edit .env and paste your real keys
```

`.env` is listed in `.gitignore`: **never commit real keys.** The gateway validates keys before any
network call, raises a descriptive `AuthenticationError` for missing or malformed keys without echoing them,
and redacts anything that looks like a key (`sk-...`, `sk-ant-...`, masked `sk-proj-****abcd`) from
exception messages and logs.

## 4. Running

```bash
uv run streamlit run src/app.py     # opens http://localhost:8501
uv run pytest -v                    # unit + integration + security tests (fully mocked, no keys needed)
```

**Docker (local server demo):**
```bash
docker compose up --build           # http://localhost:8501
docker compose run --rm gateway pytest -v
```

**Streamlit Community Cloud:** push to GitHub, create an app pointing at `src/app.py`, and add
`OPENAI_API_KEY` / `ANTHROPIC_API_KEY` under *Settings -> Secrets* (TOML: `OPENAI_API_KEY = "sk-..."`).
Streamlit exposes top-level secrets as environment variables, which is what the gateway reads.

## 5. Pricing matrix (USD per 1,000,000 tokens)

| Provider | Model | Input | Output | Status |
|----------|-------|------:|-------:|--------|
| OpenAI | `gpt-4o` | $2.50 | $10.00 | active |
| OpenAI | `gpt-4o-mini` | $0.15 | $0.60 | active |
| Anthropic | `claude-sonnet-4-6` | $3.00 | $15.00 | active |
| Anthropic | `claude-haiku-4-5` | $1.00 | $5.00 | active |
| Anthropic | `claude-3-5-sonnet-latest` | $3.00 | $15.00 | retired (hidden in UI) |
| Anthropic | `claude-3-5-haiku-latest` | $0.80 | $4.00 | retired (hidden in UI) |

Cost = `(input_tokens x input_rate + output_tokens x output_rate) / 1,000,000`, computed with `Decimal` and
quantized to 1e-8 USD. Sources: [OpenAI pricing](https://openai.com/api/pricing),
[Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing). The Claude 3.5 models named in the
assignment have been retired by Anthropic, so the UI uses current equivalents; edit `src/pricing.py` to add models.

## 6. Audit & verification summary

The first AI draft ([`docs/draft_v1_gateway.py`](docs/draft_v1_gateway.py)) was audited line by line;
full before/after diffs are in [`ai_prompt_log.md`](ai_prompt_log.md). Discrepancies fixed:

| Draft v1 problem | Final codebase |
|------------------|----------------|
| `choices[0].delta.content` crashed on the usage-only chunk and on `None` content | Empty `choices` skipped; `content or ""` |
| New SDK client created per request | One persistent, pooled client per provider per gateway |
| `out_tokens += 1` per chunk | Provider usage metadata (OpenAI tail chunk; Anthropic `message_start` + cumulative `message_delta`) |
| Anthropic input tokens hard-coded to 0 | Read from `message_start` |
| Float math, `round(cost, 6)` zeroed tiny costs | `Decimal`, quantized to 1e-8 |
| `time.time()`, TTFT on first chunk of any kind | `perf_counter()`, TTFT at first non-empty text delta |
| No error handling; masked keys echoed in errors | Typed exceptions, `from None`, regex redaction, logging filter |
| Temperature 0-2 sent to Anthropic (0-1) | Clamped |

## 7. Design notes & limitations

- **Streamlit + asyncio:** async SDK clients are bound to one event loop, but Streamlit reruns scripts on
  varying threads. The app runs a single background event loop and bridges chunks through a `queue.Queue`.
- tiktoken is exact for OpenAI models and an approximation for Anthropic models; the provider's usage metadata
  is the billing source of truth and tiktoken is shown only as a prompt-size cross-check.
- Pricing is static by design (per assignment); it does not track price changes, batch, or caching discounts.
