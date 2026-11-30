"""Streamlit front end for the UnifiedLLMGateway.

Run:  uv run streamlit run src/app.py

Streamlit re-executes this script on every interaction, and each execution may be on a
different thread. Async SDK clients are bound to the event loop they were first used on,
so we run ONE long-lived event loop on a background thread, keep ONE gateway on it, and
bridge streamed chunks back to the Streamlit thread through a queue.
"""
from __future__ import annotations

import asyncio
import queue
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src.*` importable

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.gateway import UnifiedLLMGateway  # noqa: E402
from src.pricing import PRICING, supported_models  # noqa: E402
from src.schemas import ChunkTelemetry, GatewayError, GatewayProviderError, StreamChunk  # noqa: E402

load_dotenv()

# Deliberately invalid but well-formed keys: they pass local validation, so the request
# reaches the provider and comes back as a real HTTP 401 (used for the error-handling demo).
_DEMO_BAD_OPENAI = "sk-invalid-demo-key-000000000000000000"
_DEMO_BAD_ANTHROPIC = "sk-ant-invalid-demo-key-0000000000000000"


@st.cache_resource
def get_runtime() -> tuple[asyncio.AbstractEventLoop, UnifiedLLMGateway, UnifiedLLMGateway]:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True, name="gateway-loop").start()
    real = UnifiedLLMGateway()
    bad = UnifiedLLMGateway(openai_api_key=_DEMO_BAD_OPENAI, anthropic_api_key=_DEMO_BAD_ANTHROPIC)
    return loop, real, bad


_DONE = object()


def stream_sync(
    loop: asyncio.AbstractEventLoop,
    gateway: UnifiedLLMGateway,
    prompt: str,
    model: str,
    temperature: float,
) -> Iterator[StreamChunk]:
    """Sync iterator over the gateway's async stream (chunks arrive as they are produced)."""
    q: queue.Queue = queue.Queue()

    async def pump() -> None:
        try:
            async for chunk in gateway.stream(prompt, model, temperature):
                q.put(chunk)
        except GatewayError as exc:
            q.put(exc)
        except Exception as exc:  # never surface raw messages/stack traces from unknown errors
            q.put(GatewayProviderError(f"Unexpected error ({type(exc).__name__})."))
        finally:
            q.put(_DONE)

    asyncio.run_coroutine_threadsafe(pump(), loop)
    while True:
        item = q.get()
        if item is _DONE:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def render_metrics(placeholder, tel: ChunkTelemetry | None, live: str | None = None) -> None:
    dash = "—"
    with placeholder.container():
        st.subheader("Live telemetry")
        if live:
            st.caption(live)
        st.metric("Time to first token", f"{tel.ttft_ms:,.0f} ms" if tel else dash)
        st.metric("Generation speed", f"{tel.tokens_per_second:,.1f} tokens/s" if tel else dash)
        c1, c2 = st.columns(2)
        c1.metric("Prompt tokens", f"{tel.input_tokens:,}" if tel else dash)
        c2.metric("Completion tokens", f"{tel.output_tokens:,}" if tel else dash)
        st.metric("Execution cost", f"${tel.total_cost_usd:,.6f}" if tel else dash)
        if tel:
            st.caption(
                f"Total latency {tel.total_latency_s:.2f}s · local tiktoken prompt check: "
                f"{tel.prompt_tokens_local} tokens"
            )


def main() -> None:
    st.set_page_config(page_title="Multi-Provider LLM Gateway", page_icon="⚡", layout="wide")
    st.title("⚡ Multi-Provider LLM Gateway")
    st.caption("One async streaming interface for OpenAI and Anthropic, with live cost telemetry.")

    loop, real_gateway, bad_gateway = get_runtime()
    models = supported_models()
    st.session_state.setdefault("runs", [])
    st.session_state.setdefault("last_tel", None)

    with st.sidebar:
        st.header("Settings")
        provider = st.selectbox("Provider", list(models), format_func=str.capitalize)
        model = st.selectbox("Model", models[provider])
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.05)
        simulate_bad_key = st.checkbox("Demo: use an invalid API key", help="Shows typed error handling.")
        st.divider()
        metrics_ph = st.empty()
    render_metrics(metrics_ph, st.session_state.last_tel)

    prompt = st.text_area(
        "Prompt",
        value="Explain in three sentences why streaming responses matter for LLM apps.",
        height=120,
    )
    go = st.button("Generate", type="primary", use_container_width=True)
    output_ph = st.empty()

    if go:
        gateway = bad_gateway if simulate_bad_key else real_gateway
        text, chunks, t0 = "", 0, time.perf_counter()
        try:
            for chunk in stream_sync(loop, gateway, prompt, model, temperature):
                if chunk.is_final:
                    tel = chunk.telemetry
                    st.session_state.last_tel = tel
                    st.session_state.runs.append(
                        {
                            "Provider": provider,
                            "Model": model,
                            "TTFT (ms)": round(tel.ttft_ms),
                            "Tokens/s": round(tel.tokens_per_second, 1),
                            "In tokens": tel.input_tokens,
                            "Out tokens": tel.output_tokens,
                            "Cost (USD)": f"{tel.total_cost_usd:.6f}",
                        }
                    )
                    render_metrics(metrics_ph, tel)
                else:
                    text += chunk.delta_text
                    chunks += 1
                    output_ph.markdown(text + "▌")  # token-by-token render, no UI freeze
                    if chunks % 8 == 1:  # throttle sidebar redraws; the text itself updates every chunk
                        render_metrics(
                            metrics_ph,
                            st.session_state.last_tel,
                            live=f"Streaming… {chunks} chunks, {time.perf_counter() - t0:.1f}s",
                        )
            output_ph.markdown(text)
        except GatewayError as exc:
            output_ph.empty()
            st.error(f"**{type(exc).__name__}**: {exc}")

    if st.session_state.runs:
        st.subheader("Run history")
        st.dataframe(st.session_state.runs, use_container_width=True, hide_index=True)
        with st.expander("Pricing table (USD per 1M tokens)"):
            st.table(
                [
                    {"Model": m, "Input": f"${p.input_per_mtok}", "Output": f"${p.output_per_mtok}"}
                    for m, p in PRICING.items()
                    if not p.retired
                ]
            )


main()
