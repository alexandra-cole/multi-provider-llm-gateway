"""Static pricing tables (USD per 1,000,000 tokens) and exact cost math.

Cost uses Decimal, not float, so fractional cents never accumulate rounding error.
Results are quantized to 1e-8 USD ("micro-cents"); the UI displays 6 decimals.

Verify against the providers' pricing pages before relying on these numbers:
  OpenAI:    https://openai.com/api/pricing
  Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from .schemas import UnsupportedModelError

_PER_MILLION = Decimal(1_000_000)
_QUANT = Decimal("0.00000001")


@dataclass(frozen=True)
class ModelPrice:
    provider: str
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    retired: bool = False  # still priced so old logs can be costed, but hidden from the UI


def _p(provider: str, inp: str, out: str, retired: bool = False) -> ModelPrice:
    return ModelPrice(provider, Decimal(inp), Decimal(out), retired)


PRICING: dict[str, ModelPrice] = {
    # OpenAI
    "gpt-4o": _p("openai", "2.50", "10.00"),
    "gpt-4o-mini": _p("openai", "0.15", "0.60"),
    # Anthropic (current)
    "claude-sonnet-4-6": _p("anthropic", "3.00", "15.00"),
    "claude-haiku-4-5": _p("anthropic", "1.00", "5.00"),
    # Anthropic (names used in the assignment text; deprecated/retired by Anthropic)
    "claude-3-5-sonnet-latest": _p("anthropic", "3.00", "15.00", retired=True),
    "claude-3-5-haiku-latest": _p("anthropic", "0.80", "4.00", retired=True),
}


def get_price(model: str) -> ModelPrice:
    try:
        return PRICING[model]
    except KeyError:
        known = ", ".join(sorted(PRICING))
        raise UnsupportedModelError(f"Unsupported model '{model}'. Known models: {known}") from None


def get_provider(model: str) -> str:
    return get_price(model).provider


def supported_models(include_retired: bool = False) -> dict[str, list[str]]:
    """Provider -> model list, for the UI dropdowns."""
    out: dict[str, list[str]] = {}
    for name, price in PRICING.items():
        if price.retired and not include_retired:
            continue
        out.setdefault(price.provider, []).append(name)
    return out


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Exact USD cost, quantized to 1e-8."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    price = get_price(model)
    cost = (
        Decimal(input_tokens) * price.input_per_mtok + Decimal(output_tokens) * price.output_per_mtok
    ) / _PER_MILLION
    return float(cost.quantize(_QUANT, rounding=ROUND_HALF_UP))
