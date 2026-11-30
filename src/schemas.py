"""Pydantic models and typed domain exceptions for the gateway."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ChunkTelemetry(BaseModel):
    """Metrics attached to the final chunk of a stream."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(ge=0, description="Prompt tokens as reported by the provider")
    output_tokens: int = Field(ge=0, description="Completion tokens as reported by the provider")
    prompt_tokens_local: Optional[int] = Field(
        default=None, description="Local tiktoken count of the prompt text (verification only)"
    )
    total_tokens: int = Field(ge=0)
    total_latency_s: float = Field(ge=0)
    ttft_ms: float = Field(ge=0, description="Time to first non-empty text delta, in ms")
    tokens_per_second: float = Field(ge=0)
    total_cost_usd: float = Field(ge=0, description="Cost in USD, accurate to 1e-8")


class StreamChunk(BaseModel):
    """Provider-agnostic streaming chunk. Consumers never see provider event shapes."""

    delta_text: str
    provider: str
    model: str
    is_final: bool = False
    telemetry: Optional[ChunkTelemetry] = None


# --------------------------------------------------------------------------- #
# Typed domain exceptions. Messages are always passed through redact_secrets().
# --------------------------------------------------------------------------- #
class GatewayError(Exception):
    """Base class for every error the gateway raises on purpose."""


class AuthenticationError(GatewayError):
    """API key is missing, malformed, or rejected by the provider."""


class UnsupportedModelError(GatewayError, ValueError):
    """The requested model is not in the pricing table."""


class GatewayProviderError(GatewayError):
    """The provider returned an error or an unexpected failure occurred."""


class RateLimitExceededError(GatewayProviderError):
    """The provider returned HTTP 429."""


class GatewayConnectionError(GatewayProviderError):
    """Network failure or timeout reaching the provider."""
