from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel


class ChatMessage(BaseModel):
    """Role/content chat message shared across LLM providers."""

    role: Literal["system", "user", "assistant"]
    content: str


def _empty_str_dict() -> dict[str, str]:
    return {}


@dataclass
class StreamMeta:
    """Non-content telemetry captured during an LLM streaming call."""

    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    rate_limit_headers: dict[str, str] = field(default_factory=_empty_str_dict)

    def format_summary(self) -> str:
        """Render finish_reason and token usage as a compact non-secret string."""
        return (
            f"finish={self.finish_reason} "
            f"prompt={self.prompt_tokens} "
            f"completion={self.completion_tokens} "
            f"reasoning={self.reasoning_tokens}"
        )


class ProviderStreamError(RuntimeError):
    """HTTP error returned by an LLM streaming provider."""

    def __init__(
        self,
        provider: str,
        status_code: int,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(f"{provider} returned HTTP {status_code}")
        self.provider = provider
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse a numeric Retry-After header in seconds, or return None."""
    if header_value is None:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
    except ValueError:
        return None
    return seconds if seconds > 0 else None
