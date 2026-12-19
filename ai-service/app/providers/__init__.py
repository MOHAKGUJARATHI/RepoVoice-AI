from typing import Literal

from pydantic import BaseModel


class ChatMessage(BaseModel):
    """Role/content chat message shared across LLM providers."""

    role: Literal["system", "user", "assistant"]
    content: str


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
