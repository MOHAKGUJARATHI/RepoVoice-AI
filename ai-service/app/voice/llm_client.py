import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Literal, cast

import httpx

from app.config import Settings
from app.providers import ChatMessage, ProviderStreamError, StreamMeta
from app.providers.gemini import stream_gemini_chat
from app.providers.groq import stream_groq_chat

logger = logging.getLogger(__name__)

DEFAULT_COOLDOWN_SECONDS = 30.0
# Leave ample headroom for reasoning tokens (e.g. gpt-oss-120b can spend 200+ tokens reasoning
# even at reasoning_effort="low"). Reply length is enforced by ClauseChunker(max_words=...).
DEFAULT_MAX_OUTPUT_TOKENS = 1024


class LlmUnavailableError(RuntimeError):
    """Raised when every model in the LLM failover chain fails or is cooling down."""

    def __init__(
        self,
        message: str,
        *,
        reasons: tuple[str, ...] = (),
        retry_after_seconds: float | None = None,
        last_meta: StreamMeta | None = None,
    ) -> None:
        super().__init__(message)
        self.reasons = reasons
        self.retry_after_seconds = retry_after_seconds
        self.last_meta = last_meta


@dataclass(frozen=True)
class LlmChainEntry:
    """Single provider/model entry in the live LLM failover chain."""

    provider: Literal["groq", "gemini"]
    model: str
    api_key: str

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class ActiveLlmStream:
    """Locked-in LLM stream after the first token has arrived."""

    provider: Literal["groq", "gemini"]
    model: str
    first_token: str
    first_token_ms: float
    _iterator: AsyncIterator[str]
    meta: StreamMeta = field(default_factory=StreamMeta)
    _closed: bool = False

    async def chunks(self) -> AsyncIterator[str]:
        """Yield the already-received first token followed by remaining streamed deltas."""
        yield self.first_token
        if self._closed:
            return
        async for delta in self._iterator:
            if self._closed:
                break
            yield delta

    async def aclose(self) -> None:
        """Close the underlying provider stream immediately."""
        if self._closed:
            return
        self._closed = True
        await _safe_aclose(self._iterator)


def _clean_secret(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def build_llm_chain_entries(
    settings: Settings,
    *,
    force_index: int | None = None,
) -> list[LlmChainEntry]:
    """Build ordered LLM failover entries from Settings, skipping unset ones.

    Chain order:
      0: LIVE_LLM_MODEL (Groq)
      1: LIVE_LLM_MODEL_SECONDARY (Groq)
      2: FALLBACK_LLM_MODEL (Gemini)
    """
    groq_key = (
        _clean_secret(settings.groq_api_key.get_secret_value())
        if settings.groq_api_key is not None
        else None
    )
    gemini_key = (
        _clean_secret(settings.gemini_api_key.get_secret_value())
        if settings.gemini_api_key is not None
        else None
    )

    slots: list[LlmChainEntry | None] = [
        (
            LlmChainEntry(provider="groq", model=m, api_key=groq_key)
            if (groq_key and (m := _clean_secret(settings.live_llm_model)))
            else None
        ),
        (
            LlmChainEntry(provider="groq", model=m, api_key=groq_key)
            if (groq_key and (m := _clean_secret(settings.live_llm_model_secondary)))
            else None
        ),
        (
            LlmChainEntry(provider="gemini", model=m, api_key=gemini_key)
            if (gemini_key and (m := _clean_secret(settings.fallback_llm_model)))
            else None
        ),
    ]

    if force_index is not None:
        if not 0 <= force_index < len(slots):
            raise ValueError(f"force_index must be between 0 and {len(slots) - 1}")
        chosen = slots[force_index]
        return [chosen] if chosen is not None else []

    return [entry for entry in slots if entry is not None]


class LlmChain:
    """Streaming LLM failover chain with per-model 429 cooldowns and first-token timeout."""

    def __init__(
        self,
        entries: list[LlmChainEntry],
        *,
        first_token_timeout_ms: int = 1200,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        simulate_429_indices: set[int] | None = None,
    ) -> None:
        self._entries = entries
        self._first_token_timeout_s = first_token_timeout_ms / 1000.0
        self._max_output_tokens = max_output_tokens
        self._clock = clock
        self._cooldown_until: dict[str, float] = {}
        self._simulate_429_indices = set(simulate_429_indices or ())
        self._client = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(connect=5.0, read=15.0, write=5.0, pool=5.0),
        )

    @property
    def entries(self) -> list[LlmChainEntry]:
        return list(self._entries)

    def cooldown_remaining(self, entry: LlmChainEntry) -> float:
        """Seconds remaining in cooldown for entry, or 0.0 when ready."""
        until = self._cooldown_until.get(entry.key)
        if until is None:
            return 0.0
        remaining = until - self._clock()
        if remaining <= 0.0:
            self._cooldown_until.pop(entry.key, None)
            return 0.0
        return remaining

    def _record_cooldown(self, entry: LlmChainEntry, retry_after_s: float | None) -> None:
        duration = retry_after_s if retry_after_s is not None else DEFAULT_COOLDOWN_SECONDS
        self._cooldown_until[entry.key] = self._clock() + duration
        logger.info(
            "llm_cooldown provider=%s model=%s seconds=%.1f",
            entry.provider,
            entry.model,
            duration,
        )

    def _open_stream(
        self,
        entry: LlmChainEntry,
        messages: list[ChatMessage],
        *,
        meta: StreamMeta,
    ) -> AsyncIterator[str]:
        if entry.provider == "groq":
            return stream_groq_chat(
                client=self._client,
                api_key=entry.api_key,
                model=entry.model,
                messages=messages,
                max_completion_tokens=self._max_output_tokens,
                reasoning_effort="low",
                include_reasoning=False,
                meta=meta,
            )
        return stream_gemini_chat(
            client=self._client,
            api_key=entry.api_key,
            model=entry.model,
            messages=messages,
            max_output_tokens=self._max_output_tokens,
            meta=meta,
        )

    async def start_stream(self, messages: list[ChatMessage]) -> ActiveLlmStream:
        """Try chain entries until the first token arrives; never switch after first token."""
        if not self._entries:
            raise LlmUnavailableError(
                "No LLM entries configured",
                reasons=("no_entries_configured",),
            )

        reasons: list[str] = []
        min_retry_after: float | None = None
        last_meta: StreamMeta | None = None

        def _track_retry_after(seconds: float | None) -> None:
            nonlocal min_retry_after
            if seconds is None or seconds <= 0.0:
                return
            if min_retry_after is None or seconds < min_retry_after:
                min_retry_after = seconds

        for idx, entry in enumerate(self._entries):
            remaining = self.cooldown_remaining(entry)
            if remaining > 0.0:
                logger.info("llm_skip_cooldown provider=%s model=%s", entry.provider, entry.model)
                reasons.append(f"{entry.provider}:{entry.model}=cooldown({remaining:.1f}s)")
                _track_retry_after(remaining)
                continue

            if idx in self._simulate_429_indices:
                self._simulate_429_indices.discard(idx)
                self._record_cooldown(entry, retry_after_s=None)
                logger.info(
                    "llm_failover provider=%s model=%s reason=simulated_429",
                    entry.provider,
                    entry.model,
                )
                reasons.append(f"{entry.provider}:{entry.model}=simulated_429")
                _track_retry_after(DEFAULT_COOLDOWN_SECONDS)
                continue

            t_start = self._clock()
            meta = StreamMeta()
            stream_iter = self._open_stream(entry, messages, meta=meta)
            try:
                first_token = await asyncio.wait_for(
                    stream_iter.__anext__(),
                    timeout=self._first_token_timeout_s,
                )
            except StopAsyncIteration:
                last_meta = meta
                logger.info(
                    "llm_failover provider=%s model=%s reason=empty_stream",
                    entry.provider,
                    entry.model,
                )
                reasons.append(f"{entry.provider}:{entry.model}=empty_stream")
                continue
            except TimeoutError:
                await _safe_aclose(stream_iter)
                last_meta = meta
                logger.info(
                    "llm_failover provider=%s model=%s reason=first_token_timeout",
                    entry.provider,
                    entry.model,
                )
                reasons.append(
                    f"{entry.provider}:{entry.model}=timeout({self._first_token_timeout_s:.2f}s)"
                )
                continue
            except ProviderStreamError as exc:
                await _safe_aclose(stream_iter)
                last_meta = meta
                if exc.status_code == 429:
                    self._record_cooldown(entry, exc.retry_after_seconds)
                    logger.info(
                        "llm_failover provider=%s model=%s reason=http_429",
                        entry.provider,
                        entry.model,
                    )
                    wait_s = (
                        exc.retry_after_seconds
                        if exc.retry_after_seconds is not None
                        else DEFAULT_COOLDOWN_SECONDS
                    )
                    if exc.retry_after_seconds is not None:
                        reasons.append(
                            f"{entry.provider}:{entry.model}=http_429"
                            f"(retry_after={exc.retry_after_seconds:.1f}s)"
                        )
                    else:
                        reasons.append(f"{entry.provider}:{entry.model}=http_429")
                    _track_retry_after(wait_s)
                    continue
                if 500 <= exc.status_code < 600:
                    logger.info(
                        "llm_failover provider=%s model=%s reason=http_%d",
                        entry.provider,
                        entry.model,
                        exc.status_code,
                    )
                    reasons.append(f"{entry.provider}:{entry.model}=http_{exc.status_code}")
                    continue
                logger.info(
                    "llm_failover provider=%s model=%s reason=http_%d",
                    entry.provider,
                    entry.model,
                    exc.status_code,
                )
                reasons.append(f"{entry.provider}:{entry.model}=http_{exc.status_code}")
                continue
            except httpx.TransportError as exc:
                await _safe_aclose(stream_iter)
                logger.info(
                    "llm_failover provider=%s model=%s reason=transport_error",
                    entry.provider,
                    entry.model,
                )
                reasons.append(f"{entry.provider}:{entry.model}={type(exc).__name__}")
                continue

            first_token_ms = round(max(0.0, (self._clock() - t_start) * 1000.0), 2)
            logger.info(
                "llm_first_token provider=%s model=%s first_token_ms=%.1f",
                entry.provider,
                entry.model,
                first_token_ms,
            )
            return ActiveLlmStream(
                provider=entry.provider,
                model=entry.model,
                first_token=first_token,
                first_token_ms=first_token_ms,
                _iterator=stream_iter,
                meta=meta,
            )

        summary = "; ".join(reasons)
        raise LlmUnavailableError(
            f"All configured LLM models failed or are in cooldown: {summary}",
            reasons=tuple(reasons),
            retry_after_seconds=min_retry_after,
            last_meta=last_meta,
        )

    async def aclose(self) -> None:
        """Close the underlying shared HTTP client."""
        await self._client.aclose()


async def _safe_aclose(stream_iter: AsyncIterator[str]) -> None:
    if isinstance(stream_iter, AsyncGenerator):
        with suppress(Exception):
            await cast(AsyncGenerator[str, None], stream_iter).aclose()
