from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from app.providers import ChatMessage, ProviderStreamError, StreamMeta, parse_retry_after

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqCompletionTokenDetails(BaseModel):
    """Token breakdown for Groq completion tokens."""

    model_config = ConfigDict(extra="ignore")
    reasoning_tokens: int | None = None


class GroqUsage(BaseModel):
    """Usage statistics returned in Groq's final SSE chunk."""

    model_config = ConfigDict(extra="ignore")
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    completion_tokens_details: GroqCompletionTokenDetails | None = None


class GroqExtra(BaseModel):
    """Provider-specific x_groq metadata block in Groq SSE chunks."""

    model_config = ConfigDict(extra="ignore")
    usage: GroqUsage | None = None


class GroqDelta(BaseModel):
    """Delta object in a Groq SSE chat completion chunk."""

    model_config = ConfigDict(extra="ignore")
    content: str | None = None
    reasoning: str | None = None


class GroqChoice(BaseModel):
    """Choice item in a Groq SSE chat completion chunk."""

    model_config = ConfigDict(extra="ignore")
    delta: GroqDelta = GroqDelta()
    finish_reason: str | None = None


class GroqChunk(BaseModel):
    """Top-level Groq SSE chat completion chunk."""

    model_config = ConfigDict(extra="ignore")
    choices: list[GroqChoice] = []
    usage: GroqUsage | None = None
    x_groq: GroqExtra | None = None


def build_groq_request(
    api_key: str,
    model: str,
    messages: list[ChatMessage],
    *,
    max_completion_tokens: int,
    reasoning_effort: str = "low",
) -> tuple[str, dict[str, str], dict[str, object]]:
    """Build Groq chat completions streaming request URL, headers, and JSON body.

    Official docs:
    - Chat completions: https://console.groq.com/docs/api-reference#chat-create
    - Reasoning effort: https://console.groq.com/docs/reasoning
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, object] = {
        "model": model,
        "messages": [m.model_dump() for m in messages],
        "max_completion_tokens": max_completion_tokens,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return GROQ_CHAT_URL, headers, payload


def _record_groq_meta(chunk: GroqChunk, meta: StreamMeta | None) -> None:
    if meta is None:
        return
    if chunk.choices and chunk.choices[0].finish_reason is not None:
        meta.finish_reason = chunk.choices[0].finish_reason
    usage = chunk.usage or (chunk.x_groq.usage if chunk.x_groq is not None else None)
    if usage is not None:
        meta.prompt_tokens = usage.prompt_tokens
        meta.completion_tokens = usage.completion_tokens
        meta.total_tokens = usage.total_tokens
        if usage.completion_tokens_details is not None:
            meta.reasoning_tokens = usage.completion_tokens_details.reasoning_tokens


def parse_groq_sse_line(
    line: str,
    *,
    include_reasoning: bool = False,
    meta: StreamMeta | None = None,
) -> tuple[str | None, bool]:
    """Parse one Groq SSE line into (delta_text, is_done).

    Official docs: https://console.groq.com/docs/api-reference#chat-create
    """
    if not line.startswith("data: "):
        return None, False
    data_str = line[6:].strip()
    if not data_str:
        return None, False
    if data_str == "[DONE]":
        return None, True
    chunk = GroqChunk.model_validate_json(data_str)
    _record_groq_meta(chunk, meta)
    if not chunk.choices:
        return None, False
    delta = chunk.choices[0].delta
    if delta.content:
        return delta.content, False
    if include_reasoning and delta.reasoning:
        return delta.reasoning, False
    return None, False


async def stream_groq_chat(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    messages: list[ChatMessage],
    *,
    max_completion_tokens: int,
    reasoning_effort: str = "low",
    include_reasoning: bool = False,
    extensions: dict[str, Any] | None = None,
    meta: StreamMeta | None = None,
) -> AsyncIterator[str]:
    """Stream text deltas from Groq's chat completions SSE endpoint.

    Official docs:
    - Chat completions: https://console.groq.com/docs/api-reference#chat-create
    - Reasoning effort: https://console.groq.com/docs/reasoning
    """
    url, headers, payload = build_groq_request(
        api_key=api_key,
        model=model,
        messages=messages,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
    )
    async with client.stream(
        "POST",
        url,
        headers=headers,
        json=payload,
        extensions=extensions,
    ) as resp:
        if meta is not None:
            meta.rate_limit_headers = {
                k.lower(): v
                for k, v in resp.headers.items()
                if k.lower().startswith("x-ratelimit-")
            }
        if resp.status_code >= 400:
            raise ProviderStreamError(
                provider="groq",
                status_code=resp.status_code,
                retry_after_seconds=parse_retry_after(resp.headers.get("retry-after")),
            )
        async for line in resp.aiter_lines():
            text, is_done = parse_groq_sse_line(
                line,
                include_reasoning=include_reasoning,
                meta=meta,
            )
            if is_done:
                break
            if text:
                yield text
