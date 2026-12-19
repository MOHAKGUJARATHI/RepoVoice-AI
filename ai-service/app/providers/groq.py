from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from app.providers import ChatMessage, ProviderStreamError, parse_retry_after

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqDelta(BaseModel):
    """Delta object in a Groq SSE chat completion chunk."""

    model_config = ConfigDict(extra="ignore")
    content: str | None = None
    reasoning: str | None = None


class GroqChoice(BaseModel):
    """Choice item in a Groq SSE chat completion chunk."""

    model_config = ConfigDict(extra="ignore")
    delta: GroqDelta = GroqDelta()


class GroqChunk(BaseModel):
    """Top-level Groq SSE chat completion chunk."""

    model_config = ConfigDict(extra="ignore")
    choices: list[GroqChoice] = []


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
    }
    return GROQ_CHAT_URL, headers, payload


def parse_groq_sse_line(
    line: str,
    *,
    include_reasoning: bool = False,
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
        if resp.status_code >= 400:
            raise ProviderStreamError(
                provider="groq",
                status_code=resp.status_code,
                retry_after_seconds=parse_retry_after(resp.headers.get("retry-after")),
            )
        async for line in resp.aiter_lines():
            text, is_done = parse_groq_sse_line(line, include_reasoning=include_reasoning)
            if is_done:
                break
            if text:
                yield text
