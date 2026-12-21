from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.providers import ChatMessage, ProviderStreamError, StreamMeta, parse_retry_after


class GeminiPart(BaseModel):
    """Part object inside a Gemini candidate content payload."""

    model_config = ConfigDict(extra="ignore")
    text: str | None = None
    thought: bool = False


class GeminiContent(BaseModel):
    """Content object inside a Gemini candidate."""

    model_config = ConfigDict(extra="ignore")
    parts: list[GeminiPart] = []


class GeminiCandidate(BaseModel):
    """Candidate item in a Gemini SSE response chunk."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    content: GeminiContent = GeminiContent()
    finish_reason: str | None = Field(default=None, alias="finishReason")


class GeminiUsageMetadata(BaseModel):
    """Token usage metadata in Gemini SSE response chunks."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    prompt_token_count: int | None = Field(default=None, alias="promptTokenCount")
    candidates_token_count: int | None = Field(default=None, alias="candidatesTokenCount")
    thoughts_token_count: int | None = Field(default=None, alias="thoughtsTokenCount")
    total_token_count: int | None = Field(default=None, alias="totalTokenCount")


class GeminiChunk(BaseModel):
    """Top-level Gemini SSE response chunk."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    candidates: list[GeminiCandidate] = []
    usage_metadata: GeminiUsageMetadata | None = Field(default=None, alias="usageMetadata")


def gemini_thinking_config(model: str) -> tuple[dict[str, object] | None, str]:
    """Select Gemini thinkingConfig per official docs to minimize/disable thinking.

    Official docs: https://ai.google.dev/gemini-api/docs/thinking
    """
    normalized = model.removeprefix("models/")
    if "2.5" in normalized:
        return {"thinkingBudget": 0}, "thinkingBudget=0"
    if normalized.startswith(("gemini-3", "gemini-4")):
        return {"thinkingLevel": "MINIMAL"}, "thinkingLevel=MINIMAL"
    return None, "default (no thinkingConfig)"


def build_gemini_request(
    api_key: str,
    model: str,
    messages: list[ChatMessage],
    *,
    max_output_tokens: int,
) -> tuple[str, dict[str, str], dict[str, str], dict[str, object], str]:
    """Build Gemini streamGenerateContent SSE request details.

    Official docs:
    - Stream generate content: https://ai.google.dev/api/generate-content#method:-models.streamgeneratecontent
    - Thinking config: https://ai.google.dev/gemini-api/docs/thinking
    """
    normalized_model = model.removeprefix("models/")
    thinking_cfg, thinking_label = gemini_thinking_config(normalized_model)
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{normalized_model}:streamGenerateContent"
    )
    params = {"alt": "sse"}
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, object]] = []
    for msg in messages:
        if msg.role == "system":
            system_parts.append({"text": msg.content})
        else:
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.content}]})

    generation_config: dict[str, object] = {"maxOutputTokens": max_output_tokens}
    if thinking_cfg is not None:
        generation_config["thinkingConfig"] = thinking_cfg

    payload: dict[str, object] = {
        "contents": contents,
        "generationConfig": generation_config,
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}

    return url, params, headers, payload, thinking_label


def parse_gemini_sse_line(
    line: str,
    *,
    meta: StreamMeta | None = None,
) -> str | None:
    """Parse one Gemini SSE line into text delta, skipping thought parts.

    Official docs: https://ai.google.dev/api/generate-content#method:-models.streamgeneratecontent
    """
    if not line.startswith("data: "):
        return None
    data_str = line[6:].strip()
    if not data_str:
        return None
    chunk = GeminiChunk.model_validate_json(data_str)
    if meta is not None:
        if chunk.candidates and chunk.candidates[0].finish_reason is not None:
            meta.finish_reason = chunk.candidates[0].finish_reason
        if chunk.usage_metadata is not None:
            meta.prompt_tokens = chunk.usage_metadata.prompt_token_count
            meta.completion_tokens = chunk.usage_metadata.candidates_token_count
            meta.reasoning_tokens = chunk.usage_metadata.thoughts_token_count
            meta.total_tokens = chunk.usage_metadata.total_token_count
    if not chunk.candidates:
        return None
    texts = [
        part.text
        for part in chunk.candidates[0].content.parts
        if part.text and not part.thought
    ]
    return "".join(texts) if texts else None


async def stream_gemini_chat(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    messages: list[ChatMessage],
    *,
    max_output_tokens: int,
    extensions: dict[str, Any] | None = None,
    meta: StreamMeta | None = None,
) -> AsyncIterator[str]:
    """Stream text deltas from Gemini's streamGenerateContent SSE endpoint.

    Official docs:
    - Stream generate content: https://ai.google.dev/api/generate-content#method:-models.streamgeneratecontent
    - Thinking config: https://ai.google.dev/gemini-api/docs/thinking
    """
    url, params, headers, payload, _label = build_gemini_request(
        api_key=api_key,
        model=model,
        messages=messages,
        max_output_tokens=max_output_tokens,
    )
    async with client.stream(
        "POST",
        url,
        params=params,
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
                provider="gemini",
                status_code=resp.status_code,
                retry_after_seconds=parse_retry_after(resp.headers.get("retry-after")),
            )
        async for line in resp.aiter_lines():
            text = parse_gemini_sse_line(line, meta=meta)
            if text:
                yield text
