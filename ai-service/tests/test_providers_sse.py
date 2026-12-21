import json

import httpx

from app.providers import ChatMessage, parse_retry_after
from app.providers.gemini import build_gemini_request, parse_gemini_sse_line, stream_gemini_chat
from app.providers.groq import parse_groq_sse_line, stream_groq_chat


def test_parse_groq_sse_line_filters_reasoning_by_default() -> None:
    """Reasoning deltas are excluded unless include_reasoning=True."""
    reasoning_line = "data: " + json.dumps({"choices": [{"delta": {"reasoning": "think"}}]})
    content_line = "data: " + json.dumps({"choices": [{"delta": {"content": "hello"}}]})
    assert parse_groq_sse_line(reasoning_line) == (None, False)
    assert parse_groq_sse_line(reasoning_line, include_reasoning=True) == ("think", False)
    assert parse_groq_sse_line(content_line) == ("hello", False)
    assert parse_groq_sse_line("data: [DONE]") == (None, True)
    assert parse_groq_sse_line(": keepalive") == (None, False)


def test_parse_gemini_sse_line_skips_thought_parts() -> None:
    """Gemini SSE parser joins non-thought text parts and skips thought tokens."""
    line = "data: " + json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "internal", "thought": True},
                            {"text": "CLARIFY|"},
                            {"text": "Why?"},
                        ]
                    }
                }
            ]
        }
    )
    assert parse_gemini_sse_line(line) == "CLARIFY|Why?"
    assert parse_gemini_sse_line("event: ping") is None


def test_build_gemini_request_strips_prefix_and_splits_system() -> None:
    """Gemini request strips models/ prefix, sets systemInstruction, and maps assistant->model."""
    url, params, headers, payload, label = build_gemini_request(
        api_key="gem-key",
        model="models/gemini-3.5-flash-lite",
        messages=[
            ChatMessage(role="system", content="sys rule"),
            ChatMessage(role="user", content="u1"),
            ChatMessage(role="assistant", content="a1"),
        ],
        max_output_tokens=128,
    )
    assert url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:streamGenerateContent"
    )
    assert params == {"alt": "sse"}
    assert headers["x-goog-api-key"] == "gem-key"
    assert label == "thinkingLevel=MINIMAL"
    assert payload["systemInstruction"] == {"parts": [{"text": "sys rule"}]}
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": "u1"}]},
        {"role": "model", "parts": [{"text": "a1"}]},
    ]


async def test_stream_groq_and_gemini_with_mock_transport() -> None:
    """Both provider streaming functions parse mocked SSE bodies cleanly."""
    groq_sse = (
        'data: {"choices":[{"delta":{"reasoning":"hmm"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"CLARIFY|"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Why raw bytes?"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    gemini_sse = (
        'data: {"candidates":[{"content":{"parts":[{"text":"EDGE_CASE|"}]}}]}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"What on replay?"}]}}]}\n\n'
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if "groq.com" in request.url.host:
            return httpx.Response(200, text=groq_sse)
        return httpx.Response(200, text=gemini_sse)

    msgs = [ChatMessage(role="user", content="hi")]
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        groq_tokens = [
            t
            async for t in stream_groq_chat(
                client,
                "k",
                "m",
                msgs,
                max_completion_tokens=64,
            )
        ]
        gemini_tokens = [
            t
            async for t in stream_gemini_chat(
                client,
                "k",
                "gemini-3.5-flash-lite",
                msgs,
                max_output_tokens=64,
            )
        ]

    assert groq_tokens == ["CLARIFY|", "Why raw bytes?"]
    assert gemini_tokens == ["EDGE_CASE|", "What on replay?"]


def test_parse_retry_after() -> None:
    """Retry-After parses positive numeric seconds and ignores invalid values."""
    assert parse_retry_after("12") == 12.0
    assert parse_retry_after("2.5") == 2.5
    assert parse_retry_after("0") is None
    assert parse_retry_after("not-a-number") is None
    assert parse_retry_after(None) is None
