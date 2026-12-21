import asyncio
import logging
from collections.abc import AsyncIterator

import httpx
import pytest
from pytest import LogCaptureFixture

from app.providers import ChatMessage
from app.voice.llm_client import LlmChain, LlmChainEntry, LlmUnavailableError


def _entries() -> list[LlmChainEntry]:
    return [
        LlmChainEntry(provider="groq", model="groq-primary", api_key="secret-groq-key"),
        LlmChainEntry(provider="groq", model="groq-secondary", api_key="secret-groq-key"),
        LlmChainEntry(provider="gemini", model="gemini-fallback", api_key="secret-gemini-key"),
    ]


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def test_failover_on_429_respects_retry_after_and_skips_cooldown(
    caplog: LogCaptureFixture,
) -> None:
    """429 fails over immediately, sets Retry-After cooldown, and logs no content/keys."""
    clock = _FakeClock()
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if "groq-primary" in body:
            calls.append("groq-primary")
            return httpx.Response(429, headers={"Retry-After": "12"})
        if "groq-secondary" in body:
            calls.append("groq-secondary")
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"CLARIFY|Secret reply text."}}]}\n\n'
                "data: [DONE]\n\n",
            )
        calls.append("gemini-fallback")
        return httpx.Response(500)

    chain = LlmChain(
        _entries(),
        transport=httpx.MockTransport(_handler),
        clock=clock,
    )
    msgs = [ChatMessage(role="user", content="secret candidate utterance")]
    try:
        with caplog.at_level(logging.DEBUG):
            stream1 = await chain.start_stream(msgs)
            tokens1 = [t async for t in stream1.chunks()]
            await stream1.aclose()

            assert stream1.model == "groq-secondary"
            assert tokens1 == ["CLARIFY|Secret reply text."]
            assert calls == ["groq-primary", "groq-secondary"]

            # Next turn within 12s skips groq-primary entirely.
            calls.clear()
            stream2 = await chain.start_stream(msgs)
            await stream2.aclose()
            assert calls == ["groq-secondary"]

            # After cooldown expires, groq-primary is retried.
            clock.advance(12.5)
            calls.clear()
            stream3 = await chain.start_stream(msgs)
            await stream3.aclose()
            assert calls == ["groq-primary", "groq-secondary"]

        for record in caplog.records:
            msg = record.getMessage()
            assert "secret-groq-key" not in msg
            assert "secret-gemini-key" not in msg
            assert "secret candidate utterance" not in msg
            assert "Secret reply text" not in msg
    finally:
        await chain.aclose()


async def test_failover_on_5xx_connect_error_and_all_fail() -> None:
    """5xx and ConnectError fail over through Groq -> Groq secondary -> Gemini."""

    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if "groq-primary" in body:
            return httpx.Response(503)
        if "groq-secondary" in body:
            raise httpx.ConnectError("refused")
        return httpx.Response(
            200,
            text=(
                'data: {"candidates":[{"content":{"parts":[{"text":"EDGE_CASE|From gem."}]}}]}\n\n'
            ),
        )

    chain = LlmChain(_entries(), transport=httpx.MockTransport(_handler))
    msgs = [ChatMessage(role="user", content="hi")]
    try:
        stream = await chain.start_stream(msgs)
        text = "".join([t async for t in stream.chunks()])
        await stream.aclose()
        assert stream.model == "gemini-fallback"
        assert text == "EDGE_CASE|From gem."
    finally:
        await chain.aclose()

    def _all_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    fail_chain = LlmChain(_entries(), transport=httpx.MockTransport(_all_500))
    try:
        with pytest.raises(LlmUnavailableError) as exc_info:
            await fail_chain.start_stream(msgs)
        err = exc_info.value
        assert len(err.reasons) == 3
        assert "groq:groq-primary=http_500" in err.reasons
        assert "groq:groq-secondary=http_500" in err.reasons
        assert "gemini:gemini-fallback=http_500" in err.reasons
        assert "secret-groq-key" not in str(err)
        assert "secret-gemini-key" not in str(err)
    finally:
        await fail_chain.aclose()


async def test_429_sets_retry_after_on_unavailable_error() -> None:
    """When all entries return 429, LlmUnavailableError reports retry_after_seconds and reason."""

    def _all_429(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "9"})

    chain = LlmChain(_entries()[:1], transport=httpx.MockTransport(_all_429))
    try:
        with pytest.raises(LlmUnavailableError) as exc_info:
            await chain.start_stream([ChatMessage(role="user", content="secret answer")])
        err = exc_info.value
        assert err.retry_after_seconds == 9.0
        assert err.reasons == ("groq:groq-primary=http_429(retry_after=9.0s)",)
        assert "secret answer" not in str(err)
    finally:
        await chain.aclose()


async def test_failover_on_first_token_timeout() -> None:
    """Slow first token triggers timeout failover to the next entry."""

    class _SlowThenOkStream(httpx.AsyncByteStream):
        def __init__(self, delay_s: float, body: bytes) -> None:
            self._delay_s = delay_s
            self._body = body

        async def __aiter__(self) -> AsyncIterator[bytes]:
            await asyncio.sleep(self._delay_s)
            yield self._body

    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if "groq-primary" in body:
            return httpx.Response(
                200,
                stream=_SlowThenOkStream(
                    0.3,
                    b'data: {"choices":[{"delta":{"content":"too late"}}]}\n\n',
                ),
            )
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"CLARIFY|Fast."}}]}\n\n',
        )

    chain = LlmChain(
        _entries(),
        first_token_timeout_ms=50,
        transport=httpx.MockTransport(_handler),
    )
    try:
        stream = await chain.start_stream([ChatMessage(role="user", content="hi")])
        assert stream.model == "groq-secondary"
        assert "".join([t async for t in stream.chunks()]) == "CLARIFY|Fast."
        await stream.aclose()
    finally:
        await chain.aclose()


async def test_empty_stream_triggers_failover_and_captures_meta() -> None:
    """Empty stream (e.g. reasoning hit token cap) fails over to the next entry."""
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if "groq-primary" in body:
            calls.append("groq-primary")
            return httpx.Response(
                200,
                headers={
                    "x-ratelimit-limit-tokens": "8000",
                    "x-ratelimit-remaining-tokens": "7000",
                },
                text=(
                    'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
                    'data: {"choices":[],"usage":{"prompt_tokens":750,"completion_tokens":256,'
                    '"total_tokens":1006,"completion_tokens_details":{"reasoning_tokens":256}}}\n\n'
                    "data: [DONE]\n\n"
                ),
            )
        calls.append("groq-secondary")
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"content":"CLARIFY|Recovered."},'
                '"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    chain = LlmChain(_entries(), transport=httpx.MockTransport(_handler))
    try:
        stream = await chain.start_stream([ChatMessage(role="user", content="hi")])
        assert stream.model == "groq-secondary"
        assert "".join([t async for t in stream.chunks()]) == "CLARIFY|Recovered."
        await stream.aclose()
        assert calls == ["groq-primary", "groq-secondary"]
    finally:
        await chain.aclose()

    def _all_empty(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":750,"completion_tokens":256,'
                '"completion_tokens_details":{"reasoning_tokens":256}}}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    empty_chain = LlmChain(_entries()[:1], transport=httpx.MockTransport(_all_empty))
    try:
        with pytest.raises(LlmUnavailableError) as exc_info:
            await empty_chain.start_stream([ChatMessage(role="user", content="hi")])
        err = exc_info.value
        assert err.reasons == ("groq:groq-primary=empty_stream",)
        assert err.last_meta is not None
        assert err.last_meta.finish_reason == "length"
        assert err.last_meta.reasoning_tokens == 256
    finally:
        await empty_chain.aclose()


async def test_no_switch_mid_stream_after_first_token() -> None:
    """Once the first token is yielded, mid-stream failure raises without failover."""
    calls: list[str] = []

    class _MidStreamFail(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"delta":{"content":"CLARIFY|Start"}}]}\n\n'
            raise httpx.ReadError("dropped mid-stream")

    def _handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if "groq-primary" in body:
            calls.append("groq-primary")
            return httpx.Response(200, stream=_MidStreamFail())
        calls.append("groq-secondary")
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":"SHOULD NOT USE"}}]}\n\n',
        )

    chain = LlmChain(_entries(), transport=httpx.MockTransport(_handler))
    try:
        stream = await chain.start_stream([ChatMessage(role="user", content="hi")])
        assert stream.model == "groq-primary"
        received: list[str] = []
        with pytest.raises(httpx.ReadError):
            async for chunk in stream.chunks():
                received.append(chunk)
        await stream.aclose()
        assert received == ["CLARIFY|Start"]
        assert calls == ["groq-primary"]
    finally:
        await chain.aclose()
