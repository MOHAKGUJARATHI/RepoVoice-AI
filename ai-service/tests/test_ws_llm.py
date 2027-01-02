import asyncio
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import AbstractContextManager
from typing import Any, Protocol, Self, cast

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture
from starlette.testclient import WebSocketTestSession

from app.config import Settings, get_settings
from app.providers import ChatMessage
from app.voice.llm_client import LlmUnavailableError
from app.voice.stt_stream import SttEvent, UtteranceComplete
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import LlmStreamProtocol, SessionRegistry, handle_interview_ws

TEST_SECRET = "ws-llm-test-secret"
VALID_ORIGIN = "http://localhost:5173"


class _WsTestClient(Protocol):
    def websocket_connect(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> AbstractContextManager[WebSocketTestSession]: ...


class _FakeSttSession:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[SttEvent | None] = asyncio.Queue()
        self.finalized = threading.Event()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._queue.put_nowait(None)

    async def send_audio(self, pcm: bytes) -> None:
        _ = pcm

    async def finalize(self) -> None:
        self.finalized.set()

    def emit(self, event: SttEvent) -> None:
        self._queue.put_nowait(event)

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            yield item


class _FakeLlmStream:
    def __init__(self, model: str, tokens: list[str]) -> None:
        self._model = model
        self._tokens = tokens
        self.closed = False
        self.closed_event = threading.Event()

    @property
    def model(self) -> str:
        return self._model

    async def chunks(self) -> AsyncIterator[str]:
        for tok in self._tokens:
            if self.closed:
                return
            yield tok

    async def aclose(self) -> None:
        self.closed = True
        self.closed_event.set()


class _FakeLlmChain:
    def __init__(
        self,
        *,
        tokens: list[str] | None = None,
        model: str = "fake-groq-model",
        fail: bool = False,
    ) -> None:
        self._tokens = tokens or []
        self._model = model
        self._fail = fail
        self.calls: list[list[ChatMessage]] = []
        self.streams: list[_FakeLlmStream] = []

    async def start_stream(self, messages: list[ChatMessage]) -> LlmStreamProtocol:
        self.calls.append(messages)
        if self._fail:
            raise LlmUnavailableError("all models down")
        stream = _FakeLlmStream(self._model, self._tokens)
        self.streams.append(stream)
        return stream


def _make_app(stt: _FakeSttSession, llm: _FakeLlmChain) -> FastAPI:
    test_app = FastAPI()
    registry = SessionRegistry()
    settings = Settings(service_token=SecretStr(TEST_SECRET), client_origin=VALID_ORIGIN)
    test_app.dependency_overrides[get_settings] = lambda: settings

    @test_app.websocket("/ws/interview/{session_id}")
    async def _ws(websocket: WebSocket, session_id: str) -> None:
        await handle_interview_ws(
            websocket=websocket,
            session_id=session_id,
            settings=settings,
            registry=registry,
            stt_factory=lambda: stt,
            llm_chain=llm,
        )

    return test_app


def test_ws_llm_emits_reply_chunks_done_latency_and_logs_no_content(
    caplog: LogCaptureFixture,
) -> None:
    """STT utterance triggers streaming LLM reply_chunk, reply_done, latency, listening."""
    stt = _FakeSttSession()
    candidate_phrase = "Secret candidate webhook answer"
    llm = _FakeLlmChain(
        model="fake-groq-primary",
        tokens=[
            "EDGE_CASE|",
            "Wait, you parsed JSON first, ",
            "so how do you keep signatures valid?",
        ],
    )
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm))))
    token = mint_ws_token("sess-llm-ok", TEST_SECRET, 60)

    with (
        caplog.at_level(logging.DEBUG),
        client.websocket_connect(
            f"/ws/interview/sess-llm-ok?token={token}",
            headers={"origin": VALID_ORIGIN},
        ) as ws,
    ):
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_bytes(b"\x01\x02" * 320)
        ws.send_json({"type": "end_of_speech"})
        assert stt.finalized.wait(timeout=2.0)
        stt.emit(UtteranceComplete(text=candidate_phrase, source="finalize"))

        assert ws.receive_json() == {"type": "utterance", "text": candidate_phrase}
        assert ws.receive_json() == {"type": "status", "state": "thinking"}

        chunks: list[dict[str, Any]] = []
        reply_done: dict[str, Any] | None = None
        latency: dict[str, Any] | None = None
        while True:
            msg = cast(dict[str, Any], ws.receive_json())
            if msg["type"] == "reply_chunk":
                chunks.append(msg)
            elif msg["type"] == "reply_done":
                reply_done = msg
            elif msg["type"] == "latency":
                latency = msg
            elif msg["type"] == "status" and msg["state"] == "listening":
                break

        ws.send_json({"type": "end"})

    assert len(chunks) >= 1
    assert all(c["state"] == "EDGE_CASE" for c in chunks)
    assert reply_done == {"type": "reply_done", "model": "fake-groq-primary"}
    assert latency is not None
    assert isinstance(latency["stt_ms"], float)
    assert isinstance(latency["llm_ms"], float)
    assert isinstance(latency["llm_first_chunk_ms"], float)
    assert latency["llm_first_chunk_ms"] >= latency["llm_ms"]
    assert latency["total_ms"] is None
    assert llm.streams[0].closed_event.wait(timeout=2.0)
    assert llm.streams[0].closed is True

    for record in caplog.records:
        msg_text = record.getMessage()
        assert candidate_phrase not in msg_text
        assert "parsed JSON first" not in msg_text
        assert "signatures valid" not in msg_text
        assert TEST_SECRET not in msg_text


def test_ws_llm_unavailable_keeps_socket_open() -> None:
    """When all LLM models fail, server sends llm_unavailable and returns to listening."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(fail=True)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm))))
    token = mint_ws_token("sess-llm-down", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-llm-down?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="answer one", source="speech_final"))
        assert ws.receive_json() == {"type": "utterance", "text": "answer one"}
        assert ws.receive_json() == {"type": "status", "state": "thinking"}
        assert ws.receive_json() == {"type": "error", "code": "llm_unavailable"}
        assert ws.receive_json() == {"type": "status", "state": "listening"}

        # Socket stays open and accepts a second turn.
        stt.emit(UtteranceComplete(text="answer two", source="speech_final"))
        assert ws.receive_json() == {"type": "utterance", "text": "answer two"}
        assert ws.receive_json() == {"type": "status", "state": "thinking"}
        assert ws.receive_json() == {"type": "error", "code": "llm_unavailable"}
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end"})


def test_ws_llm_caps_history_at_six_entries() -> None:
    """Session history passed to LlmChain never exceeds 6 entries."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(tokens=["CLARIFY|Got it, can you clarify that exact step?"])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm))))
    token = mint_ws_token("sess-llm-hist", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-llm-hist?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        for turn in range(5):
            stt.emit(UtteranceComplete(text=f"turn {turn}", source="speech_final"))
            while True:
                msg = cast(dict[str, Any], ws.receive_json())
                if msg["type"] == "status" and msg["state"] == "listening":
                    break
        ws.send_json({"type": "end"})

    # Each call has 1 system + <=6 history + 1 current user message.
    assert len(llm.calls) == 5
    for call_msgs in llm.calls:
        assert len(call_msgs) <= 8
    assert len(llm.calls[-1]) == 8
