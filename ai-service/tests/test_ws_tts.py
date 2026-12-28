import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import AbstractContextManager
from typing import Any, Protocol, Self, cast

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture, MonkeyPatch
from starlette.testclient import WebSocketTestSession

from app.config import Settings, get_settings
from app.providers import ChatMessage
from app.voice.llm_client import LlmUnavailableError
from app.voice.openers import BLIND_SAFE_OPENERS
from app.voice.stt_stream import SttEvent, UtteranceComplete
from app.voice.tts_stream import FlushBudget, TtsUnavailableError
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import (
    LLM_UNAVAILABLE_SPEECH,
    LlmStreamProtocol,
    SessionRegistry,
    handle_interview_ws,
)

TEST_SECRET = "ws-tts-test-secret"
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

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._queue.put_nowait(None)

    async def send_audio(self, pcm: bytes) -> None:
        _ = pcm

    async def finalize(self) -> None:
        pass

    def emit(self, event: SttEvent) -> None:
        self._queue.put_nowait(event)

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            yield item


class _FakeLlmStream:
    def __init__(
        self,
        model: str,
        tokens: list[str],
        *,
        gate: asyncio.Event | None = None,
        delay_after_first_s: float = 0.0,
    ) -> None:
        self._model = model
        self._tokens = tokens
        self._gate = gate
        self._delay_after_first_s = delay_after_first_s
        self.closed = False

    @property
    def model(self) -> str:
        return self._model

    async def chunks(self) -> AsyncIterator[str]:
        for idx, tok in enumerate(self._tokens):
            if self.closed:
                return
            if idx == 1 and self._gate is not None:
                await self._gate.wait()
            if idx >= 1 and self._delay_after_first_s > 0:
                await asyncio.sleep(self._delay_after_first_s)
            yield tok

    async def aclose(self) -> None:
        self.closed = True


class _FakeLlmChain:
    def __init__(
        self,
        tokens: list[str] | None = None,
        *,
        model: str = "fake-groq-model",
        start_gate: asyncio.Event | None = None,
        chunk_gate: asyncio.Event | None = None,
        delay_after_first_s: float = 0.0,
        fail: bool = False,
    ) -> None:
        self._tokens = tokens or []
        self._model = model
        self._start_gate = start_gate
        self._chunk_gate = chunk_gate
        self._delay_after_first_s = delay_after_first_s
        self._fail = fail
        self.streams: list[_FakeLlmStream] = []
        self.calls: list[list[ChatMessage]] = []

    async def start_stream(self, messages: list[ChatMessage]) -> LlmStreamProtocol:
        self.calls.append(messages)
        if self._start_gate is not None:
            await self._start_gate.wait()
        if self._fail:
            raise LlmUnavailableError("all models down")
        stream = _FakeLlmStream(
            self._model,
            self._tokens,
            gate=self._chunk_gate,
            delay_after_first_s=self._delay_after_first_s,
        )
        self.streams.append(stream)
        return stream


class _FakeTtsSession:
    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        frames: list[bytes] | None = None,
        fail_speak: bool = False,
        flush_budget: FlushBudget | None = None,
        per_frame_delay_s: float = 0.0,
        on_speak_release: asyncio.Event | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._frames = frames if frames is not None else [b"\x01\x02" * 160, b"\x03\x04" * 160]
        self._fail_speak = fail_speak
        self._flush_budget = flush_budget or FlushBudget()
        self._per_frame_delay_s = per_frame_delay_s
        self._on_speak_release = on_speak_release
        self.connected = False
        self.closed = False
        self.clear_calls = 0
        self.spoken_texts: list[str] = []

    @property
    def connect_ms(self) -> float | None:
        return 12.5 if self.connected else None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def flush_budget(self) -> FlushBudget:
        return self._flush_budget

    @property
    def reconnect_count(self) -> int:
        return 0

    async def connect(self) -> None:
        self.connected = True

    async def send_speak(self, text: str) -> None:
        self.spoken_texts.append(text)
        if self._on_speak_release is not None:
            self._on_speak_release.set()
        self._flush_budget.record_flush()
        if self._fail_speak:
            raise TtsUnavailableError("tts down")

    async def recv_chunk(self) -> AsyncIterator[bytes]:
        for frame in self._frames:
            if self._per_frame_delay_s > 0:
                await asyncio.sleep(self._per_frame_delay_s)
            yield frame

    async def speak(self, text: str) -> AsyncIterator[bytes]:
        await self.send_speak(text)
        async for frame in self.recv_chunk():
            yield frame

    async def clear(self) -> None:
        self.clear_calls += 1

    async def close(self) -> None:
        self.closed = True


def _make_app(
    stt: _FakeSttSession,
    llm: _FakeLlmChain,
    tts: _FakeTtsSession | None,
    *,
    sample_rate: int = 16000,
) -> FastAPI:
    test_app = FastAPI()
    registry = SessionRegistry()
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        tts_sample_rate=sample_rate,
    )
    test_app.dependency_overrides[get_settings] = lambda: settings

    tts_factory = None
    if tts is not None:
        tts_ref = tts

        def _make_tts() -> _FakeTtsSession:
            return tts_ref

        tts_factory = _make_tts

    @test_app.websocket("/ws/interview/{session_id}")
    async def _ws(websocket: WebSocket, session_id: str) -> None:
        await handle_interview_ws(
            websocket=websocket,
            session_id=session_id,
            settings=settings,
            registry=registry,
            stt_factory=lambda: stt,
            llm_chain=llm,
            tts_factory=tts_factory,
        )

    return test_app


def test_ws_opener_sent_before_llm_first_token_and_latency_order(
    caplog: LogCaptureFixture,
    monkeypatch: MonkeyPatch,
) -> None:
    """Opener speaks before LLM finishes starting; both latency messages arrive in order."""
    def _fixed_opener(_state: str, _hist: list[str]) -> str:
        return "Okay."

    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_opener)
    import threading

    eos_marked = threading.Event()
    opener_sent = asyncio.Event()
    stt = _FakeSttSession()
    orig_finalize = stt.finalize

    async def _wrapped_finalize() -> None:
        await orig_finalize()
        eos_marked.set()

    monkeypatch.setattr(stt, "finalize", _wrapped_finalize)
    llm = _FakeLlmChain(
        tokens=[
            "CLARIFY|",
            "How does express.json() affect verifyWebhookSignature before parsing?",
        ],
        start_gate=opener_sent,
    )
    tts = _FakeTtsSession(
        sample_rate=24000,
        frames=[b"\x10\x20" * 160],
        on_speak_release=opener_sent,
    )
    app = _make_app(stt, llm, tts, sample_rate=24000)
    client = cast(_WsTestClient, cast(object, TestClient(app)))
    token = mint_ws_token("sess-opener-first", TEST_SECRET, 60)

    events: list[str] = []
    captions: list[dict[str, Any]] = []
    audio_start: dict[str, Any] | None = None
    latency: dict[str, Any] | None = None
    latency_q: dict[str, Any] | None = None

    with (
        caplog.at_level(logging.DEBUG),
        client.websocket_connect(
            f"/ws/interview/sess-opener-first?token={token}",
            headers={"origin": VALID_ORIGIN},
        ) as ws,
    ):
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        assert eos_marked.wait(timeout=2.0), "end_of_speech was not processed before emit"
        stt.emit(UtteranceComplete(text="secret candidate text", source="finalize"))

        while True:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                events.append("binary")
                continue
            msg = cast(dict[str, Any], json.loads(raw["text"]))
            msg_type = str(msg["type"])
            if msg_type == "reply_chunk":
                captions.append(msg)
                events.append("reply_chunk")
            elif msg_type == "audio_start":
                audio_start = msg
                events.append("audio_start")
            elif msg_type == "latency":
                latency = msg
                events.append("latency")
            elif msg_type == "latency_question":
                latency_q = msg
                events.append("latency_question")
            elif msg_type == "status":
                events.append(f"status:{msg['state']}")
                if msg["state"] == "listening":
                    break
            else:
                events.append(msg_type)
        ws.send_json({"type": "end"})

    # Opener was spoken before LLM start_stream was allowed to proceed.
    assert opener_sent.is_set() is True
    assert audio_start == {
        "type": "audio_start",
        "encoding": "linear16",
        "sample_rate": 24000,
        "channels": 1,
    }
    assert events.index("audio_start") < events.index("status:speaking") < events.index("binary")
    assert events.index("binary") < events.index("latency")
    assert events.index("latency") < events.index("latency_question")
    assert events.index("latency_question") < events.index("audio_end") < len(events) - 1

    # Question caption keeps identifiers; TTS receives speakable expansion.
    q_captions = [str(c["text"]) for c in captions if c.get("kind") != "opener"]
    assert "express.json()" in " ".join(q_captions)
    assert "verifyWebhookSignature" in " ".join(q_captions)
    assert any("express dot json" in t for t in tts.spoken_texts)
    assert any("verify webhook signature" in t for t in tts.spoken_texts)

    # Opener (if non-empty) was tagged kind=opener and comes from blind-safe pool.
    opener_caps = [c for c in captions if c.get("kind") == "opener"]
    if opener_caps:
        assert opener_caps[0]["text"] in BLIND_SAFE_OPENERS

    assert latency is not None
    assert "opener_ms" in latency
    assert "first_question_audio_ms" in latency
    assert isinstance(latency["total_ms"], float)
    assert latency_q is not None
    assert isinstance(latency_q["first_question_audio_ms"], float)
    assert tts.closed is True

    for record in caplog.records:
        msg_text = record.getMessage()
        assert "secret candidate text" not in msg_text
        assert "express.json" not in msg_text
        assert "verifyWebhookSignature" not in msg_text
        assert TEST_SECRET not in msg_text


def test_ws_all_llm_fail_speaks_fixed_line_and_emits_llm_unavailable() -> None:
    """When all LLM entries fail after opener, speak fixed line and emit llm_unavailable."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(fail=True)
    tts = _FakeTtsSession(frames=[b"\x01\x02" * 80])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-llm-fail-tts", TEST_SECRET, 60)

    seen_errors: list[str] = []
    with client.websocket_connect(
        f"/ws/interview/sess-llm-fail-tts?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="answer", source="finalize"))

        while True:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                continue
            msg = cast(dict[str, Any], json.loads(raw["text"]))
            if msg["type"] == "error":
                seen_errors.append(str(msg["code"]))
            elif msg["type"] == "status" and msg["state"] == "listening":
                break
        ws.send_json({"type": "end"})

    assert LLM_UNAVAILABLE_SPEECH in tts.spoken_texts
    assert seen_errors == ["llm_unavailable"]


def test_ws_barge_in_during_opener_cancels_llm_and_clears_tts() -> None:
    """barge_in while opener is playing cancels the pending LLM call and clears TTS."""
    never_release = asyncio.Event()
    stt = _FakeSttSession()
    llm = _FakeLlmChain(
        tokens=["CLARIFY|Should never finish speaking."],
        start_gate=never_release,
    )
    tts = _FakeTtsSession(frames=[b"\x05\x06" * 80] * 10, per_frame_delay_s=0.05)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-barge-opener", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-barge-opener?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        # Force an opener turn; wait for first message after utterance (audio or thinking).
        stt.emit(UtteranceComplete(text="answer", source="finalize"))
        assert ws.receive_json() == {"type": "utterance", "text": "answer"}
        assert ws.receive_json() == {"type": "status", "state": "thinking"}

        ws.send_json({"type": "barge_in"})
        saw_audio_end = False
        while True:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                continue
            msg = cast(dict[str, Any], json.loads(raw["text"]))
            if msg["type"] == "audio_end":
                saw_audio_end = True
            elif msg["type"] == "status" and msg["state"] == "listening":
                break
        assert saw_audio_end is True
        assert tts.clear_calls == 1
        assert llm.streams == []
        ws.send_json({"type": "end"})


def test_ws_tts_failure_keeps_captions_and_socket_open() -> None:
    """When TTS fails, server emits tts_unavailable, still sends reply_chunk, stays listening."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(
        tokens=[
            "CLARIFY|What happens first when the webhook arrives? ",
            "Why does that matter?",
        ]
    )
    tts = _FakeTtsSession(fail_speak=True)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-tts-fail", TEST_SECRET, 60)

    seen_errors: list[str] = []
    seen_q_chunks: list[str] = []

    with client.websocket_connect(
        f"/ws/interview/sess-tts-fail?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="answer", source="finalize"))

        while True:
            msg = cast(dict[str, Any], ws.receive_json())
            if msg["type"] == "error":
                seen_errors.append(str(msg["code"]))
            elif msg["type"] == "reply_chunk" and msg.get("kind") != "opener":
                seen_q_chunks.append(str(msg["text"]))
            elif msg["type"] == "status" and msg["state"] == "listening":
                break
        ws.send_json({"type": "end"})

    assert "tts_unavailable" in seen_errors
    assert len(seen_q_chunks) >= 2


def test_ws_without_tts_preserves_t2_3_behavior() -> None:
    """When TTS is unconfigured, no audio_start, audio_end, or binary frames are emitted."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(tokens=["CLARIFY|How does verifyWebhookSignature validate signatures?"])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, None))))
    token = mint_ws_token("sess-no-tts", TEST_SECRET, 60)

    seen_types: list[str] = []
    with client.websocket_connect(
        f"/ws/interview/sess-no-tts?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="answer", source="finalize"))

        while True:
            raw = ws.receive()
            assert raw.get("bytes") is None
            msg = cast(dict[str, Any], json.loads(raw["text"]))
            seen_types.append(str(msg["type"]))
            if msg["type"] == "status" and msg["state"] == "listening":
                break
        ws.send_json({"type": "end"})

    assert "audio_start" not in seen_types
    assert "audio_end" not in seen_types
    assert "latency_question" not in seen_types
    assert "reply_chunk" in seen_types
    assert "reply_done" in seen_types
    assert "latency" in seen_types
