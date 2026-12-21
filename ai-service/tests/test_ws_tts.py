import asyncio
import logging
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
from app.voice.stt_stream import SttEvent, UtteranceComplete
from app.voice.tts_stream import FlushBudget, TtsUnavailableError
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import LlmStreamProtocol, SessionRegistry, handle_interview_ws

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
        tokens: list[str],
        *,
        model: str = "fake-groq-model",
        gate: asyncio.Event | None = None,
        delay_after_first_s: float = 0.0,
    ) -> None:
        self._tokens = tokens
        self._model = model
        self._gate = gate
        self._delay_after_first_s = delay_after_first_s
        self.streams: list[_FakeLlmStream] = []

    async def start_stream(self, messages: list[ChatMessage]) -> LlmStreamProtocol:
        _ = messages
        stream = _FakeLlmStream(
            self._model,
            self._tokens,
            gate=self._gate,
            delay_after_first_s=self._delay_after_first_s,
        )
        self.streams.append(stream)
        return stream


class _FakeTtsSession:
    def __init__(
        self,
        *,
        frames: list[bytes] | None = None,
        fail_speak: bool = False,
        flush_budget: FlushBudget | None = None,
        per_frame_delay_s: float = 0.0,
        on_speak_release: asyncio.Event | None = None,
    ) -> None:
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
    def flush_budget(self) -> FlushBudget:
        return self._flush_budget

    async def connect(self) -> None:
        self.connected = True

    async def speak(self, text: str) -> AsyncIterator[bytes]:
        self.spoken_texts.append(text)
        if self._on_speak_release is not None:
            self._on_speak_release.set()
        self._flush_budget.record_flush()
        if self._fail_speak:
            raise TtsUnavailableError("tts down")
        for frame in self._frames:
            if self._per_frame_delay_s > 0:
                await asyncio.sleep(self._per_frame_delay_s)
            yield frame

    async def clear(self) -> None:
        self.clear_calls += 1

    async def close(self) -> None:
        self.closed = True


def _make_app(
    stt: _FakeSttSession,
    llm: _FakeLlmChain,
    tts: _FakeTtsSession | None,
) -> FastAPI:
    test_app = FastAPI()
    registry = SessionRegistry()
    settings = Settings(service_token=SecretStr(TEST_SECRET), client_origin=VALID_ORIGIN)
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


def test_ws_tts_message_order_caption_vs_speakable_and_no_logs(
    caplog: LogCaptureFixture,
) -> None:
    """Order is reply_chunk -> audio_start -> speaking -> pcm1 -> latency -> ... -> audio_end."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(
        tokens=[
            "CLARIFY|",
            "How does express.json() affect verifyWebhookSignature before parsing? ",
        ]
    )
    tts = _FakeTtsSession(frames=[b"\x10\x20" * 160, b"\x30\x40" * 160])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-tts-order", TEST_SECRET, 60)

    events: list[str] = []
    captions: list[str] = []
    latency_payload: dict[str, Any] | None = None

    with (
        caplog.at_level(logging.DEBUG),
        client.websocket_connect(
            f"/ws/interview/sess-tts-order?token={token}",
            headers={"origin": VALID_ORIGIN},
        ) as ws,
    ):
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="secret candidate text", source="finalize"))

        while True:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                events.append("binary")
                continue
            import json

            msg = cast(dict[str, Any], json.loads(raw["text"]))
            msg_type = str(msg["type"])
            if msg_type == "reply_chunk":
                captions.append(str(msg["text"]))
                events.append("reply_chunk")
            elif msg_type == "status":
                events.append(f"status:{msg['state']}")
                if msg["state"] == "listening":
                    break
            elif msg_type == "latency":
                latency_payload = msg
                events.append("latency")
            else:
                events.append(msg_type)

        ws.send_json({"type": "end"})

    # Verify ordering invariants.
    idx_chunk = events.index("reply_chunk")
    idx_audio_start = events.index("audio_start")
    idx_speaking = events.index("status:speaking")
    idx_first_bin = events.index("binary")
    idx_latency = events.index("latency")
    idx_audio_end = events.index("audio_end")
    idx_listening = len(events) - 1

    assert idx_chunk < idx_audio_start < idx_speaking < idx_first_bin < idx_latency
    assert idx_latency < idx_audio_end < idx_listening
    assert events.count("binary") == 2

    # Captions preserve identifiers; TTS receives speakable expansion.
    full_caption = " ".join(captions)
    assert "express.json()" in full_caption
    assert "verifyWebhookSignature" in full_caption
    assert any("express dot json" in t for t in tts.spoken_texts)
    assert any("verify webhook signature" in t for t in tts.spoken_texts)

    assert latency_payload is not None
    assert isinstance(latency_payload["stt_ms"], float)
    assert isinstance(latency_payload["llm_ms"], float)
    assert isinstance(latency_payload["llm_first_chunk_ms"], float)
    assert isinstance(latency_payload["tts_ms"], float)
    assert isinstance(latency_payload["total_ms"], float)
    assert tts.closed is True

    for record in caplog.records:
        msg_text = record.getMessage()
        assert "secret candidate text" not in msg_text
        assert "express.json" not in msg_text
        assert "verifyWebhookSignature" not in msg_text
        assert TEST_SECRET not in msg_text


def test_ws_tts_starts_before_llm_stream_finishes() -> None:
    """Chunk 1 is sent to TTS while the LLM stream is still blocked before chunk 2."""
    gate = asyncio.Event()
    stt = _FakeSttSession()
    llm = _FakeLlmChain(
        tokens=[
            "CLARIFY|Okay, what happens first when the webhook arrives, ",
            "and how do you check it?",
        ],
        gate=gate,
    )
    tts = _FakeTtsSession(on_speak_release=gate, frames=[b"\x01\x02" * 80])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-tts-stream", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-tts-stream?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="test", source="finalize"))

        saw_audio_end = False
        while not saw_audio_end:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                continue
            import json

            msg = cast(dict[str, Any], json.loads(raw["text"]))
            if msg["type"] == "audio_end":
                saw_audio_end = True
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end"})

    assert gate.is_set() is True
    assert len(tts.spoken_texts) >= 2


def test_ws_tts_flush_budget_buffers_turn_into_single_speak() -> None:
    """When FlushBudget is at/over threshold, chunks buffer into one TTS speak call."""
    budget = FlushBudget(limit=16, window_seconds=60.0)
    for _ in range(16):
        budget.record_flush()

    stt = _FakeSttSession()
    llm = _FakeLlmChain(
        tokens=[
            "CLARIFY|First chunk has enough words to emit right away, ",
            "and second sentence finishes the turn?",
        ]
    )
    tts = _FakeTtsSession(flush_budget=budget, frames=[b"\x01\x02" * 40])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-tts-budget", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-tts-budget?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="test", source="finalize"))
        while True:
            raw = ws.receive()
            if "text" in raw and raw["text"] is not None:
                import json

                msg = cast(dict[str, Any], json.loads(raw["text"]))
                if msg["type"] == "status" and msg["state"] == "listening":
                    break
        ws.send_json({"type": "end"})

    assert len(tts.spoken_texts) == 1
    assert "First chunk" in tts.spoken_texts[0]
    assert "second sentence" in tts.spoken_texts[0]


def test_ws_barge_in_idle_and_mid_audio() -> None:
    """barge_in is safe when idle and cancels LLM + clears TTS mid-audio."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(
        tokens=[
            "CLARIFY|First sentence has enough words to trigger audio right away. ",
            "Second sentence should be cancelled on barge in.",
        ],
        delay_after_first_s=0.3,
    )
    tts = _FakeTtsSession(frames=[b"\x05\x06" * 80] * 10, per_frame_delay_s=0.05)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-barge", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-barge?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}

        # Idle barge_in is safe.
        ws.send_json({"type": "barge_in"})
        assert ws.receive_json() == {"type": "audio_end"}
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        assert tts.clear_calls == 1

        # Mid-audio barge_in cancels turn and clears TTS.
        stt.emit(UtteranceComplete(text="answer", source="finalize"))
        saw_first_audio = False
        while not saw_first_audio:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                saw_first_audio = True
        ws.send_json({"type": "barge_in"})

        saw_end = False
        while True:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                continue
            import json

            msg = cast(dict[str, Any], json.loads(raw["text"]))
            if msg["type"] == "audio_end":
                saw_end = True
            elif msg["type"] == "status" and msg["state"] == "listening":
                break
        assert saw_end is True
        assert tts.clear_calls == 2
        assert llm.streams[0].closed is True
        ws.send_json({"type": "end"})


def test_ws_tts_failure_keeps_captions_and_socket_open() -> None:
    """When TTS fails, server emits tts_unavailable, still sends reply_chunk, stays listening."""
    stt = _FakeSttSession()
    llm = _FakeLlmChain(
        tokens=[
            "CLARIFY|What happens first when the webhook arrives, ",
            "and why does that matter?",
        ]
    )
    tts = _FakeTtsSession(fail_speak=True)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, tts))))
    token = mint_ws_token("sess-tts-fail", TEST_SECRET, 60)

    seen_errors: list[str] = []
    seen_chunks: list[str] = []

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
            elif msg["type"] == "reply_chunk":
                seen_chunks.append(str(msg["text"]))
            elif msg["type"] == "status" and msg["state"] == "listening":
                break
        ws.send_json({"type": "end"})

    assert "tts_unavailable" in seen_errors
    assert len(seen_chunks) >= 2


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
            import json

            msg = cast(dict[str, Any], json.loads(raw["text"]))
            seen_types.append(str(msg["type"]))
            if msg["type"] == "status" and msg["state"] == "listening":
                break
        ws.send_json({"type": "end"})

    assert "audio_start" not in seen_types
    assert "audio_end" not in seen_types
    assert "reply_chunk" in seen_types
    assert "reply_done" in seen_types
    assert "latency" in seen_types
