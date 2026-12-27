import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Self, cast

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import MonkeyPatch

from app.config import Settings, get_settings
from app.providers import ChatMessage
from app.voice.stt_stream import SttEvent, UtteranceComplete
from app.voice.tts_base import FlushBudget, TtsUnavailableError
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import SessionRegistry, handle_interview_ws

TEST_SECRET = "pipeline-test-secret"
VALID_ORIGIN = "http://localhost:5173"


class _FakeStt:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[SttEvent | None] = asyncio.Queue()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._queue.put_nowait(None)

    async def send_audio(self, pcm: bytes) -> None:
        return None

    async def finalize(self) -> None:
        return None

    def emit(self, event: SttEvent) -> None:
        self._queue.put_nowait(event)

    async def events(self) -> AsyncIterator[SttEvent]:
        while True:
            item = await self._queue.get()
            if item is None:
                break
            yield item


class _FakeLlmStream:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self.closed = False

    @property
    def model(self) -> str:
        return "fake-groq"

    async def chunks(self) -> AsyncIterator[str]:
        for tok in self._tokens:
            yield tok

    async def aclose(self) -> None:
        self.closed = True


class _FakeLlm:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    async def start_stream(self, messages: list[ChatMessage]) -> _FakeLlmStream:
        return _FakeLlmStream(self._tokens)


class _PipeliningFakeTts:
    """Fake TTS tracking send vs recv timing to prove pipelining and FIFO ordering."""

    def __init__(
        self,
        *,
        opener_frames: list[bytes] | None = None,
        question_frames: list[bytes] | None = None,
        chunk1_gate: asyncio.Event | None = None,
        fail_on_second_recv: bool = False,
        flush_budget: FlushBudget | None = None,
    ) -> None:
        self._opener_frames = opener_frames or [b"\x01\x01" * 16, b"\x02\x02" * 16]
        self._question_frames = question_frames or [b"\x03\x03" * 16, b"\x04\x04" * 16]
        self._chunk1_gate = chunk1_gate
        self._fail_on_second_recv = fail_on_second_recv
        self._flush_budget = flush_budget or FlushBudget()
        self._pending: asyncio.Queue[int] = asyncio.Queue()
        self.connected = False
        self.closed = False
        self.clear_calls = 0
        self.sent_texts: list[str] = []
        self.second_sent_while_first_active = False
        self._first_chunk_active = False
        self._first_chunk_done = False

    @property
    def connect_ms(self) -> float | None:
        return 5.0

    @property
    def sample_rate(self) -> int:
        return 16000

    @property
    def flush_budget(self) -> FlushBudget:
        return self._flush_budget

    @property
    def reconnect_count(self) -> int:
        return 0

    async def connect(self) -> None:
        self.connected = True

    async def send_speak(self, text: str) -> None:
        idx = len(self.sent_texts)
        self.sent_texts.append(text)
        self._flush_budget.record_flush()
        if idx == 1 and self._first_chunk_active and not self._first_chunk_done:
            self.second_sent_while_first_active = True
            if self._chunk1_gate is not None:
                self._chunk1_gate.set()
        self._pending.put_nowait(idx)

    async def recv_chunk(self) -> AsyncIterator[bytes]:
        idx = await self._pending.get()
        if idx == 0:
            self._first_chunk_active = True
            yield self._opener_frames[0]
            if self._chunk1_gate is not None:
                await asyncio.wait_for(self._chunk1_gate.wait(), timeout=2.0)
            for frame in self._opener_frames[1:]:
                yield frame
            self._first_chunk_done = True
            return
        if self._fail_on_second_recv:
            raise TtsUnavailableError("second chunk boom")
        for frame in self._question_frames:
            yield frame

    async def speak(self, text: str) -> AsyncIterator[bytes]:
        await self.send_speak(text)
        async for frame in self.recv_chunk():
            yield frame

    async def clear(self) -> None:
        self.clear_calls += 1
        while not self._pending.empty():
            self._pending.get_nowait()

    async def close(self) -> None:
        self.closed = True


def _make_app(
    stt: _FakeStt,
    llm: _FakeLlm,
    tts: _PipeliningFakeTts,
    *,
    dev_timing_debug: bool = False,
    tts_pipelining: bool = True,
) -> FastAPI:
    test_app = FastAPI()
    registry = SessionRegistry()
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        client_origin=VALID_ORIGIN,
        dev_timing_debug=dev_timing_debug,
        tts_pipelining=tts_pipelining,
    )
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
            tts_factory=lambda: tts,
        )

    return test_app


def _drain_turn(ws: Any) -> tuple[list[bytes], list[dict[str, Any]]]:
    audio_frames: list[bytes] = []
    messages: list[dict[str, Any]] = []
    while True:
        raw = ws.receive()
        if "bytes" in raw and raw["bytes"] is not None:
            audio_frames.append(raw["bytes"])
            continue
        msg = cast(dict[str, Any], json.loads(raw["text"]))
        messages.append(msg)
        if msg.get("type") == "status" and msg.get("state") == "listening":
            break
    return audio_frames, messages


def _fixed_so(_state: str, _hist: list[str]) -> str:
    return "So,"


def _fixed_okay(_state: str, _hist: list[str]) -> str:
    return "Okay."


def test_pipelined_send_before_opener_finishes_fifo_order_and_debug_on(
    monkeypatch: MonkeyPatch,
) -> None:
    """Chunk 2 flush is sent while chunk 1 streams; frames arrive in FIFO order with debug."""
    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_so)
    gate = asyncio.Event()
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|", "What breaks if parsing happens before verification?"])
    tts = _PipeliningFakeTts(chunk1_gate=gate)
    app = _make_app(stt, llm, tts, dev_timing_debug=True)
    client = cast(Any, TestClient(app))
    token = mint_ws_token("sess-pipe-1", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-pipe-1?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="raw body answer", source="finalize"))
        audio, msgs = _drain_turn(ws)
        ws.send_json({"type": "end"})

    assert tts.second_sent_while_first_active is True
    assert audio == [
        b"\x01\x01" * 16,
        b"\x02\x02" * 16,
        b"\x03\x03" * 16,
        b"\x04\x04" * 16,
    ]
    # Caption lowercased after comma opener; TTS kept original text.
    q_cap = [
        m["text"] for m in msgs if m.get("type") == "reply_chunk" and m.get("kind") != "opener"
    ]
    assert q_cap[0].startswith("what breaks")
    assert tts.sent_texts[1].startswith("What breaks")

    lq = next(m for m in msgs if m.get("type") == "latency_question")
    assert "debug" in lq
    for key in ("chunk_ready", "sent_to_tts", "tts_first_byte", "tts_done"):
        assert key in lq["debug"]["opener"]
        assert key in lq["debug"]["question"]
    assert lq["debug"]["opener"]["tts_done"] is not None


def test_debug_object_absent_when_flag_false(monkeypatch: MonkeyPatch) -> None:
    """latency_question omits debug when DEV_TIMING_DEBUG is false."""
    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_okay)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|", "How do you validate the raw body signature?"])
    tts = _PipeliningFakeTts()
    app = _make_app(stt, llm, tts, dev_timing_debug=False)
    client = cast(Any, TestClient(app))
    token = mint_ws_token("sess-pipe-off", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-pipe-off?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="raw body answer", source="finalize"))
        _audio, msgs = _drain_turn(ws)
        ws.send_json({"type": "end"})

    lq = next(m for m in msgs if m.get("type") == "latency_question")
    assert "debug" not in lq


def test_barge_in_clears_both_pending_pipelined_chunks(monkeypatch: MonkeyPatch) -> None:
    """barge_in while opener and question are pending clears TTS queue and ends turn."""
    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_so)
    hold_gate = asyncio.Event()
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|", "What breaks if parsing happens first?"])
    tts = _PipeliningFakeTts(chunk1_gate=hold_gate)
    app = _make_app(stt, llm, tts)
    client = cast(Any, TestClient(app))
    token = mint_ws_token("sess-pipe-barge", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-pipe-barge?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="some answer", source="finalize"))

        # Wait until the first binary frame (opener) arrives, then barge in.
        while True:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                break
        ws.send_json({"type": "barge_in"})
        _rest_audio, rest_msgs = _drain_turn(ws)
        ws.send_json({"type": "end"})

    assert tts.clear_calls == 1
    assert any(m.get("type") == "audio_end" for m in rest_msgs)


def test_tts_failure_on_second_chunk_emits_error_and_keeps_socket_open(
    monkeypatch: MonkeyPatch,
) -> None:
    """Failure on chunk 2 preserves opener audio and captions, emits tts_unavailable."""
    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_okay)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|", "What breaks if the secret is missing?"])
    tts = _PipeliningFakeTts(fail_on_second_recv=True)
    app = _make_app(stt, llm, tts)
    client = cast(Any, TestClient(app))
    token = mint_ws_token("sess-pipe-fail2", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-pipe-fail2?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="secret answer", source="finalize"))
        audio, msgs = _drain_turn(ws)
        ws.send_json({"type": "end"})

    assert audio == [b"\x01\x01" * 16, b"\x02\x02" * 16]
    assert {"type": "error", "code": "tts_unavailable"} in msgs
    assert any(m.get("type") == "reply_chunk" and m.get("kind") != "opener" for m in msgs)


def test_pipelining_still_respects_flush_budget(monkeypatch: MonkeyPatch) -> None:
    """When FlushBudget is exhausted, question chunks buffer into a single flush."""
    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_okay)
    budget = FlushBudget(limit=1)
    budget.record_flush()  # already exhausted!
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|", "First question? ", "Second follow-up question?"])
    tts = _PipeliningFakeTts(flush_budget=budget)
    app = _make_app(stt, llm, tts)
    client = cast(Any, TestClient(app))
    token = mint_ws_token("sess-pipe-budget", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-pipe-budget?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="answer", source="finalize"))
        _audio, _msgs = _drain_turn(ws)
        ws.send_json({"type": "end"})

    # Opener + merged question chunk (2 total sends, NOT 3).
    assert len(tts.sent_texts) == 2
    assert "First question?" in tts.sent_texts[1]
    assert "Second follow-up question?" in tts.sent_texts[1]


def test_sequential_mode_waits_for_opener_before_sending_question(
    monkeypatch: MonkeyPatch,
) -> None:
    """When TTS_PIPELINING=false, chunk 2 is sent only after chunk 1 completes."""
    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_so)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|", "What breaks if parsing happens before verification?"])
    tts = _PipeliningFakeTts()
    app = _make_app(stt, llm, tts, tts_pipelining=False)
    client = cast(Any, TestClient(app))
    token = mint_ws_token("sess-seq-mode", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-seq-mode?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="raw body answer", source="finalize"))
        audio, _msgs = _drain_turn(ws)
        ws.send_json({"type": "end"})

    assert tts.second_sent_while_first_active is False
    assert len(audio) == 4


def test_interleaved_pipelined_chunks_align_odd_frames_and_report_counters(
    monkeypatch: MonkeyPatch,
) -> None:
    """Odd provider frames stay aligned, never mix across chunks, and counters are reported."""
    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed_so)
    gate = asyncio.Event()
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|", "How does verification stay safe against tampering?"])
    tts = _PipeliningFakeTts(
        opener_frames=[b"\x10\x11\x12", b"\x13\x14\x15"],
        question_frames=[b"\x20\x21\x22", b"\x23"],
        chunk1_gate=gate,
    )
    app = _make_app(stt, llm, tts, dev_timing_debug=True, tts_pipelining=True)
    client = cast(Any, TestClient(app))
    token = mint_ws_token("sess-interleave", TEST_SECRET, 60)

    events: list[str] = []
    audio_frames: list[bytes] = []
    msgs: list[dict[str, Any]] = []
    with client.websocket_connect(
        f"/ws/interview/sess-interleave?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        ws.send_json({"type": "end_of_speech"})
        stt.emit(UtteranceComplete(text="raw body answer", source="finalize"))
        while True:
            raw = ws.receive()
            if "bytes" in raw and raw["bytes"] is not None:
                audio_frames.append(raw["bytes"])
                events.append("binary")
                continue
            msg = cast(dict[str, Any], json.loads(raw["text"]))
            msgs.append(msg)
            events.append(str(msg["type"]))
            if msg.get("type") == "status" and msg.get("state") == "listening":
                break
        ws.send_json({"type": "end"})

    assert tts.second_sent_while_first_active is True
    # Every binary frame forwarded to client is even-length and preserves exact sample bytes.
    assert all(len(frame) % 2 == 0 for frame in audio_frames)
    assert b"".join(audio_frames) == b"\x10\x11\x12\x13\x14\x15\x20\x21\x22\x23"
    # audio_start precedes all binary frames; audio_end follows all binary frames.
    first_bin = events.index("binary")
    last_bin = len(events) - 1 - events[::-1].index("binary")
    assert events.index("audio_start") < first_bin
    assert events.index("audio_end") > last_bin

    lq = next(m for m in msgs if m.get("type") == "latency_question")
    counters = lq["debug"]["counters"]
    assert counters["odd_frames_from_provider"] >= 2
    assert counters["frames_forwarded"] > 0
    assert counters["fallback_switches"] == 0
    assert counters["tts_reconnects"] == 0
