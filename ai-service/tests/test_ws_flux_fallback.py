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
from app.voice.stt_stream import SttEvent, UtteranceComplete
from app.voice.tts_base import FlushBudget, TtsSession, TtsUnavailableError
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import LlmStreamProtocol, SessionRegistry, handle_interview_ws

TEST_SECRET = "ws-flux-test-secret"
VALID_ORIGIN = "http://localhost:5173"


class _WsTestClient(Protocol):
    def websocket_connect(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> AbstractContextManager[WebSocketTestSession]: ...


class _FakeStt:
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
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens
        self.closed = False

    @property
    def model(self) -> str:
        return "fake-llm"

    async def chunks(self) -> AsyncIterator[str]:
        for tok in self._tokens:
            if self.closed:
                return
            yield tok

    async def aclose(self) -> None:
        self.closed = True


class _FakeLlm:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    async def start_stream(self, messages: list[ChatMessage]) -> LlmStreamProtocol:
        _ = messages
        return _FakeLlmStream(self._tokens)


class _FakeTts:
    def __init__(
        self,
        name: str,
        *,
        fail_connect: bool = False,
        fail_before_audio: bool = False,
        fail_mid_chunk: bool = False,
        delay_before_audio_s: float = 0.0,
        frames: list[bytes] | None = None,
    ) -> None:
        self.name = name
        self._fail_connect = fail_connect
        self._fail_before_audio = fail_before_audio
        self._fail_mid_chunk = fail_mid_chunk
        self._delay_before_audio_s = delay_before_audio_s
        self._frames = frames if frames is not None else [b"\x01\x02" * 80, b"\x03\x04" * 80]
        self._flush_budget = FlushBudget()
        self.connected = False
        self.closed = False
        self.clear_calls = 0
        self.spoken_texts: list[str] = []

    @property
    def connect_ms(self) -> float | None:
        return 10.0 if self.connected else None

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
        if self._fail_connect:
            raise TtsUnavailableError(f"{self.name} connect failed")
        self.connected = True

    async def send_speak(self, text: str) -> None:
        self.spoken_texts.append(text)
        self._flush_budget.record_flush()

    async def recv_chunk(self) -> AsyncIterator[bytes]:
        if self._delay_before_audio_s > 0:
            await asyncio.sleep(self._delay_before_audio_s)
        if self._fail_before_audio:
            raise TtsUnavailableError(f"{self.name} fatal error")
        yield self._frames[0]
        if self._fail_mid_chunk:
            raise TtsUnavailableError(f"{self.name} mid-chunk error")
        for frame in self._frames[1:]:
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
    stt: _FakeStt,
    llm: _FakeLlm,
    primary: TtsSession,
    fallback: TtsSession | None,
    *,
    timeout_s: float = 2.0,
) -> FastAPI:
    test_app = FastAPI()
    registry = SessionRegistry()
    settings = Settings(service_token=SecretStr(TEST_SECRET), client_origin=VALID_ORIGIN)
    test_app.dependency_overrides[get_settings] = lambda: settings

    fb_factory = None
    if fallback is not None:
        fb_ref = fallback

        def _make_fb() -> TtsSession:
            return fb_ref

        fb_factory = _make_fb

    @test_app.websocket("/ws/interview/{session_id}")
    async def _ws(websocket: WebSocket, session_id: str) -> None:
        await handle_interview_ws(
            websocket=websocket,
            session_id=session_id,
            settings=settings,
            registry=registry,
            stt_factory=lambda: stt,
            llm_chain=llm,
            tts_factory=lambda: primary,
            tts_fallback_factory=fb_factory,
            tts_first_audio_timeout_s=timeout_s,
        )

    return test_app


def _drain_turn(ws: WebSocketTestSession) -> tuple[list[dict[str, Any]], int]:
    msgs: list[dict[str, Any]] = []
    bin_count = 0
    while True:
        raw = ws.receive()
        if "bytes" in raw and raw["bytes"] is not None:
            bin_count += 1
            continue
        msg = cast(dict[str, Any], json.loads(raw["text"]))
        msgs.append(msg)
        if msg["type"] == "status" and msg["state"] == "listening":
            return msgs, bin_count


def test_flux_fallback_on_connect_failure(monkeypatch: MonkeyPatch) -> None:
    """Connect failure on Flux switches to Aura on start and emits warning once."""
    def _fixed(_state: str, _hist: list[str]) -> str:
        return "Okay."

    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|Why keep the raw body intact?"])
    flux = _FakeTts("flux", fail_connect=True)
    aura = _FakeTts("aura")
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, flux, aura))))
    token = mint_ws_token("sess-fb-conn", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-fb-conn?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "warning", "code": "tts_fallback"}
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="ans", source="finalize"))
        msgs, bin_count = _drain_turn(ws)
        ws.send_json({"type": "end"})

    assert bin_count >= 2
    assert any(m["type"] == "latency_question" for m in msgs)
    assert aura.connected is True
    assert aura.closed is True
    assert len(aura.spoken_texts) == 2


def test_flux_fallback_on_fatal_error_before_audio(monkeypatch: MonkeyPatch) -> None:
    """Fatal error before audio switches to Aura, retries chunk, and emits warning once."""
    def _fixed(_state: str, _hist: list[str]) -> str:
        return "Okay."

    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|Why keep the raw body intact?"])
    flux = _FakeTts("flux", fail_before_audio=True)
    aura = _FakeTts("aura")
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, flux, aura))))
    token = mint_ws_token("sess-fb-err", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-fb-err?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="ans", source="finalize"))
        msgs, bin_count = _drain_turn(ws)
        ws.send_json({"type": "end"})

    warnings = [m for m in msgs if m["type"] == "warning" and m["code"] == "tts_fallback"]
    assert len(warnings) == 1
    assert bin_count == 4
    assert flux.closed is True
    assert aura.spoken_texts == ["Okay.", "Why keep the raw body intact?"]


def test_flux_fallback_on_first_audio_silence_timeout(monkeypatch: MonkeyPatch) -> None:
    """No audio within timeout switches to Aura, emits warning once, and continues."""
    def _fixed(_state: str, _hist: list[str]) -> str:
        return "Okay."

    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|Why keep the raw body intact?"])
    flux = _FakeTts("flux", delay_before_audio_s=0.3)
    aura = _FakeTts("aura")
    client = cast(
        _WsTestClient,
        cast(object, TestClient(_make_app(stt, llm, flux, aura, timeout_s=0.05))),
    )
    token = mint_ws_token("sess-fb-timeout", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-fb-timeout?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="ans", source="finalize"))
        msgs, bin_count = _drain_turn(ws)
        ws.send_json({"type": "end"})

    warnings = [m for m in msgs if m["type"] == "warning" and m["code"] == "tts_fallback"]
    assert len(warnings) == 1
    assert bin_count == 4
    assert aura.spoken_texts == ["Okay.", "Why keep the raw body intact?"]


def test_flux_mid_chunk_error_switches_only_after_chunk(monkeypatch: MonkeyPatch) -> None:
    """Mid-chunk failure does not splice Aura into the same chunk; next chunk uses Aura."""
    def _fixed(_state: str, _hist: list[str]) -> str:
        return "Okay."

    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|Why keep the raw body intact?"])
    flux = _FakeTts("flux", fail_mid_chunk=True, frames=[b"\x11\x11" * 20, b"\x22\x22" * 20])
    aura = _FakeTts("aura", frames=[b"\xaa\xaa" * 20, b"\xbb\xbb" * 20])
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, flux, aura))))
    token = mint_ws_token("sess-fb-mid", TEST_SECRET, 60)

    with client.websocket_connect(
        f"/ws/interview/sess-fb-mid?token={token}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="ans", source="finalize"))
        msgs, bin_count = _drain_turn(ws)
        ws.send_json({"type": "end"})

    warnings = [m for m in msgs if m["type"] == "warning" and m["code"] == "tts_fallback"]
    assert len(warnings) == 1
    # 1 partial frame from Flux for opener + 2 full frames from Aura for question.
    assert bin_count == 3
    assert flux.spoken_texts[0] == "Okay."
    assert aura.spoken_texts == ["Why keep the raw body intact?"]


def test_flux_and_fallback_both_fail_emits_tts_unavailable(
    caplog: LogCaptureFixture,
    monkeypatch: MonkeyPatch,
) -> None:
    """If both Flux and Aura fail, emit tts_unavailable, keep captions flowing, no text logs."""
    def _fixed(_state: str, _hist: list[str]) -> str:
        return "Okay."

    monkeypatch.setattr("app.voice.ws_handler.choose_opener", _fixed)
    stt = _FakeStt()
    llm = _FakeLlm(["CLARIFY|Secret question text here?"])
    flux = _FakeTts("flux", fail_before_audio=True)
    aura = _FakeTts("aura", fail_connect=True)
    client = cast(_WsTestClient, cast(object, TestClient(_make_app(stt, llm, flux, aura))))
    token = mint_ws_token("sess-fb-both", TEST_SECRET, 60)

    with (
        caplog.at_level(logging.DEBUG),
        client.websocket_connect(
            f"/ws/interview/sess-fb-both?token={token}",
            headers={"origin": VALID_ORIGIN},
        ) as ws,
    ):
        ws.send_json({"type": "start"})
        assert ws.receive_json() == {"type": "status", "state": "listening"}
        stt.emit(UtteranceComplete(text="secret candidate", source="finalize"))
        msgs, bin_count = _drain_turn(ws)
        ws.send_json({"type": "end"})

    assert bin_count == 0
    assert any(m["type"] == "error" and m["code"] == "tts_unavailable" for m in msgs)
    assert any(
        m["type"] == "reply_chunk" and "Secret question text here?" in str(m["text"])
        for m in msgs
    )
    for record in caplog.records:
        msg = record.getMessage()
        assert "Secret question text here?" not in msg
        assert "secret candidate" not in msg
        assert TEST_SECRET not in msg
