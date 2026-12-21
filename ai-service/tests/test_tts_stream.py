import json
import logging
from urllib.parse import parse_qs, urlparse

import pytest
from pytest import LogCaptureFixture
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

from app.voice.tts_stream import (
    DeepgramTtsConfig,
    DeepgramTtsSession,
    FlushBudget,
    TtsUnavailableError,
    build_deepgram_speak_url,
)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _FakeWs:
    def __init__(self, incoming: list[str | bytes | Exception]) -> None:
        self._incoming = list(incoming)
        self.sent: list[str | bytes] = []
        self.closed = False

    async def send(self, message: str | bytes) -> None:
        if self.closed:
            raise ConnectionClosed(Close(1006, "closed"), None)
        self.sent.append(message)

    async def recv(self) -> str | bytes:
        if not self._incoming:
            raise ConnectionClosed(Close(1000, "eof"), None)
        item = self._incoming.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True


def test_build_deepgram_speak_url() -> None:
    """Speak URL includes model, linear16, sample_rate, container=none, and optional speed."""
    url = build_deepgram_speak_url(DeepgramTtsConfig(api_key="k", voice="aura-2-thalia-en"))
    parsed = urlparse(url)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.deepgram.com"
    assert parsed.path == "/v1/speak"
    params = parse_qs(parsed.query)
    assert params["model"] == ["aura-2-thalia-en"]
    assert params["encoding"] == ["linear16"]
    assert params["sample_rate"] == ["16000"]
    assert params["container"] == ["none"]
    assert "speed" not in params

    url_speed = build_deepgram_speak_url(
        DeepgramTtsConfig(
            api_key="k",
            voice="aura-2-thalia-en",
            sample_rate=24000,
            speed=0.95,
        )
    )
    params_speed = parse_qs(urlparse(url_speed).query)
    assert params_speed["sample_rate"] == ["24000"]
    assert params_speed["speed"] == ["0.95"]


def test_flush_budget_window_and_expiry() -> None:
    """FlushBudget enforces threshold inside 60s sliding window and frees expired slots."""
    clock = _FakeClock()
    budget = FlushBudget(limit=16, window_seconds=60.0, clock=clock)

    for _ in range(15):
        assert budget.can_flush() is True
        budget.record_flush()

    assert budget.used() == 15
    assert budget.can_flush() is True

    # 16th flush hits threshold -> caller should buffer remaining turn chunks.
    budget.record_flush()
    assert budget.used() == 16
    assert budget.can_flush() is False

    # Window expiry frees slots.
    clock.advance(60.1)
    assert budget.used() == 0
    assert budget.can_flush() is True


async def test_tts_speak_order_frames_warning_and_no_content_logs(
    caplog: LogCaptureFixture,
) -> None:
    """speak() sends Speak then Flush, yields PCM, handles Metadata/Warning, ends on Flushed."""
    secret_key = "dg-tts-secret-key"
    spoken_text = "Secret spoken interview prompt"
    fake_ws = _FakeWs(
        [
            json.dumps({"type": "Metadata", "model_name": "aura-2-thalia-en"}),
            json.dumps({"type": "Warning", "code": "TEXT_LENGTH_WARNING", "description": "desc"}),
            b"\x01\x02" * 160,
            b"\x03\x04" * 160,
            json.dumps({"type": "Flushed", "sequence_id": 0}),
        ]
    )
    captured_headers: list[dict[str, str]] = []

    async def _connector(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = url
        captured_headers.append(headers)
        return fake_ws

    session = DeepgramTtsSession(
        DeepgramTtsConfig(api_key=secret_key, voice="aura-2-thalia-en"),
        connector=_connector,
    )
    with caplog.at_level(logging.DEBUG):
        await session.connect()
        assert session.connect_ms is not None
        assert captured_headers == [{"Authorization": f"Token {secret_key}"}]

        frames = [frame async for frame in session.speak(spoken_text)]
        await session.close()

    assert frames == [b"\x01\x02" * 160, b"\x03\x04" * 160]
    sent_payloads = [json.loads(str(m)) for m in fake_ws.sent]
    assert sent_payloads == [
        {"type": "Speak", "text": spoken_text},
        {"type": "Flush"},
        {"type": "Close"},
    ]
    assert session.flush_budget.used() == 1
    assert fake_ws.closed is True

    for record in caplog.records:
        msg = record.getMessage()
        assert secret_key not in msg
        assert spoken_text not in msg


async def test_tts_clear_drains_until_cleared_and_keeps_socket_open() -> None:
    """clear() sends Clear, drains trailing PCM until Cleared, and leaves socket open."""
    fake_ws = _FakeWs(
        [
            b"\x09\x08" * 80,
            json.dumps({"type": "Warning", "code": "MINOR"}),
            json.dumps({"type": "Cleared", "sequence_id": 1}),
        ]
    )

    async def _connector(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = (url, headers)
        return fake_ws

    session = DeepgramTtsSession(
        DeepgramTtsConfig(api_key="k", voice="aura-2-thalia-en"),
        connector=_connector,
    )
    await session.connect()
    await session.clear()

    assert [json.loads(str(m)) for m in fake_ws.sent] == [{"type": "Clear"}]
    assert fake_ws.closed is False
    await session.close()


async def test_tts_reconnects_once_then_raises_unavailable() -> None:
    """Closed socket triggers one reconnect+retry; a second failure raises TtsUnavailableError."""
    ws_first = _FakeWs([ConnectionClosed(Close(1006, "dropped"), None)])
    ws_second = _FakeWs(
        [
            b"\xaa\xbb" * 40,
            json.dumps({"type": "Flushed", "sequence_id": 0}),
        ]
    )
    connections = [ws_first, ws_second]

    async def _connector(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = (url, headers)
        return connections.pop(0)

    session = DeepgramTtsSession(
        DeepgramTtsConfig(api_key="k", voice="aura-2-thalia-en"),
        connector=_connector,
    )
    await session.connect()
    frames = [frame async for frame in session.speak("hello")]
    assert frames == [b"\xaa\xbb" * 40]
    assert ws_first.closed is True
    assert ws_second.closed is False

    # Now make both initial and reconnect fail -> TtsUnavailableError.
    ws_dead_1 = _FakeWs([ConnectionClosed(Close(1006, "dead1"), None)])
    ws_dead_2 = _FakeWs([ConnectionClosed(Close(1006, "dead2"), None)])
    fail_conns = [ws_dead_1, ws_dead_2]

    async def _fail_connector(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = (url, headers)
        return fail_conns.pop(0)

    failing = DeepgramTtsSession(
        DeepgramTtsConfig(api_key="k", voice="aura-2-thalia-en"),
        connector=_fail_connector,
    )
    await failing.connect()
    with pytest.raises(TtsUnavailableError):
        _ = [frame async for frame in failing.speak("hello again")]
