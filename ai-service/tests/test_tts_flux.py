import json
import logging
from urllib.parse import parse_qs, urlparse

import pytest
from pytest import LogCaptureFixture
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close

from app.voice.tts_base import TtsSession, TtsUnavailableError
from app.voice.tts_flux import (
    DeepgramFluxTtsConfig,
    DeepgramFluxTtsSession,
    build_deepgram_flux_speak_url,
)
from app.voice.tts_stream import DeepgramTtsConfig, DeepgramTtsSession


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


def _assert_conforms(_session: TtsSession) -> None:
    assert _session.sample_rate > 0


def test_both_engines_conform_to_tts_session_protocol() -> None:
    """Both Aura and Flux sessions satisfy the shared TtsSession Protocol."""
    aura = DeepgramTtsSession(DeepgramTtsConfig(api_key="k", voice="aura-2-thalia-en"))
    flux = DeepgramFluxTtsSession(DeepgramFluxTtsConfig(api_key="k", voice="flux-naveen-en"))
    _assert_conforms(aura)
    _assert_conforms(flux)


def test_build_deepgram_flux_speak_url() -> None:
    """Flux URL targets /v2/speak with linear16, sample_rate, container=none, optional speed."""
    url = build_deepgram_flux_speak_url(
        DeepgramFluxTtsConfig(api_key="k", voice="flux-naveen-en")
    )
    parsed = urlparse(url)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.deepgram.com"
    assert parsed.path == "/v2/speak"
    params = parse_qs(parsed.query)
    assert params["model"] == ["flux-naveen-en"]
    assert params["encoding"] == ["linear16"]
    assert params["sample_rate"] == ["16000"]
    assert params["container"] == ["none"]
    assert "speed" not in params

    url_speed = build_deepgram_flux_speak_url(
        DeepgramFluxTtsConfig(
            api_key="k",
            voice="flux-naveen-en",
            sample_rate=24000,
            speed=0.95,
        )
    )
    params_speed = parse_qs(urlparse(url_speed).query)
    assert params_speed["sample_rate"] == ["24000"]
    assert params_speed["speed"] == ["0.95"]


async def test_flux_flushed_before_audio_regression_waits_for_speech_metadata(
    caplog: LogCaptureFixture,
) -> None:
    """Regression: Flux emits Flushed BEFORE PCM bytes; turn ends only on SpeechMetadata."""
    secret_key = "dg-flux-secret-key"
    line_1 = "First Flux line should not be empty."
    line_2 = "Second Flux line keeps its own audio."
    fake_ws = _FakeWs(
        [
            json.dumps({"type": "Connected", "model_name": "naveen"}),
            json.dumps({"type": "SpeechStarted", "speech_id": "sp1"}),
            json.dumps({"type": "Flushed", "speech_id": "sp1"}),
            b"\x01\x02" * 160,
            b"\x03\x04" * 160,
            json.dumps({"type": "SpeechMetadata", "speech_id": "sp1", "audio_duration_ms": 20}),
            json.dumps({"type": "SpeechStarted", "speech_id": "sp2"}),
            json.dumps({"type": "Flushed", "speech_id": "sp2"}),
            b"\x05\x06" * 160,
            json.dumps({"type": "SpeechMetadata", "speech_id": "sp2", "audio_duration_ms": 10}),
        ]
    )

    async def _connector(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = url
        assert headers == {"Authorization": f"Token {secret_key}"}
        return fake_ws

    session = DeepgramFluxTtsSession(
        DeepgramFluxTtsConfig(api_key=secret_key, voice="flux-naveen-en"),
        connector=_connector,
    )
    with caplog.at_level(logging.DEBUG):
        await session.connect()
        assert session.connect_ms is not None
        frames_1 = [f async for f in session.speak(line_1)]
        frames_2 = [f async for f in session.speak(line_2)]
        await session.close()

    assert frames_1 == [b"\x01\x02" * 160, b"\x03\x04" * 160]
    assert frames_2 == [b"\x05\x06" * 160]
    assert [json.loads(str(m)) for m in fake_ws.sent] == [
        {"type": "Speak", "text": line_1},
        {"type": "Flush"},
        {"type": "Speak", "text": line_2},
        {"type": "Flush"},
        {"type": "Close"},
    ]
    assert session.flush_budget.used() == 2
    assert fake_ws.closed is True

    for record in caplog.records:
        msg = record.getMessage()
        assert secret_key not in msg
        assert line_1 not in msg
        assert line_2 not in msg


async def test_flux_clear_sends_interrupt_and_drains_to_speech_interrupted() -> None:
    """clear() sends Interrupt, drains PCM until SpeechInterrupted, and keeps socket open."""
    fake_ws = _FakeWs(
        [
            b"\x07\x08" * 80,
            json.dumps({"type": "SpeechInterrupted", "audio_played_ms": 100}),
        ]
    )

    async def _connector(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = (url, headers)
        return fake_ws

    session = DeepgramFluxTtsSession(
        DeepgramFluxTtsConfig(api_key="k", voice="flux-naveen-en"),
        connector=_connector,
    )
    await session.connect()
    await session.clear()

    assert [json.loads(str(m)) for m in fake_ws.sent] == [{"type": "Interrupt"}]
    assert fake_ws.closed is False
    await session.close()


async def test_flux_server_error_and_reconnect_failure_raise_unavailable() -> None:
    """Fatal server Error raises TtsUnavailableError; closed socket reconnects once."""
    err_ws = _FakeWs(
        [
            json.dumps({"type": "Error", "code": "FATAL_ERROR", "description": "boom"}),
        ]
    )

    async def _err_conn(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = (url, headers)
        return err_ws

    session = DeepgramFluxTtsSession(
        DeepgramFluxTtsConfig(api_key="k", voice="flux-naveen-en"),
        connector=_err_conn,
    )
    await session.connect()
    with pytest.raises(TtsUnavailableError):
        _ = [f async for f in session.speak("hello")]

    dead_1 = _FakeWs([ConnectionClosed(Close(1006, "drop1"), None)])
    good_2 = _FakeWs(
        [
            json.dumps({"type": "Flushed", "speech_id": "sp1"}),
            b"\xaa\xbb" * 40,
            json.dumps({"type": "SpeechMetadata", "speech_id": "sp1"}),
        ]
    )
    conns = [dead_1, good_2]

    async def _reconn(url: str, headers: dict[str, str]) -> _FakeWs:
        _ = (url, headers)
        return conns.pop(0)

    rec = DeepgramFluxTtsSession(
        DeepgramFluxTtsConfig(api_key="k", voice="flux-naveen-en"),
        connector=_reconn,
    )
    await rec.connect()
    out = [f async for f in rec.speak("retry me")]
    assert out == [b"\xaa\xbb" * 40]
    assert dead_1.closed is True
