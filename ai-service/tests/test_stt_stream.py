import asyncio
import json
import logging
from urllib.parse import parse_qs, urlsplit

from pytest import LogCaptureFixture
from websockets.exceptions import ConnectionClosedOK
from websockets.frames import Close

from app.voice.stt_stream import (
    DeepgramSttConfig,
    DeepgramSttSession,
    InterimTranscript,
    SttError,
    UtteranceAssembler,
    UtteranceComplete,
    build_deepgram_listen_url,
)


def test_assembler_single_segment_speech_final() -> None:
    """Single is_final + speech_final segment emits UtteranceComplete."""
    asm = UtteranceAssembler()
    events = asm.process_result("  hello world  ", is_final=True, speech_final=True)
    assert events == [UtteranceComplete(text="hello world", source="speech_final")]


def test_assembler_joins_multiple_is_final_segments_on_speech_final() -> None:
    """Multiple is_final segments buffer until speech_final and join with spaces."""
    asm = UtteranceAssembler()
    assert asm.process_result("I built", is_final=True, speech_final=False) == []
    assert asm.process_result("a webhook", is_final=True, speech_final=False) == []
    events = asm.process_result("handler.", is_final=True, speech_final=True)
    assert events == [UtteranceComplete(text="I built a webhook handler.", source="speech_final")]


def test_assembler_utterance_end_fallback_emits_once() -> None:
    """UtteranceEnd emits buffered segments once and clears buffer."""
    asm = UtteranceAssembler()
    assert asm.process_result("partial answer", is_final=True, speech_final=False) == []
    events = asm.process_utterance_end(1.25)
    assert events == [UtteranceComplete(text="partial answer", source="utterance_end")]
    assert asm.process_utterance_end(2.0) == []


def test_assembler_utterance_end_after_speech_final_ignored() -> None:
    """UtteranceEnd arriving after speech_final does not re-emit."""
    asm = UtteranceAssembler()
    assert asm.process_result("done", is_final=True, speech_final=True) == [
        UtteranceComplete(text="done", source="speech_final")
    ]
    assert asm.process_utterance_end(1.5) == []


def test_assembler_ignores_negative_one_empty_and_whitespace() -> None:
    """last_word_end=-1, empty buffer, and whitespace-only transcripts never emit."""
    asm = UtteranceAssembler()
    assert asm.process_utterance_end(1.0) == []
    assert asm.process_result("   ", is_final=False, speech_final=False) == []
    assert asm.process_result("   ", is_final=True, speech_final=True) == []
    assert asm.process_result("kept", is_final=True, speech_final=False) == []
    assert asm.process_utterance_end(-1) == []
    assert asm.process_utterance_end(-1.0) == []
    # Buffer must still contain "kept" after ignored UtteranceEnd(-1)
    assert asm.process_utterance_end(1.8) == [
        UtteranceComplete(text="kept", source="utterance_end")
    ]


def test_assembler_emits_interim_for_non_final_text() -> None:
    """Non-final non-empty transcript emits InterimTranscript."""
    asm = UtteranceAssembler()
    assert asm.process_result("  um thinking ", is_final=False, speech_final=False) == [
        InterimTranscript(text="um thinking")
    ]


def test_build_deepgram_listen_url_includes_required_params() -> None:
    """URL contains required Deepgram streaming params from config."""
    cfg = DeepgramSttConfig(
        api_key="never-in-url",
        model="configured-model",
        language="en-US",
        endpointing_ms=350,
        utterance_end_ms=1100,
    )
    url = build_deepgram_listen_url(cfg)
    parsed = urlsplit(url)
    assert parsed.scheme == "wss"
    assert parsed.netloc == "api.deepgram.com"
    assert parsed.path == "/v1/listen"
    assert "never-in-url" not in url

    qs = parse_qs(parsed.query)
    assert qs["encoding"] == ["linear16"]
    assert qs["sample_rate"] == ["16000"]
    assert qs["channels"] == ["1"]
    assert qs["interim_results"] == ["true"]
    assert qs["endpointing"] == ["350"]
    assert qs["utterance_end_ms"] == ["1100"]
    assert qs["vad_events"] == ["true"]
    assert qs["punctuate"] == ["true"]
    assert qs["filler_words"] == ["true"]
    assert qs["model"] == ["configured-model"]
    assert qs["language"] == ["en-US"]
    assert "smart_format" not in qs
    assert "keyterm" not in qs


def test_build_deepgram_listen_url_includes_keyterms_and_smart_format() -> None:
    """URL repeats URL-encoded keyterm params and adds smart_format only when enabled."""
    cfg = DeepgramSttConfig(
        api_key="never-in-url",
        model="nova-3",
        language="en-IN",
        keyterms=("HMAC", "replay attack", "express.json", "  "),
        smart_format=True,
    )
    url = build_deepgram_listen_url(cfg)
    parsed = urlsplit(url)
    qs = parse_qs(parsed.query)
    assert qs["language"] == ["en-IN"]
    assert qs["smart_format"] == ["true"]
    assert qs["keyterm"] == ["HMAC", "replay attack", "express.json"]


class _FakeWs:
    def __init__(self, incoming: list[str | bytes | Exception]) -> None:
        self.sent: list[str | bytes] = []
        self.closed = False
        self.keepalive_sent = asyncio.Event()
        self._incoming: asyncio.Queue[str | bytes | Exception] = asyncio.Queue()
        for item in incoming:
            self._incoming.put_nowait(item)

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)
        if message == json.dumps({"type": "KeepAlive"}):
            self.keepalive_sent.set()

    async def recv(self) -> str | bytes:
        item = await self._incoming.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True


async def test_deepgram_session_parses_events_forwards_audio_and_closes(
    caplog: LogCaptureFixture,
) -> None:
    """Session sends auth header, forwards PCM, emits events, sends KeepAlive & CloseStream."""
    secret_key = "dg-secret-never-log"
    transcript_text = "secret interview transcript"
    captured_headers: dict[str, str] = {}
    incoming: list[str | bytes | Exception] = [
        json.dumps({"type": "SpeechStarted", "channel": [0, 1], "timestamp": 0.1}),
        json.dumps(
            {
                "type": "Results",
                "is_final": False,
                "speech_final": False,
                "channel": {"alternatives": [{"transcript": "secret interview"}]},
            }
        ),
        json.dumps(
            {
                "type": "Results",
                "is_final": True,
                "speech_final": True,
                "channel": {"alternatives": [{"transcript": transcript_text}]},
            }
        ),
        json.dumps({"type": "UtteranceEnd", "channel": [0, 1], "last_word_end": 1.2}),
        json.dumps({"type": "Error", "variant": "SchemaError"}),
        ConnectionClosedOK(rcvd=Close(1000, ""), sent=None),
    ]
    fake_ws = _FakeWs(incoming)

    async def _connector(_url: str, headers: dict[str, str]) -> _FakeWs:
        captured_headers.update(headers)
        return fake_ws

    cfg = DeepgramSttConfig(
        api_key=secret_key,
        model="configured-model",
        language="en-US",
        keepalive_interval_seconds=0.02,
    )

    with caplog.at_level(logging.DEBUG):
        async with DeepgramSttSession(cfg, connector=_connector) as session:
            assert captured_headers == {"Authorization": f"Token {secret_key}"}
            await session.send_audio(b"\x01\x02" * 10)
            await asyncio.wait_for(fake_ws.keepalive_sent.wait(), timeout=2.0)

            collected = [event async for event in session.events()]

    assert collected == [
        InterimTranscript(text="secret interview"),
        UtteranceComplete(text=transcript_text, source="speech_final"),
        SttError(code="SchemaError"),
        SttError(code="connection_closed"),
    ]
    assert b"\x01\x02" * 10 in fake_ws.sent
    assert json.dumps({"type": "KeepAlive"}) in fake_ws.sent
    assert fake_ws.sent[-1] == json.dumps({"type": "CloseStream"})
    assert fake_ws.closed is True

    for record in caplog.records:
        msg = record.getMessage()
        assert secret_key not in msg
        assert transcript_text not in msg


def test_assembler_finalize_emits_once_and_blocks_followup_events() -> None:
    """from_finalize flushes buffered is_final once; later speech_final/UtteranceEnd emit none."""
    asm = UtteranceAssembler()
    assert asm.process_result("payment", is_final=True, speech_final=False) == []
    events = asm.process_result(
        "webhook.",
        is_final=True,
        speech_final=False,
        from_finalize=True,
    )
    assert events == [UtteranceComplete(text="payment webhook.", source="finalize")]
    # Subsequent speech_final and UtteranceEnd for already-flushed buffer emit nothing.
    assert asm.process_result("", is_final=True, speech_final=True) == []
    assert asm.process_utterance_end(1.9) == []


def test_assembler_empty_finalize_emits_nothing() -> None:
    """from_finalize on an empty buffer with empty or whitespace text emits nothing."""
    asm = UtteranceAssembler()
    assert asm.process_result("", is_final=True, speech_final=False, from_finalize=True) == []
    assert asm.process_result("   ", is_final=True, speech_final=False, from_finalize=True) == []
    assert asm.process_result("", is_final=False, speech_final=False, from_finalize=True) == []


def test_assembler_non_final_from_finalize_flushes_buffered_text() -> None:
    """from_finalize with is_final=False still flushes already-buffered is_final segments."""
    asm = UtteranceAssembler()
    assert asm.process_result("buffered text", is_final=True, speech_final=False) == []
    events = asm.process_result(
        "ignored interim",
        is_final=False,
        speech_final=False,
        from_finalize=True,
    )
    assert events == [UtteranceComplete(text="buffered text", source="finalize")]


async def test_deepgram_session_finalize_sends_control_and_parses_from_finalize() -> None:
    """finalize() sends {"type": "Finalize"} once and parses from_finalize=true results."""
    incoming: list[str | bytes | Exception] = [
        json.dumps(
            {
                "type": "Results",
                "is_final": True,
                "speech_final": False,
                "from_finalize": True,
                "channel": {"alternatives": [{"transcript": "finalized phrase"}]},
            }
        ),
        ConnectionClosedOK(rcvd=Close(1000, ""), sent=None),
    ]
    fake_ws = _FakeWs(incoming)

    async def _connector(_url: str, _headers: dict[str, str]) -> _FakeWs:
        return fake_ws

    cfg = DeepgramSttConfig(api_key="test-key", model="test-model")
    async with DeepgramSttSession(cfg, connector=_connector) as session:
        await session.finalize()
        events = [event async for event in session.events()]

    assert fake_ws.sent[0] == json.dumps({"type": "Finalize"})
    assert fake_ws.sent.count(json.dumps({"type": "Finalize"})) == 1
    assert events[0] == UtteranceComplete(text="finalized phrase", source="finalize")
