import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Literal, Protocol, Self
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger(__name__)

KEEPALIVE_INTERVAL_SECONDS = 3.0
STT_SAMPLE_RATE = 16000
STT_CHANNELS = 1


class InterimTranscript(BaseModel):
    """Interim non-final transcript text from streaming STT."""

    kind: Literal["interim"] = "interim"
    text: str


class UtteranceComplete(BaseModel):
    """Completed user utterance emitted by UtteranceAssembler."""

    kind: Literal["utterance_complete"] = "utterance_complete"
    text: str
    source: Literal["speech_final", "utterance_end", "finalize"]


class SttError(BaseModel):
    """Streaming STT error event."""

    kind: Literal["error"] = "error"
    code: str


SttEvent = InterimTranscript | UtteranceComplete | SttError


class _DeepgramAlternative(BaseModel):
    model_config = ConfigDict(extra="ignore")
    transcript: str = ""


class _DeepgramChannel(BaseModel):
    model_config = ConfigDict(extra="ignore")
    alternatives: list[_DeepgramAlternative] = []


class _DeepgramMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str = ""
    is_final: bool = False
    speech_final: bool = False
    from_finalize: bool = False
    last_word_end: float = -1.0
    variant: str = ""
    channel: _DeepgramChannel | list[int] | None = None


class _WsLike(Protocol):
    async def send(self, message: str | bytes) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> None: ...


class SttSessionProtocol(Protocol):
    """Protocol for an async streaming STT session used by ws_handler."""

    async def __aenter__(self) -> Self: ...
    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None: ...
    async def send_audio(self, pcm: bytes) -> None: ...
    async def finalize(self) -> None: ...
    def events(self) -> AsyncIterator[SttEvent]: ...


SttSessionFactory = Callable[[], SttSessionProtocol]
WsConnector = Callable[[str, dict[str, str]], Awaitable[_WsLike]]


@dataclass(frozen=True)
class DeepgramSttConfig:
    """Configuration for a Deepgram live streaming STT connection."""

    api_key: str
    model: str
    language: str | None = None
    endpointing_ms: int = 300
    utterance_end_ms: int = 1000
    keyterms: tuple[str, ...] = ()
    smart_format: bool = False
    keepalive_interval_seconds: float = KEEPALIVE_INTERVAL_SECONDS


def build_deepgram_listen_url(config: DeepgramSttConfig) -> str:
    """Build Deepgram live streaming WebSocket URL from config.

    Official docs:
    - Live streaming: https://developers.deepgram.com/reference/speech-to-text/listen-streaming
    - Endpointing: https://developers.deepgram.com/docs/endpointing
    - UtteranceEnd: https://developers.deepgram.com/docs/utterance-end
    - Punctuation: https://developers.deepgram.com/docs/punctuation
    - Filler words: https://developers.deepgram.com/docs/filler-words
    - VAD events: https://developers.deepgram.com/docs/speech-started
    - Keyterm Prompting (Nova-3): https://developers.deepgram.com/docs/keyterm
    - Smart Format: https://developers.deepgram.com/docs/smart-format
    - Models & languages (Nova-3): https://developers.deepgram.com/docs/models-languages-overview
    """
    params: list[tuple[str, str]] = [
        ("encoding", "linear16"),
        ("sample_rate", str(STT_SAMPLE_RATE)),
        ("channels", str(STT_CHANNELS)),
        ("interim_results", "true"),
        ("endpointing", str(config.endpointing_ms)),
        ("utterance_end_ms", str(config.utterance_end_ms)),
        ("vad_events", "true"),
        ("punctuate", "true"),
        ("filler_words", "true"),
        ("model", config.model),
    ]
    if config.language:
        params.append(("language", config.language))
    if config.smart_format:
        params.append(("smart_format", "true"))
    for term in config.keyterms:
        cleaned = term.strip()
        if cleaned:
            params.append(("keyterm", cleaned))
    return f"wss://api.deepgram.com/v1/listen?{urlencode(params)}"


class UtteranceAssembler:
    """Pure state machine assembling Deepgram is_final segments into utterances.

    Official docs:
    - UtteranceEnd & last_word_end=-1: https://developers.deepgram.com/docs/utterance-end
    - Endpointing / speech_final: https://developers.deepgram.com/docs/endpointing
    - Finalize & from_finalize: https://developers.deepgram.com/docs/finalize
    """

    def __init__(self) -> None:
        self._segments: list[str] = []

    def process_result(
        self,
        transcript: str,
        *,
        is_final: bool,
        speech_final: bool,
        from_finalize: bool = False,
    ) -> list[SttEvent]:
        """Handle a Deepgram Results message."""
        cleaned = transcript.strip()
        if not is_final:
            if from_finalize:
                return self._flush("finalize")
            return [InterimTranscript(text=cleaned)] if cleaned else []

        if cleaned:
            self._segments.append(cleaned)

        if from_finalize:
            return self._flush("finalize")
        if speech_final:
            return self._flush("speech_final")
        return []

    def process_utterance_end(self, last_word_end: float) -> list[SttEvent]:
        """Handle a Deepgram UtteranceEnd message as fallback when speech_final did not fire."""
        if last_word_end == -1:
            return []
        if not self._segments:
            return []
        return self._flush("utterance_end")

    def _flush(
        self,
        source: Literal["speech_final", "utterance_end", "finalize"],
    ) -> list[SttEvent]:
        joined = " ".join(self._segments).strip()
        self._segments.clear()
        if not joined:
            return []
        return [UtteranceComplete(text=joined, source=source)]


async def _default_ws_connector(url: str, headers: dict[str, str]) -> _WsLike:
    """Open an authenticated Deepgram WebSocket connection.

    Official docs:
    - Live streaming: https://developers.deepgram.com/reference/speech-to-text/listen-streaming
    """
    return await ws_connect(url, additional_headers=headers)


class DeepgramSttSession:
    """Async context manager managing a live Deepgram STT WebSocket stream.

    Official docs:
    - Live streaming: https://developers.deepgram.com/reference/speech-to-text/listen-streaming
    - KeepAlive: https://developers.deepgram.com/docs/audio-keep-alive
    - CloseStream: https://developers.deepgram.com/docs/close-stream
    """

    def __init__(
        self,
        config: DeepgramSttConfig,
        connector: WsConnector | None = None,
    ) -> None:
        self._config = config
        self._connector: WsConnector = connector or _default_ws_connector
        self._assembler = UtteranceAssembler()
        self._ws: _WsLike | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._last_audio_sent = 0.0
        self._closed = False

    async def __aenter__(self) -> Self:
        url = build_deepgram_listen_url(self._config)
        headers = {"Authorization": f"Token {self._config.api_key}"}
        self._ws = await self._connector(url, headers)
        self._last_audio_sent = time.monotonic()
        self._closed = False
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())
        logger.info("stt_connected")
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def send_audio(self, pcm: bytes) -> None:
        """Forward a raw 16 kHz mono linear16 PCM frame to Deepgram."""
        if self._ws is None or self._closed:
            raise RuntimeError("STT session is not open")
        self._last_audio_sent = time.monotonic()
        await self._ws.send(pcm)

    async def finalize(self) -> None:
        """Send Deepgram Finalize control frame to flush buffered audio immediately.

        Official docs: https://developers.deepgram.com/docs/finalize
        """
        if self._ws is None or self._closed:
            return
        await self._ws.send(json.dumps({"type": "Finalize"}))
        logger.debug("stt_finalize_sent")

    async def send_keepalive(self) -> None:
        """Send a Deepgram KeepAlive JSON frame.

        Official docs: https://developers.deepgram.com/docs/audio-keep-alive
        """
        if self._ws is None or self._closed:
            return
        await self._ws.send(json.dumps({"type": "KeepAlive"}))
        logger.debug("stt_keepalive_sent")

    async def _keepalive_loop(self) -> None:
        interval = self._config.keepalive_interval_seconds
        while not self._closed:
            await asyncio.sleep(interval)
            if self._closed or self._ws is None:
                break
            if time.monotonic() - self._last_audio_sent >= interval:
                try:
                    await self.send_keepalive()
                except Exception:
                    logger.info("stt_keepalive_failed")
                    break

    async def events(self) -> AsyncIterator[SttEvent]:
        """Yield typed STT events from Deepgram until closed or error."""
        if self._ws is None:
            yield SttError(code="not_connected")
            return

        while not self._closed:
            try:
                raw_msg = await self._ws.recv()
            except ConnectionClosed:
                if not self._closed:
                    logger.info("stt_connection_closed")
                    yield SttError(code="connection_closed")
                break
            except Exception:
                if not self._closed:
                    logger.info("stt_recv_error")
                    yield SttError(code="recv_error")
                break

            if isinstance(raw_msg, bytes):
                continue

            try:
                msg = _DeepgramMessage.model_validate_json(raw_msg)
            except Exception:
                logger.info("stt_parse_error")
                yield SttError(code="parse_error")
                continue

            if msg.type == "Results":
                transcript = (
                    msg.channel.alternatives[0].transcript
                    if isinstance(msg.channel, _DeepgramChannel) and msg.channel.alternatives
                    else ""
                )
                for event in self._assembler.process_result(
                    transcript,
                    is_final=msg.is_final,
                    speech_final=msg.speech_final,
                    from_finalize=msg.from_finalize,
                ):
                    yield event
            elif msg.type == "UtteranceEnd":
                for event in self._assembler.process_utterance_end(msg.last_word_end):
                    yield event
            elif msg.type == "Error":
                code = msg.variant or "deepgram_error"
                logger.info("stt_server_error code=%s", code)
                yield SttError(code=code)

    async def close(self) -> None:
        """Stop keepalive, send CloseStream per Deepgram docs, and close the WebSocket.

        Official docs: https://developers.deepgram.com/docs/close-stream
        """
        if self._closed:
            return
        self._closed = True

        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._keepalive_task
            self._keepalive_task = None

        ws = self._ws
        self._ws = None
        if ws is not None:
            with suppress(Exception):
                await ws.send(json.dumps({"type": "CloseStream"}))
            with suppress(Exception):
                await ws.close()
            logger.info("stt_closed")
