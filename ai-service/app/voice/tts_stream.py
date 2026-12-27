import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass
from typing import Self
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from app.voice.tts_base import (
    CLEAR_DRAIN_TIMEOUT_SECONDS,
    FLUSH_LIMIT_PER_WINDOW,
    FLUSH_WINDOW_SECONDS,
    TTS_CHANNELS,
    TTS_CONTAINER,
    TTS_ENCODING,
    TTS_SAMPLE_RATE,
    FlushBudget,
    TtsSession,
    TtsSessionFactory,
    TtsSessionProtocol,
    TtsUnavailableError,
    WsConnector,
    WsLike,
)

logger = logging.getLogger(__name__)

__all__ = [
    "CLEAR_DRAIN_TIMEOUT_SECONDS",
    "FLUSH_LIMIT_PER_WINDOW",
    "FLUSH_WINDOW_SECONDS",
    "TTS_CHANNELS",
    "TTS_CONTAINER",
    "TTS_ENCODING",
    "TTS_SAMPLE_RATE",
    "DeepgramTtsConfig",
    "DeepgramTtsSession",
    "FlushBudget",
    "TtsSession",
    "TtsSessionFactory",
    "TtsSessionProtocol",
    "TtsUnavailableError",
    "WsConnector",
    "build_deepgram_speak_url",
]


class _DeepgramTtsMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str = ""
    code: str = ""
    sequence_id: int | None = None
    model_name: str = ""


@dataclass(frozen=True)
class DeepgramTtsConfig:
    """Configuration for a Deepgram Aura streaming TTS WebSocket session."""

    api_key: str
    voice: str
    encoding: str = TTS_ENCODING
    sample_rate: int = TTS_SAMPLE_RATE
    container: str = TTS_CONTAINER
    speed: float | None = None


def build_deepgram_speak_url(config: DeepgramTtsConfig) -> str:
    """Build Deepgram Aura streaming TTS WebSocket URL.

    Official docs:
    - TTS WebSocket API: https://developers.deepgram.com/docs/tts-websocket
    - Streaming speak reference: https://developers.deepgram.com/reference/text-to-speech/speak-streaming
    - Aura-2 voices: https://developers.deepgram.com/docs/tts-models
    - Speed control: https://developers.deepgram.com/docs/tts-voice-controls
    """
    params = {
        "model": config.voice,
        "encoding": config.encoding,
        "sample_rate": str(config.sample_rate),
        "container": config.container,
    }
    if config.speed is not None:
        params["speed"] = f"{config.speed:g}"
    return f"wss://api.deepgram.com/v1/speak?{urlencode(params)}"


async def _default_ws_connector(url: str, headers: dict[str, str]) -> WsLike:
    """Open an authenticated Deepgram TTS WebSocket connection.

    Official docs: https://developers.deepgram.com/docs/tts-websocket
    """
    return await ws_connect(url, additional_headers=headers)


class DeepgramTtsSession:
    """Persistent Deepgram Aura streaming TTS WebSocket for one interview session.

    Official docs:
    - Speak: https://developers.deepgram.com/docs/tts-ws-speak
    - Flush: https://developers.deepgram.com/docs/tts-ws-flush
    - Clear: https://developers.deepgram.com/docs/tts-ws-clear
    - Close: https://developers.deepgram.com/docs/tts-ws-close
    """

    def __init__(
        self,
        config: DeepgramTtsConfig,
        connector: WsConnector | None = None,
        flush_budget: FlushBudget | None = None,
    ) -> None:
        self._config = config
        self._connector: WsConnector = connector or _default_ws_connector
        self._flush_budget = flush_budget or FlushBudget()
        self._ws: WsLike | None = None
        self._connect_ms: float | None = None
        self._pending_chunks = 0
        self._reconnect_count = 0
        self._closed = False

    @property
    def reconnect_count(self) -> int:
        """Return total reconnect attempts performed on this TTS session."""
        return self._reconnect_count

    @property
    def connect_ms(self) -> float | None:
        """Return WebSocket handshake latency in ms from the most recent connect."""
        return self._connect_ms

    @property
    def sample_rate(self) -> int:
        """Return configured PCM output sample rate in Hz."""
        return self._config.sample_rate

    @property
    def flush_budget(self) -> FlushBudget:
        """Return the sliding-window Flush budget guard for this session."""
        return self._flush_budget

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def connect(self) -> None:
        """Open the Deepgram TTS WebSocket and record connect latency.

        Official docs: https://developers.deepgram.com/docs/tts-websocket
        """
        url = build_deepgram_speak_url(self._config)
        headers = {"Authorization": f"Token {self._config.api_key}"}
        t0 = time.monotonic()
        try:
            self._ws = await self._connector(url, headers)
        except Exception as exc:
            logger.info("tts_connect_failed engine=aura error=%s", type(exc).__name__)
            raise TtsUnavailableError("Deepgram Aura TTS connection failed") from exc
        self._connect_ms = round(max(0.0, (time.monotonic() - t0) * 1000.0), 2)
        self._closed = False
        logger.info(
            "tts_connected engine=aura voice=%s connect_ms=%.1f",
            self._config.voice,
            self._connect_ms,
        )

    async def _reconnect(self) -> None:
        self._reconnect_count += 1
        old_ws = self._ws
        self._ws = None
        if old_ws is not None:
            with suppress(Exception):
                await old_ws.close()
        await self.connect()

    async def _send_speak_and_flush(self, ws: WsLike, text: str) -> None:
        """Send Speak then Flush in order per Deepgram streaming TTS docs.

        Official docs:
        - Speak: https://developers.deepgram.com/docs/tts-ws-speak
        - Flush: https://developers.deepgram.com/docs/tts-ws-flush
        """
        await ws.send(json.dumps({"type": "Speak", "text": text}))
        await ws.send(json.dumps({"type": "Flush"}))
        self._flush_budget.record_flush()

    async def send_speak(self, text: str) -> None:
        """Send Speak + Flush immediately so multiple chunks can pipeline in FIFO order.

        If the socket is closed and no chunk is in flight, reconnects once before sending.

        Official docs:
        - Speak: https://developers.deepgram.com/docs/tts-ws-speak
        - Flush: https://developers.deepgram.com/docs/tts-ws-flush
        """
        cleaned = text.strip()
        if not cleaned:
            return
        if self._ws is None or self._closed:
            if self._pending_chunks == 0:
                logger.info("tts_reconnect engine=aura reason=socket_closed")
                await self._reconnect()
            else:
                raise TtsUnavailableError("Deepgram Aura TTS socket is closed")
        ws = self._ws
        if ws is None:
            raise TtsUnavailableError("Deepgram Aura TTS socket is unavailable")
        try:
            await self._send_speak_and_flush(ws, cleaned)
            self._pending_chunks += 1
        except (ConnectionClosed, OSError, RuntimeError) as exc:
            self._ws = None
            self._pending_chunks = 0
            with suppress(Exception):
                await ws.close()
            raise TtsUnavailableError("Deepgram Aura TTS send failed") from exc

    async def recv_chunk(self) -> AsyncIterator[bytes]:
        """Yield raw linear16 PCM frames for the oldest pending Flush until Flushed.

        Official docs: https://developers.deepgram.com/docs/tts-ws-flush
        """
        ws = self._ws
        if ws is None or self._closed:
            self._pending_chunks = 0
            raise TtsUnavailableError("Deepgram Aura TTS socket is unavailable")
        try:
            while True:
                raw_msg = await ws.recv()
                if isinstance(raw_msg, bytes):
                    yield raw_msg
                    continue

                try:
                    msg = _DeepgramTtsMessage.model_validate_json(raw_msg)
                except Exception:
                    logger.info("tts_parse_error engine=aura")
                    continue

                if msg.type == "Flushed":
                    self._pending_chunks = max(0, self._pending_chunks - 1)
                    return
                if msg.type == "Cleared":
                    self._pending_chunks = 0
                    logger.info("tts_cleared_during_speak engine=aura")
                    return
                if msg.type == "Metadata":
                    logger.debug("tts_metadata engine=aura model=%s", msg.model_name)
                elif msg.type == "Warning":
                    logger.info("tts_warning engine=aura code=%s", msg.code or "unknown")
                elif msg.type == "Error":
                    logger.info(
                        "tts_server_error engine=aura code=%s",
                        msg.code or "deepgram_error",
                    )
                    raise TtsUnavailableError("Deepgram Aura TTS returned an error message")
        except asyncio.CancelledError:
            raise
        except TtsUnavailableError:
            raise
        except (ConnectionClosed, OSError, RuntimeError) as exc:
            self._ws = None
            self._pending_chunks = 0
            with suppress(Exception):
                await ws.close()
            raise TtsUnavailableError("Deepgram Aura TTS stream failed") from exc

    async def speak(self, text: str) -> AsyncIterator[bytes]:
        """Send text + Flush and yield raw linear16 PCM frames until Flushed.

        Reconnects once and retries the chunk if the socket is closed before any
        audio frame is yielded. Raises TtsUnavailableError on a second failure.

        Official docs:
        - Speak: https://developers.deepgram.com/docs/tts-ws-speak
        - Flush: https://developers.deepgram.com/docs/tts-ws-flush
        """
        cleaned = text.strip()
        if not cleaned:
            return

        for attempt in range(2):
            yielded_audio = False
            try:
                await self.send_speak(cleaned)
                async for frame in self.recv_chunk():
                    yielded_audio = True
                    yield frame
                return
            except asyncio.CancelledError:
                raise
            except TtsUnavailableError:
                if attempt == 0 and not yielded_audio:
                    logger.info("tts_reconnect engine=aura reason=retry")
                    await self._reconnect()
                    continue
                raise

    async def clear(self) -> None:
        """Send Clear to interrupt buffered audio and drain until Cleared.

        Keeps the WebSocket open for subsequent turns.

        Official docs: https://developers.deepgram.com/docs/tts-ws-clear
        """
        ws = self._ws
        self._pending_chunks = 0
        if ws is None or self._closed:
            return
        try:
            await ws.send(json.dumps({"type": "Clear"}))
        except Exception:
            logger.info("tts_clear_send_failed engine=aura")
            self._ws = None
            return

        drained_bytes = 0
        deadline = time.monotonic() + CLEAR_DRAIN_TIMEOUT_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.info("tts_clear_timeout engine=aura drained_bytes=%d", drained_bytes)
                return
            try:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                logger.info("tts_clear_timeout engine=aura drained_bytes=%d", drained_bytes)
                return
            except (ConnectionClosed, OSError, RuntimeError):
                logger.info("tts_clear_closed engine=aura drained_bytes=%d", drained_bytes)
                self._ws = None
                return

            if isinstance(raw_msg, bytes):
                drained_bytes += len(raw_msg)
                continue

            try:
                msg = _DeepgramTtsMessage.model_validate_json(raw_msg)
            except Exception:
                continue
            if msg.type == "Cleared":
                logger.info("tts_cleared engine=aura drained_bytes=%d", drained_bytes)
                return
            if msg.type == "Warning":
                logger.info("tts_warning_during_clear engine=aura code=%s", msg.code or "unknown")

    async def close(self) -> None:
        """Send Close per Deepgram docs and close the TTS WebSocket cleanly.

        Official docs: https://developers.deepgram.com/docs/tts-ws-close
        """
        if self._closed:
            return
        self._closed = True
        ws = self._ws
        self._ws = None
        if ws is not None:
            with suppress(Exception):
                await ws.send(json.dumps({"type": "Close"}))
            with suppress(Exception):
                await ws.close()
            logger.info("tts_closed engine=aura")
