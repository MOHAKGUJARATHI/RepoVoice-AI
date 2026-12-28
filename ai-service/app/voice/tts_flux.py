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
    TTS_CONTAINER,
    TTS_ENCODING,
    TTS_SAMPLE_RATE,
    FlushBudget,
    TtsUnavailableError,
    WsConnector,
    WsLike,
)

logger = logging.getLogger(__name__)


class _FluxTtsMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str = ""
    code: str = ""
    speech_id: str = ""
    model_name: str = ""
    audio_duration_ms: float | None = None


@dataclass(frozen=True)
class DeepgramFluxTtsConfig:
    """Configuration for a Deepgram Flux TTS (/v2/speak) WebSocket session."""

    api_key: str
    voice: str
    encoding: str = TTS_ENCODING
    sample_rate: int = TTS_SAMPLE_RATE
    container: str = TTS_CONTAINER
    speed: float | None = None


def build_deepgram_flux_speak_url(config: DeepgramFluxTtsConfig) -> str:
    """Build Deepgram Flux TTS streaming WebSocket URL (/v2/speak).

    Official docs:
    - Flux TTS WebSocket & client messages: https://developers.deepgram.com/docs/tts-websocket
    - Flux TTS voice controls (speed 0.5-1.5, step 0.05): https://developers.deepgram.com/docs/tts-voice-controls
    - Flux TTS voices: https://developers.deepgram.com/docs/tts-models
    """
    params = {
        "model": config.voice,
        "encoding": config.encoding,
        "sample_rate": str(config.sample_rate),
        "container": config.container,
    }
    if config.speed is not None:
        params["speed"] = f"{config.speed:g}"
    return f"wss://api.deepgram.com/v2/speak?{urlencode(params)}"


async def _default_ws_connector(url: str, headers: dict[str, str]) -> WsLike:
    """Open an authenticated Deepgram Flux TTS WebSocket connection.

    Official docs: https://developers.deepgram.com/docs/tts-websocket
    """
    return await ws_connect(url, additional_headers=headers)


class DeepgramFluxTtsSession:
    """Persistent Deepgram Flux TTS (/v2/speak) WebSocket for one interview session.

    In Flux TTS, `Flushed` acknowledges closing the input turn and arrives BEFORE the
    synthesized PCM frames; `SpeechMetadata` signals the true end of turn audio.
    Barge-in sends `Interrupt`, which replies with `SpeechInterrupted`.

    Official docs:
    - Turn lifecycle (Flushed vs SpeechMetadata): https://developers.deepgram.com/docs/tts-ws-flush
    - Interrupt: https://developers.deepgram.com/docs/tts-ws-interrupt
    - Close: https://developers.deepgram.com/docs/tts-ws-close
    """

    def __init__(
        self,
        config: DeepgramFluxTtsConfig,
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
        """Return the sliding-window Flush budget guard (20/60s per Deepgram docs)."""
        return self._flush_budget

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def connect(self) -> None:
        """Open the Deepgram Flux TTS WebSocket and record connect latency.

        Official docs: https://developers.deepgram.com/docs/tts-websocket
        """
        url = build_deepgram_flux_speak_url(self._config)
        headers = {"Authorization": f"Token {self._config.api_key}"}
        t0 = time.monotonic()
        try:
            self._ws = await self._connector(url, headers)
        except Exception as exc:
            logger.info("tts_connect_failed engine=flux error=%s", type(exc).__name__)
            raise TtsUnavailableError("Deepgram Flux TTS connection failed") from exc
        self._connect_ms = round(max(0.0, (time.monotonic() - t0) * 1000.0), 2)
        self._closed = False
        logger.info(
            "tts_connected engine=flux voice=%s connect_ms=%.1f",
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
        """Send Speak then Flush in order to close the Flux turn and trigger synthesis.

        Official docs:
        - Speak: https://developers.deepgram.com/docs/tts-ws-speak
        - Flush: https://developers.deepgram.com/docs/tts-ws-flush
        """
        await ws.send(json.dumps({"type": "Speak", "text": text}))
        await ws.send(json.dumps({"type": "Flush"}))
        self._flush_budget.record_flush()

    async def send_speak(self, text: str) -> None:
        """Send Speak + Flush immediately to queue a Flux turn behind any active turn.

        Official Flux docs confirm pending turns queue sequentially on /v2/speak and
        each ends with SpeechMetadata before the next turn begins:
        https://developers.deepgram.com/docs/tts-ws-flush
        """
        cleaned = text.strip()
        if not cleaned:
            return
        if self._ws is None or self._closed:
            if self._pending_chunks == 0:
                logger.info("tts_reconnect engine=flux reason=socket_closed")
                await self._reconnect()
            else:
                raise TtsUnavailableError("Deepgram Flux TTS socket is closed")
        ws = self._ws
        if ws is None:
            raise TtsUnavailableError("Deepgram Flux TTS socket is unavailable")
        try:
            await self._send_speak_and_flush(ws, cleaned)
            self._pending_chunks += 1
        except (ConnectionClosed, OSError, RuntimeError) as exc:
            self._ws = None
            self._pending_chunks = 0
            with suppress(Exception):
                await ws.close()
            raise TtsUnavailableError("Deepgram Flux TTS send failed") from exc

    async def recv_chunk(self) -> AsyncIterator[bytes]:
        """Yield raw linear16 PCM frames for the oldest pending turn until SpeechMetadata.

        Note: Flux emits `Flushed` before PCM frames; only `SpeechMetadata` (or
        `SpeechInterrupted`/`Cleared`) ends the turn. Never logs text or audio.

        Official docs: https://developers.deepgram.com/docs/tts-ws-flush
        """
        ws = self._ws
        if ws is None or self._closed:
            self._pending_chunks = 0
            raise TtsUnavailableError("Deepgram Flux TTS socket is unavailable")
        try:
            while True:
                raw_msg = await ws.recv()
                if isinstance(raw_msg, bytes):
                    yield raw_msg
                    continue

                try:
                    msg = _FluxTtsMessage.model_validate_json(raw_msg)
                except Exception:
                    logger.info("tts_parse_error engine=flux")
                    continue

                if msg.type == "SpeechMetadata":
                    self._pending_chunks = max(0, self._pending_chunks - 1)
                    logger.debug(
                        "tts_speech_metadata engine=flux duration_ms=%s",
                        msg.audio_duration_ms,
                    )
                    return
                if msg.type in ("SpeechInterrupted", "Cleared"):
                    self._pending_chunks = 0
                    logger.info("tts_interrupted_during_speak engine=flux type=%s", msg.type)
                    return
                if msg.type in ("Connected", "SpeechStarted", "Flushed", "Metadata"):
                    logger.debug("tts_event engine=flux type=%s", msg.type)
                elif msg.type == "Warning":
                    logger.info("tts_warning engine=flux code=%s", msg.code or "unknown")
                elif msg.type == "Error":
                    logger.info(
                        "tts_server_error engine=flux code=%s",
                        msg.code or "deepgram_error",
                    )
                    raise TtsUnavailableError("Deepgram Flux TTS returned an error message")
        except asyncio.CancelledError:
            raise
        except TtsUnavailableError:
            raise
        except (ConnectionClosed, OSError, RuntimeError) as exc:
            self._ws = None
            self._pending_chunks = 0
            with suppress(Exception):
                await ws.close()
            raise TtsUnavailableError("Deepgram Flux TTS stream failed") from exc

    async def speak(self, text: str) -> AsyncIterator[bytes]:
        """Send text + Flush and yield raw linear16 PCM frames until SpeechMetadata.

        Note: Flux emits `Flushed` before PCM frames; only `SpeechMetadata` (or
        `SpeechInterrupted`/`Cleared`) ends the turn. Never logs text or audio.

        Official docs: https://developers.deepgram.com/docs/tts-ws-flush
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
                    logger.info("tts_reconnect engine=flux reason=retry")
                    await self._reconnect()
                    continue
                raise

    async def clear(self) -> None:
        """Send Interrupt to stop the active Flux turn and drain until SpeechInterrupted.

        Keeps the WebSocket open for subsequent turns.

        Official docs: https://developers.deepgram.com/docs/tts-ws-interrupt
        """
        ws = self._ws
        self._pending_chunks = 0
        if ws is None or self._closed:
            return
        try:
            await ws.send(json.dumps({"type": "Interrupt"}))
        except Exception:
            logger.info("tts_clear_send_failed engine=flux")
            self._ws = None
            return

        drained_bytes = 0
        deadline = time.monotonic() + CLEAR_DRAIN_TIMEOUT_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.info("tts_clear_timeout engine=flux drained_bytes=%d", drained_bytes)
                return
            try:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                logger.info("tts_clear_timeout engine=flux drained_bytes=%d", drained_bytes)
                return
            except (ConnectionClosed, OSError, RuntimeError):
                logger.info("tts_clear_closed engine=flux drained_bytes=%d", drained_bytes)
                self._ws = None
                return

            if isinstance(raw_msg, bytes):
                drained_bytes += len(raw_msg)
                continue

            try:
                msg = _FluxTtsMessage.model_validate_json(raw_msg)
            except Exception:
                continue
            if msg.type in ("SpeechInterrupted", "Cleared", "SpeechMetadata"):
                logger.info(
                    "tts_interrupted engine=flux type=%s drained_bytes=%d",
                    msg.type,
                    drained_bytes,
                )
                return
            if msg.type == "Warning":
                logger.info("tts_warning_during_clear engine=flux code=%s", msg.code or "unknown")

    async def close(self) -> None:
        """Send Close per Deepgram docs and close the Flux TTS WebSocket cleanly.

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
            logger.info("tts_closed engine=flux")
