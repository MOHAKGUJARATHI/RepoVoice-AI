import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Literal, cast

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.voice.turn_timer import TurnTimer
from app.voice.ws_auth import verify_ws_token

logger = logging.getLogger(__name__)

MAX_BINARY_FRAME_BYTES = 64 * 1024
MAX_TEXT_FRAME_BYTES = 4 * 1024
MAX_TURN_BUFFER_BYTES = 10 * 1024 * 1024
IDLE_TIMEOUT_SECONDS = 60.0
MAX_SESSION_SECONDS = 30.0 * 60.0
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class WsLimits:
    """Runtime limits for interview WebSocket sessions."""

    max_binary_frame_bytes: int = MAX_BINARY_FRAME_BYTES
    max_text_frame_bytes: int = MAX_TEXT_FRAME_BYTES
    max_turn_buffer_bytes: int = MAX_TURN_BUFFER_BYTES
    idle_timeout_seconds: float = IDLE_TIMEOUT_SECONDS
    max_session_seconds: float = MAX_SESSION_SECONDS


class ClientMessage(BaseModel):
    """Supported client JSON control frame."""

    type: Literal["start", "end_of_speech", "end"]


class SessionRegistry:
    """Tracks active WebSocket sessions so each session_id has at most one connection."""

    def __init__(self) -> None:
        self._active: set[str] = set()
        self._lock = asyncio.Lock()

    async def acquire(self, session_id: str) -> bool:
        """Register session_id if inactive; return False if already active."""
        async with self._lock:
            if session_id in self._active:
                return False
            self._active.add(session_id)
            return True

    async def release(self, session_id: str) -> None:
        """Unregister session_id when its WebSocket closes."""
        async with self._lock:
            self._active.discard(session_id)

    def clear(self) -> None:
        """Clear all active sessions (intended for test isolation)."""
        self._active.clear()


default_session_registry = SessionRegistry()
default_ws_limits = WsLimits()


def _origin_matches(origin: str | None, expected_origin: str) -> bool:
    if origin is None:
        return False
    return origin.strip().rstrip("/") == expected_origin.strip().rstrip("/")


async def handle_interview_ws(
    websocket: WebSocket,
    session_id: str,
    settings: Settings,
    registry: SessionRegistry = default_session_registry,
    limits: WsLimits = default_ws_limits,
) -> None:
    """Authenticate and serve one interview voice WebSocket session."""
    secret = (
        settings.service_token.get_secret_value().strip()
        if settings.service_token is not None
        else ""
    )
    token = websocket.query_params.get("token", "")
    origin = websocket.headers.get("origin")

    if not _SESSION_ID_RE.match(session_id):
        logger.info("ws_rejected session_id=%s reason=invalid_session_id", session_id)
        await websocket.close(code=1008)
        return

    if not secret:
        logger.info("ws_rejected session_id=%s reason=missing_service_token", session_id)
        await websocket.close(code=1008)
        return

    if not _origin_matches(origin, settings.client_origin):
        logger.info("ws_rejected session_id=%s reason=bad_origin", session_id)
        await websocket.close(code=1008)
        return

    if not verify_ws_token(token=token, session_id=session_id, secret=secret):
        logger.info("ws_rejected session_id=%s reason=bad_token", session_id)
        await websocket.close(code=1008)
        return

    if not await registry.acquire(session_id):
        logger.info("ws_rejected session_id=%s reason=duplicate_session", session_id)
        await websocket.close(code=1008)
        return

    session_start = time.monotonic()
    try:
        await websocket.accept()
        logger.info("ws_connected session_id=%s", session_id)

        audio_frames: list[bytes] = []
        buffered_bytes = 0

        while True:
            elapsed_s = time.monotonic() - session_start
            remaining_s = limits.max_session_seconds - elapsed_s
            if remaining_s <= 0:
                logger.info("ws_session_limit session_id=%s", session_id)
                await websocket.close(code=1000)
                break

            wait_timeout = min(limits.idle_timeout_seconds, remaining_s)
            try:
                raw_msg = cast(
                    dict[str, object],
                    await asyncio.wait_for(websocket.receive(), timeout=wait_timeout),
                )
            except TimeoutError:
                logger.info("ws_idle_timeout session_id=%s", session_id)
                await websocket.close(code=1000)
                break

            msg_type = raw_msg.get("type")
            if msg_type == "websocket.disconnect":
                logger.info("ws_client_disconnect session_id=%s", session_id)
                break

            raw_bytes = raw_msg.get("bytes")
            if isinstance(raw_bytes, bytes):
                frame_len = len(raw_bytes)
                if frame_len > limits.max_binary_frame_bytes:
                    logger.info(
                        "ws_frame_rejected session_id=%s kind=binary bytes=%d",
                        session_id,
                        frame_len,
                    )
                    await websocket.close(code=1009)
                    break
                if buffered_bytes + frame_len > limits.max_turn_buffer_bytes:
                    logger.info(
                        "ws_buffer_exceeded session_id=%s buffered_bytes=%d frame_bytes=%d",
                        session_id,
                        buffered_bytes,
                        frame_len,
                    )
                    await websocket.close(code=1009)
                    break
                audio_frames.append(raw_bytes)
                buffered_bytes += frame_len
                continue

            raw_text = raw_msg.get("text")
            if isinstance(raw_text, str):
                text_bytes = len(raw_text.encode("utf-8"))
                if text_bytes > limits.max_text_frame_bytes:
                    logger.info(
                        "ws_frame_rejected session_id=%s kind=text bytes=%d",
                        session_id,
                        text_bytes,
                    )
                    await websocket.close(code=1009)
                    break
                try:
                    parsed_json = json.loads(raw_text)
                    client_msg = ClientMessage.model_validate(parsed_json)
                except (json.JSONDecodeError, ValidationError):
                    logger.info("ws_invalid_message session_id=%s", session_id)
                    await websocket.close(code=1008)
                    break

                if client_msg.type == "start":
                    audio_frames.clear()
                    buffered_bytes = 0
                    logger.info("ws_start session_id=%s", session_id)
                    await websocket.send_json({"type": "status", "state": "listening"})
                elif client_msg.type == "end_of_speech":
                    timer = TurnTimer()
                    timer.mark_end_of_speech()
                    frame_count = len(audio_frames)
                    total_bytes = buffered_bytes
                    logger.info(
                        "ws_end_of_speech session_id=%s frames=%d bytes=%d",
                        session_id,
                        frame_count,
                        total_bytes,
                    )
                    await websocket.send_json({"type": "status", "state": "thinking"})
                    await websocket.send_json({"type": "status", "state": "speaking"})

                    for idx, frame in enumerate(audio_frames):
                        if idx == 0:
                            timer.mark_first_audio_sent()
                        await websocket.send_bytes(frame)

                    logger.info(
                        "ws_loopback_sent session_id=%s frames=%d bytes=%d",
                        session_id,
                        frame_count,
                        total_bytes,
                    )
                    await websocket.send_json(timer.to_latency_payload())
                    audio_frames.clear()
                    buffered_bytes = 0
                    await websocket.send_json({"type": "status", "state": "listening"})
                elif client_msg.type == "end":
                    logger.info("ws_end session_id=%s", session_id)
                    await websocket.close(code=1000)
                    break
    except WebSocketDisconnect:
        logger.info("ws_disconnected session_id=%s", session_id)
    finally:
        await registry.release(session_id)
