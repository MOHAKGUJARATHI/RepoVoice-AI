import logging
from contextlib import AbstractContextManager
from typing import Any, Protocol, cast

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture
from starlette.testclient import WebSocketDenialResponse, WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from app.config import Settings, get_settings
from app.main import app
from app.voice.ws_auth import default_used_tokens, mint_ws_token
from app.voice.ws_handler import (
    MAX_BINARY_FRAME_BYTES,
    MAX_TEXT_FRAME_BYTES,
    SessionRegistry,
    WsLimits,
    default_session_registry,
    handle_interview_ws,
)

TEST_SECRET = "unit-test-service-secret"
VALID_ORIGIN = "http://localhost:5173"


class _WsTestClient(Protocol):
    def websocket_connect(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> AbstractContextManager[WebSocketTestSession]: ...


def _ws_client(target_app: FastAPI) -> _WsTestClient:
    return cast(_WsTestClient, cast(object, TestClient(target_app)))


def _setup_settings(secret: str | None = TEST_SECRET, origin: str = VALID_ORIGIN) -> None:
    default_session_registry.clear()
    default_used_tokens.clear()
    app.dependency_overrides[get_settings] = lambda: Settings(
        service_token=SecretStr(secret) if secret is not None else None,
        client_origin=origin,
        deepgram_api_key=None,
        stt_model=None,
    )


def test_ws_rejects_bad_token_bad_origin_and_missing_secret() -> None:
    """Handshake is rejected before accept with close code 1008 on auth/origin errors."""
    client = _ws_client(app)
    try:
        _setup_settings(secret=None)
        token = mint_ws_token("s1", TEST_SECRET, 60)
        with (
            pytest.raises((WebSocketDisconnect, WebSocketDenialResponse)),
            client.websocket_connect(
                f"/ws/interview/s1?token={token}",
                headers={"origin": VALID_ORIGIN},
            ),
        ):
            pass

        _setup_settings(secret=TEST_SECRET)
        with (
            pytest.raises((WebSocketDisconnect, WebSocketDenialResponse)),
            client.websocket_connect(
                "/ws/interview/s1?token=bad.token",
                headers={"origin": VALID_ORIGIN},
            ),
        ):
            pass

        with (
            pytest.raises((WebSocketDisconnect, WebSocketDenialResponse)),
            client.websocket_connect(
                f"/ws/interview/s1?token={token}",
                headers={"origin": "http://evil.example.com"},
            ),
        ):
            pass

        with (
            pytest.raises((WebSocketDisconnect, WebSocketDenialResponse)),
            client.websocket_connect(
                f"/ws/interview/s1?token={token}",
            ),
        ):
            pass
    finally:
        app.dependency_overrides.clear()
        default_session_registry.clear()


def test_ws_happy_path_loopback_and_latency(caplog: LogCaptureFixture) -> None:
    """Valid WS session streams PCM, receives loopback audio + latency, and logs no secrets."""
    client = _ws_client(app)
    token = mint_ws_token("sess-happy", TEST_SECRET, 60)
    pcm_frames = [b"\x01\x02" * 320, b"\x03\x04" * 320]

    try:
        _setup_settings()
        with (
            caplog.at_level(logging.DEBUG),
            client.websocket_connect(
                f"/ws/interview/sess-happy?token={token}",
                headers={"origin": VALID_ORIGIN},
            ) as ws,
        ):
            ws.send_json({"type": "start"})
            assert ws.receive_json() == {"type": "status", "state": "listening"}

            for frame in pcm_frames:
                ws.send_bytes(frame)

            ws.send_json({"type": "end_of_speech"})
            assert ws.receive_json() == {"type": "status", "state": "thinking"}
            assert ws.receive_json() == {"type": "status", "state": "speaking"}

            echoed = [ws.receive_bytes(), ws.receive_bytes()]
            assert echoed == pcm_frames

            latency = cast(dict[str, Any], ws.receive_json())
            assert latency["type"] == "latency"
            assert latency["stt_ms"] is None
            assert latency["llm_ms"] is None
            assert latency["tts_ms"] is None
            assert isinstance(latency["total_ms"], float)

            assert ws.receive_json() == {"type": "status", "state": "listening"}
            ws.send_json({"type": "end"})

        for record in caplog.records:
            msg = record.getMessage()
            assert TEST_SECRET not in msg
            assert token not in msg
            assert "\\x01\\x02" not in msg
    finally:
        app.dependency_overrides.clear()
        default_session_registry.clear()


def test_ws_rejects_oversized_binary_and_text_frames() -> None:
    """Frames exceeding 64 KB binary or 4 KB text close the connection with 1009."""
    client = _ws_client(app)
    token_bin = mint_ws_token("sess-big-bin", TEST_SECRET, 60)
    token_txt = mint_ws_token("sess-big-txt", TEST_SECRET, 60)

    try:
        _setup_settings()
        with client.websocket_connect(
            f"/ws/interview/sess-big-bin?token={token_bin}",
            headers={"origin": VALID_ORIGIN},
        ) as ws:
            ws.send_bytes(b"a" * (MAX_BINARY_FRAME_BYTES + 1))
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 1009

        with client.websocket_connect(
            f"/ws/interview/sess-big-txt?token={token_txt}",
            headers={"origin": VALID_ORIGIN},
        ) as ws:
            ws.send_text("x" * (MAX_TEXT_FRAME_BYTES + 1))
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 1009
    finally:
        app.dependency_overrides.clear()
        default_session_registry.clear()


def test_ws_rejects_second_concurrent_connection_for_same_session() -> None:
    """Second simultaneous connection for the same session_id is rejected."""
    client = _ws_client(app)
    token = mint_ws_token("sess-dup", TEST_SECRET, 60)

    try:
        _setup_settings()
        with client.websocket_connect(
            f"/ws/interview/sess-dup?token={token}",
            headers={"origin": VALID_ORIGIN},
        ) as ws1:
            ws1.send_json({"type": "start"})
            assert ws1.receive_json() == {"type": "status", "state": "listening"}

            with (
                pytest.raises((WebSocketDisconnect, WebSocketDenialResponse)),
                client.websocket_connect(
                    f"/ws/interview/sess-dup?token={token}",
                    headers={"origin": VALID_ORIGIN},
                ),
            ):
                pass

        # After the first connection closes, reconnecting with a fresh token succeeds.
        fresh_token = mint_ws_token("sess-dup", TEST_SECRET, 61)
        with client.websocket_connect(
            f"/ws/interview/sess-dup?token={fresh_token}",
            headers={"origin": VALID_ORIGIN},
        ) as ws2:
            ws2.send_json({"type": "start"})
            assert ws2.receive_json() == {"type": "status", "state": "listening"}
            ws2.send_json({"type": "end"})
    finally:
        app.dependency_overrides.clear()
        default_session_registry.clear()
        default_used_tokens.clear()


def test_ws_rejects_reused_token_and_allows_fresh_token() -> None:
    """Reusing a consumed WS token closes with 1008; a fresh token works."""
    client = _ws_client(app)
    token1 = mint_ws_token("sess-once", TEST_SECRET, 60)
    token2 = mint_ws_token("sess-once", TEST_SECRET, 61)

    try:
        _setup_settings()
        with client.websocket_connect(
            f"/ws/interview/sess-once?token={token1}",
            headers={"origin": VALID_ORIGIN},
        ) as ws:
            ws.send_json({"type": "start"})
            assert ws.receive_json() == {"type": "status", "state": "listening"}
            ws.send_json({"type": "end"})

        with (
            pytest.raises((WebSocketDisconnect, WebSocketDenialResponse)),
            client.websocket_connect(
                f"/ws/interview/sess-once?token={token1}",
                headers={"origin": VALID_ORIGIN},
            ),
        ):
            pass

        with client.websocket_connect(
            f"/ws/interview/sess-once?token={token2}",
            headers={"origin": VALID_ORIGIN},
        ) as ws2:
            ws2.send_json({"type": "start"})
            assert ws2.receive_json() == {"type": "status", "state": "listening"}
            ws2.send_json({"type": "end"})
    finally:
        app.dependency_overrides.clear()
        default_session_registry.clear()
        default_used_tokens.clear()


def test_ws_idle_timeout_and_buffer_cap() -> None:
    """Idle timeout and turn buffer cap enforce session safety limits."""
    test_app = FastAPI()
    registry = SessionRegistry()
    limits = WsLimits(
        max_binary_frame_bytes=512,
        max_turn_buffer_bytes=600,
        idle_timeout_seconds=0.05,
    )
    settings = Settings(service_token=SecretStr(TEST_SECRET), client_origin=VALID_ORIGIN)

    @test_app.websocket("/ws/interview/{session_id}")
    async def _ws(websocket: WebSocket, session_id: str) -> None:
        await handle_interview_ws(
            websocket=websocket,
            session_id=session_id,
            settings=settings,
            registry=registry,
            limits=limits,
        )

    client = _ws_client(test_app)
    token_idle = mint_ws_token("sess-idle", TEST_SECRET, 60)
    with client.websocket_connect(
        f"/ws/interview/sess-idle?token={token_idle}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        with pytest.raises(WebSocketDisconnect) as exc_idle:
            ws.receive_json()
        assert exc_idle.value.code == 1000

    token_cap = mint_ws_token("sess-cap", TEST_SECRET, 60)
    with client.websocket_connect(
        f"/ws/interview/sess-cap?token={token_cap}",
        headers={"origin": VALID_ORIGIN},
    ) as ws:
        ws.send_bytes(b"a" * 400)
        ws.send_bytes(b"b" * 300)
        with pytest.raises(WebSocketDisconnect) as exc_cap:
            ws.receive_json()
        assert exc_cap.value.code == 1009
