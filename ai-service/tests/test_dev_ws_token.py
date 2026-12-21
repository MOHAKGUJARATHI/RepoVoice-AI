import logging
from typing import cast

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import LogCaptureFixture

from app.config import Settings, get_settings
from app.main import app
from app.voice.ws_auth import UsedTokenStore, verify_ws_token

TEST_SECRET = "dev-token-test-secret"


def _with_settings(settings: Settings) -> httpx.Client:
    app.dependency_overrides[get_settings] = lambda: settings
    return cast(httpx.Client, TestClient(app, client=("127.0.0.1", 50000)))


def test_dev_ws_token_disabled_by_default() -> None:
    """Endpoint returns 404 when DEV_TOKEN_ENDPOINT is false (default)."""
    settings = Settings(service_token=SecretStr(TEST_SECRET), dev_token_endpoint=False)
    try:
        client = _with_settings(settings)
        resp = client.get("/dev/ws-token", params={"session_id": "dev-sess-1"})
        assert resp.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_dev_ws_token_enabled_mints_verifiable_token_and_no_log(
    caplog: LogCaptureFixture,
) -> None:
    """Enabled localhost request returns a valid single-use WS token without logging it."""
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        dev_token_endpoint=True,
        ws_token_ttl_seconds=60,
        client_origin="http://localhost:5173",
    )
    try:
        client = _with_settings(settings)
        with caplog.at_level(logging.DEBUG):
            resp = client.get(
                "/dev/ws-token",
                params={"session_id": "dev-sess-2"},
                headers={"Origin": "http://localhost:5173"},
            )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        token = str(resp.json()["token"])
        assert verify_ws_token(
            token=token,
            session_id="dev-sess-2",
            secret=TEST_SECRET,
            used_tokens=UsedTokenStore(),
        )
        for record in caplog.records:
            assert token not in record.getMessage()
            assert TEST_SECRET not in record.getMessage()
    finally:
        app.dependency_overrides.clear()


def test_dev_ws_token_rejects_non_local_client_and_untrusted_cors() -> None:
    """Non-localhost clients get 403 and untrusted Origin receives no CORS allow header."""
    settings = Settings(
        service_token=SecretStr(TEST_SECRET),
        dev_token_endpoint=True,
        client_origin="http://localhost:5173",
    )
    try:
        app.dependency_overrides[get_settings] = lambda: settings
        remote_client = cast(httpx.Client, TestClient(app, client=("203.0.113.10", 50000)))
        resp = remote_client.get(
            "/dev/ws-token",
            params={"session_id": "dev-sess-3"},
            headers={"Origin": "https://evil.example"},
        )
        assert resp.status_code == 403
        assert resp.headers.get("access-control-allow-origin") is None

        local_client = _with_settings(settings)
        bad_origin = local_client.get(
            "/dev/ws-token",
            params={"session_id": "dev-sess-3"},
            headers={"Origin": "https://evil.example"},
        )
        assert bad_origin.status_code == 200
        assert bad_origin.headers.get("access-control-allow-origin") is None
    finally:
        app.dependency_overrides.clear()
