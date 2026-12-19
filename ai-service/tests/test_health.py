from typing import cast

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings, get_settings
from app.main import app


def test_health_reports_loopback_mode_without_stt_config() -> None:
    """GET /health returns voice_mode='loopback' when STT key/model are unset."""
    # Starlette's TYPE_CHECKING branch imports httpx2, which is not installed here.
    client = cast(httpx.Client, TestClient(app))
    try:
        app.dependency_overrides[get_settings] = lambda: Settings(
            deepgram_api_key=None,
            stt_model=None,
        )
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "service": "ai-service",
            "voice_mode": "loopback",
        }
    finally:
        app.dependency_overrides.clear()


def test_health_reports_stt_mode_when_stt_configured() -> None:
    """GET /health returns voice_mode='stt' when DEEPGRAM_API_KEY and STT_MODEL are set."""
    client = cast(httpx.Client, TestClient(app))
    try:
        app.dependency_overrides[get_settings] = lambda: Settings(
            deepgram_api_key=SecretStr("test-dg-key"),
            stt_model="test-stt-model",
        )
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "service": "ai-service",
            "voice_mode": "stt",
        }
    finally:
        app.dependency_overrides.clear()
