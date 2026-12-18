from typing import cast

import httpx
from fastapi.testclient import TestClient

from app.main import app


def test_health_returns_ok() -> None:
    """GET /health returns expected service status payload."""
    # Starlette's TYPE_CHECKING branch imports httpx2, which is not installed here.
    client = cast(httpx.Client, TestClient(app))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "ai-service"}
