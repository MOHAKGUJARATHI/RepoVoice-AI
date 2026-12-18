from fastapi import FastAPI
from pydantic import BaseModel

from app.config import get_settings


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    service: str


app = FastAPI(title="RepoVoice AI Service")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return service liveness status."""
    _ = get_settings()
    return HealthResponse(status="ok", service="ai-service")
