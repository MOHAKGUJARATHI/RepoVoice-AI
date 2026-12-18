import hmac
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, WebSocket, status
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.ingest.resume_parser import (
    MAX_PDF_BYTES,
    FilteredLink,
    RepoCandidate,
    ResumeValidationError,
    scan_resume,
)
from app.voice.ws_handler import handle_interview_ws


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    service: str


class ScanResumeResponse(BaseModel):
    """HTTP response payload for POST /scan-resume."""

    repo_candidates: list[RepoCandidate]
    filtered_out: list[FilteredLink]
    page_count: int
    char_count: int


def verify_service_token(
    settings: Annotated[Settings, Depends(get_settings)],
    x_service_token: Annotated[str | None, Header()] = None,
) -> None:
    """Validate internal X-Service-Token header against configured SERVICE_TOKEN."""
    configured = (
        settings.service_token.get_secret_value().strip()
        if settings.service_token is not None
        else ""
    )
    if not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SERVICE_TOKEN is not configured",
        )
    if x_service_token is None or not hmac.compare_digest(x_service_token, configured):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing service token",
        )


app = FastAPI(title="RepoVoice AI Service")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return service liveness status."""
    _ = get_settings()
    return HealthResponse(status="ok", service="ai-service")


@app.post(
    "/scan-resume",
    response_model=ScanResumeResponse,
    dependencies=[Depends(verify_service_token)],
)
async def scan_resume_endpoint(
    file: Annotated[UploadFile, File(...)],
) -> ScanResumeResponse:
    """Scan an uploaded resume PDF for normalized GitHub repository candidates."""
    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    try:
        result = scan_resume(pdf_bytes)
    except ResumeValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return ScanResumeResponse(
        repo_candidates=result.repo_candidates,
        filtered_out=result.filtered_out,
        page_count=result.page_count,
        char_count=result.char_count,
    )


@app.websocket("/ws/interview/{session_id}")
async def interview_ws_endpoint(
    websocket: WebSocket,
    session_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Handle live voice WebSocket session for a given interview session_id."""
    await handle_interview_ws(websocket=websocket, session_id=session_id, settings=settings)
