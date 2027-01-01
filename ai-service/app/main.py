import hmac
import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.ingest.resume_parser import (
    MAX_PDF_BYTES,
    FilteredLink,
    RepoCandidate,
    ResumeValidationError,
    scan_resume,
)
from app.interview.controller import load_interview_graph
from app.log_filters import install_access_log_redaction
from app.voice.llm_client import LlmChain, build_llm_chain_entries
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE
from app.voice.stt_stream import DeepgramSttConfig, DeepgramSttSession, SttSessionFactory
from app.voice.stt_vocab import build_keyterms, build_session_keyterms, extract_node_keyterms
from app.voice.tts_base import TtsSessionFactory
from app.voice.tts_flux import DeepgramFluxTtsConfig, DeepgramFluxTtsSession
from app.voice.tts_stream import DeepgramTtsConfig, DeepgramTtsSession
from app.voice.ws_auth import mint_ws_token
from app.voice.ws_handler import LlmChainProtocol, handle_interview_ws

_DEV_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LOCALHOST_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1"})


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    service: str
    voice_mode: Literal["loopback", "stt"]


class ScanResumeResponse(BaseModel):
    """HTTP response payload for POST /scan-resume."""

    repo_candidates: list[RepoCandidate]
    filtered_out: list[FilteredLink]
    page_count: int
    char_count: int


class DevWsTokenResponse(BaseModel):
    """HTTP response payload for GET /dev/ws-token (dev only)."""

    token: str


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


@asynccontextmanager
async def _lifespan(target_app: FastAPI) -> AsyncGenerator[None]:
    install_access_log_redaction()
    # Fail fast at startup if TTS_ENGINE / TTS_VOICE / TTS_FALLBACK_VOICE / TTS_SPEED are invalid.
    get_settings()
    yield
    llm_chain: LlmChain | None = getattr(target_app.state, "llm_chain", None)
    if llm_chain is not None:
        await llm_chain.aclose()
        target_app.state.llm_chain = None


install_access_log_redaction()
app = FastAPI(title="RepoVoice AI Service", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_settings().client_origin],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Return service liveness status and active voice mode."""
    voice_mode: Literal["loopback", "stt"] = (
        "stt" if get_stt_factory(settings) is not None else "loopback"
    )
    return HealthResponse(status="ok", service="ai-service", voice_mode=voice_mode)


@app.get("/dev/ws-token", response_model=DevWsTokenResponse)
async def dev_ws_token(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    session_id: Annotated[str, Query(min_length=1, max_length=64)],
) -> DevWsTokenResponse:
    """Mint a single-use WS token for local dev voice testing (removed in T1.2)."""
    if not settings.dev_token_endpoint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    client_host = request.client.host if request.client is not None else ""
    if client_host not in _LOCALHOST_HOSTS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Dev token endpoint is restricted to localhost",
        )

    if not _DEV_SESSION_ID_RE.match(session_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id",
        )

    secret = (
        settings.service_token.get_secret_value().strip()
        if settings.service_token is not None
        else ""
    )
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SERVICE_TOKEN is not configured",
        )

    token = mint_ws_token(
        session_id=session_id,
        secret=secret,
        ttl_seconds=settings.ws_token_ttl_seconds,
    )
    return DevWsTokenResponse(token=token)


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


def get_stt_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> SttSessionFactory | None:
    """Return Deepgram STT factory when DEEPGRAM_API_KEY and STT_MODEL are configured."""
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    model = settings.stt_model.strip() if settings.stt_model is not None else ""
    if not api_key or not model:
        return None
    language = settings.stt_language.strip() if settings.stt_language is not None else ""
    keyterms: tuple[str, ...] = ()
    if settings.stt_keyterms_enabled:
        active_graph, _err = load_interview_graph(settings.interview_graph_path)
        if active_graph is not None:
            keyterms = tuple(build_session_keyterms(active_graph))
        else:
            keyterms = tuple(build_keyterms(extract_node_keyterms(SAMPLE_WEBHOOK_NODE)))
    config = DeepgramSttConfig(
        api_key=api_key,
        model=model,
        language=language or None,
        endpointing_ms=settings.stt_endpointing_ms,
        utterance_end_ms=settings.stt_utterance_end_ms,
        keyterms=keyterms,
        smart_format=settings.stt_smart_format,
    )
    return lambda: DeepgramSttSession(config)


def get_llm_chain(
    settings: Annotated[Settings, Depends(get_settings)],
) -> LlmChainProtocol | None:
    """Return shared LlmChain when at least one LLM model+key pair is configured."""
    entries = build_llm_chain_entries(settings)
    if not entries:
        return None
    existing: LlmChain | None = getattr(app.state, "llm_chain", None)
    if existing is None or existing.entries != entries:
        existing = LlmChain(
            entries=entries,
            first_token_timeout_ms=settings.llm_first_token_timeout_ms,
        )
        app.state.llm_chain = existing
    return existing


def get_tts_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> TtsSessionFactory | None:
    """Return active Deepgram TTS factory (Flux or Aura) when key and voice are configured."""
    if settings.tts_provider.strip().lower() != "deepgram":
        return None
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    voice = settings.tts_voice.strip() if settings.tts_voice is not None else ""
    if not api_key or not voice:
        return None
    if settings.tts_engine == "flux":
        flux_config = DeepgramFluxTtsConfig(
            api_key=api_key,
            voice=voice,
            sample_rate=settings.tts_sample_rate,
            speed=settings.tts_speed,
        )
        return lambda: DeepgramFluxTtsSession(flux_config)
    aura_config = DeepgramTtsConfig(
        api_key=api_key,
        voice=voice,
        sample_rate=settings.tts_sample_rate,
        speed=settings.tts_speed,
    )
    return lambda: DeepgramTtsSession(aura_config)


def get_tts_fallback_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> TtsSessionFactory | None:
    """Return Aura fallback factory when Flux is active and TTS_FALLBACK_VOICE is set."""
    if settings.tts_provider.strip().lower() != "deepgram":
        return None
    if settings.tts_engine != "flux":
        return None
    api_key = (
        settings.deepgram_api_key.get_secret_value().strip()
        if settings.deepgram_api_key is not None
        else ""
    )
    fallback_voice = (
        settings.tts_fallback_voice.strip() if settings.tts_fallback_voice is not None else ""
    )
    if not api_key or not fallback_voice:
        return None
    fb_config = DeepgramTtsConfig(
        api_key=api_key,
        voice=fallback_voice,
        sample_rate=settings.tts_sample_rate,
        speed=settings.tts_speed,
    )
    return lambda: DeepgramTtsSession(fb_config)


@app.websocket("/ws/interview/{session_id}")
async def interview_ws_endpoint(
    websocket: WebSocket,
    session_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
    stt_factory: Annotated[SttSessionFactory | None, Depends(get_stt_factory)],
    llm_chain: Annotated[LlmChainProtocol | None, Depends(get_llm_chain)],
    tts_factory: Annotated[TtsSessionFactory | None, Depends(get_tts_factory)],
    tts_fallback_factory: Annotated[
        TtsSessionFactory | None, Depends(get_tts_fallback_factory)
    ],
) -> None:
    """Handle live voice WebSocket session for a given interview session_id."""
    await handle_interview_ws(
        websocket=websocket,
        session_id=session_id,
        settings=settings,
        stt_factory=stt_factory,
        llm_chain=llm_chain,
        tts_factory=tts_factory,
        tts_fallback_factory=tts_fallback_factory,
    )
