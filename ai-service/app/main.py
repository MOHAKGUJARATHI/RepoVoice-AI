import hmac
import re
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.builder.schemas import QuestionGraph
from app.config import Settings, get_settings
from app.ingest.resume_parser import (
    MAX_PDF_BYTES,
    FilteredLink,
    RepoCandidate,
    ResumeValidationError,
    scan_resume,
)
from app.interview.controller import load_interview_graph
from app.jobs.runner import BuildSubmitError, JobRunner
from app.jobs.store import BuildJobView, GraphStore, JobStore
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


class CreateBuildJobResponse(BaseModel):
    """HTTP 202 response payload for POST /build-jobs."""

    job_id: str


class CreateInterviewSessionRequest(BaseModel):
    """Request body for POST /interview-sessions."""

    job_id: str


class CreateInterviewSessionResponse(BaseModel):
    """Response payload for POST /interview-sessions."""

    session_id: str
    expires_in_s: int


class JobRuntime:
    """In-memory runtime bundle holding job store, graph store, and runner."""

    def __init__(self, settings: Settings) -> None:
        self.job_store = JobStore(ttl_s=settings.build_job_ttl_s)
        self.graph_store = GraphStore(ttl_s=settings.session_graph_ttl_s)
        self.runner = JobRunner(settings, self.job_store, self.graph_store)


def get_job_runtime(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> JobRuntime:
    """Return the app-scoped in-memory JobRuntime (lazily initialized for tests)."""
    existing: JobRuntime | None = getattr(request.app.state, "job_runtime", None)
    if existing is None:
        existing = JobRuntime(settings)
        request.app.state.job_runtime = existing
    return existing


def get_ws_job_runtime(
    websocket: WebSocket,
    settings: Annotated[Settings, Depends(get_settings)],
) -> JobRuntime:
    """Return the app-scoped JobRuntime inside WebSocket endpoints."""
    existing: JobRuntime | None = getattr(websocket.app.state, "job_runtime", None)
    if existing is None:
        existing = JobRuntime(settings)
        websocket.app.state.job_runtime = existing
    return existing


def require_dev_loopback(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Allow /dev/* endpoints only when DEV_TOKEN_ENDPOINT=true and client is loopback."""
    if not settings.dev_token_endpoint:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    client_host = request.client.host if request.client is not None else ""
    if client_host not in _LOCALHOST_HOSTS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Dev endpoints are restricted to localhost",
        )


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
    settings = get_settings()
    runtime = JobRuntime(settings)
    target_app.state.job_runtime = runtime
    runtime.runner.start()
    yield
    await runtime.runner.stop()
    llm_chain: LlmChain | None = getattr(target_app.state, "llm_chain", None)
    if llm_chain is not None:
        await llm_chain.aclose()
        target_app.state.llm_chain = None


install_access_log_redaction()
app = FastAPI(title="RepoVoice AI Service", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_settings().client_origin],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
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


async def _handle_scan_resume(file: UploadFile) -> ScanResumeResponse:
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


async def _handle_create_build_job(
    *,
    file: UploadFile,
    repo_url: str | None,
    project: str | None,
    consent: bool,
    replay: bool,
    allow_replay: bool,
    runtime: JobRuntime,
) -> CreateBuildJobResponse:
    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    try:
        job = runtime.runner.submit(
            resume_bytes=pdf_bytes,
            repo_url=repo_url,
            project=project,
            consent=consent,
            replay=replay,
            allow_replay=allow_replay,
        )
    except BuildSubmitError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.error_code) from exc
    return CreateBuildJobResponse(job_id=job.id)


def _handle_get_build_job(job_id: str, runtime: JobRuntime) -> BuildJobView:
    view = runtime.job_store.view(job_id)
    if view is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found")
    return view


def _handle_delete_build_job(job_id: str, runtime: JobRuntime) -> Response:
    existed = runtime.runner.cancel(job_id)
    runtime.graph_store.purge_job(job_id, job_store=runtime.job_store)
    if not existed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _handle_create_interview_session(
    body: CreateInterviewSessionRequest,
    runtime: JobRuntime,
) -> CreateInterviewSessionResponse:
    job = runtime.job_store.get(body.job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job_not_found")
    if job.status != "done":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="job_not_ready",
        )
    entry = runtime.graph_store.create_session(body.job_id)
    if entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="graph_not_found")
    return CreateInterviewSessionResponse(
        session_id=entry.session_id,
        expires_in_s=int(runtime.graph_store.ttl_s),
    )


def _handle_delete_interview_session(session_id: str, runtime: JobRuntime) -> Response:
    if not runtime.graph_store.delete_session(session_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get(
    "/dev/ws-token",
    response_model=DevWsTokenResponse,
    dependencies=[Depends(require_dev_loopback)],
)
async def dev_ws_token(
    settings: Annotated[Settings, Depends(get_settings)],
    session_id: Annotated[str, Query(min_length=1, max_length=64)],
) -> DevWsTokenResponse:
    """Mint a single-use WS token for local dev voice testing (removed in T1.2)."""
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
    return await _handle_scan_resume(file)


@app.post(
    "/build-jobs",
    response_model=CreateBuildJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_service_token)],
)
async def create_build_job_endpoint(
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
    file: Annotated[UploadFile, File(...)],
    repo_url: Annotated[str | None, Form()] = None,
    project: Annotated[str | None, Form()] = None,
    consent: Annotated[bool, Form()] = False,
) -> CreateBuildJobResponse:
    """Queue an in-memory Question Graph build job (service-token protected)."""
    return await _handle_create_build_job(
        file=file,
        repo_url=repo_url,
        project=project,
        consent=consent,
        replay=False,
        allow_replay=False,
        runtime=runtime,
    )


@app.get(
    "/build-jobs/{job_id}",
    response_model=BuildJobView,
    dependencies=[Depends(verify_service_token)],
)
async def get_build_job_endpoint(
    job_id: str,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> BuildJobView:
    """Return safe status/progress/summary for a build job (no questions/snippets)."""
    return _handle_get_build_job(job_id, runtime)


@app.delete(
    "/build-jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(verify_service_token)],
)
async def delete_build_job_endpoint(
    job_id: str,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> Response:
    """Cancel and purge a build job, its graph, and any attached resume bytes."""
    return _handle_delete_build_job(job_id, runtime)


@app.post(
    "/interview-sessions",
    response_model=CreateInterviewSessionResponse,
    dependencies=[Depends(verify_service_token)],
)
async def create_interview_session_endpoint(
    body: CreateInterviewSessionRequest,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> CreateInterviewSessionResponse:
    """Create an in-memory interview session bound to a completed build job."""
    return _handle_create_interview_session(body, runtime)


@app.delete(
    "/interview-sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(verify_service_token)],
)
async def delete_interview_session_endpoint(
    session_id: str,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> Response:
    """Purge an in-memory session graph."""
    return _handle_delete_interview_session(session_id, runtime)


# Dev-only lobby endpoints (gated by DEV_TOKEN_ENDPOINT=true and loopback client check).
@app.post(
    "/dev/scan-resume",
    response_model=ScanResumeResponse,
    dependencies=[Depends(require_dev_loopback)],
)
async def dev_scan_resume_endpoint(
    file: Annotated[UploadFile, File(...)],
) -> ScanResumeResponse:
    """Dev-only resume scan endpoint without X-Service-Token."""
    return await _handle_scan_resume(file)


@app.post(
    "/dev/build-jobs",
    response_model=CreateBuildJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_dev_loopback)],
)
async def dev_create_build_job_endpoint(
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
    file: Annotated[UploadFile, File(...)],
    repo_url: Annotated[str | None, Form()] = None,
    project: Annotated[str | None, Form()] = None,
    consent: Annotated[bool, Form()] = False,
    replay: Annotated[bool, Form()] = False,
) -> CreateBuildJobResponse:
    """Dev-only build job submit endpoint supporting optional replay=true."""
    return await _handle_create_build_job(
        file=file,
        repo_url=repo_url,
        project=project,
        consent=consent,
        replay=replay,
        allow_replay=True,
        runtime=runtime,
    )


@app.get(
    "/dev/build-jobs/{job_id}",
    response_model=BuildJobView,
    dependencies=[Depends(require_dev_loopback)],
)
async def dev_get_build_job_endpoint(
    job_id: str,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> BuildJobView:
    """Dev-only build job status endpoint."""
    return _handle_get_build_job(job_id, runtime)


@app.delete(
    "/dev/build-jobs/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_dev_loopback)],
)
async def dev_delete_build_job_endpoint(
    job_id: str,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> Response:
    """Dev-only cancel/purge endpoint for a build job."""
    return _handle_delete_build_job(job_id, runtime)


@app.post(
    "/dev/interview-sessions",
    response_model=CreateInterviewSessionResponse,
    dependencies=[Depends(require_dev_loopback)],
)
async def dev_create_interview_session_endpoint(
    body: CreateInterviewSessionRequest,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> CreateInterviewSessionResponse:
    """Dev-only session creation endpoint."""
    return _handle_create_interview_session(body, runtime)


@app.delete(
    "/dev/interview-sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_dev_loopback)],
)
async def dev_delete_interview_session_endpoint(
    session_id: str,
    runtime: Annotated[JobRuntime, Depends(get_job_runtime)],
) -> Response:
    """Dev-only session purge endpoint."""
    return _handle_delete_interview_session(session_id, runtime)


def build_stt_factory(
    settings: Settings,
    *,
    session_graph: QuestionGraph | None = None,
) -> SttSessionFactory | None:
    """Build Deepgram STT factory using session_graph keyterms when provided."""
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
        active_graph = session_graph
        if active_graph is None:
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


def get_stt_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> SttSessionFactory | None:
    """Return Deepgram STT factory when DEEPGRAM_API_KEY and STT_MODEL are configured."""
    return build_stt_factory(settings)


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
    runtime: Annotated[JobRuntime, Depends(get_ws_job_runtime)],
    llm_chain: Annotated[LlmChainProtocol | None, Depends(get_llm_chain)],
    tts_factory: Annotated[TtsSessionFactory | None, Depends(get_tts_factory)],
    tts_fallback_factory: Annotated[
        TtsSessionFactory | None, Depends(get_tts_fallback_factory)
    ],
) -> None:
    """Handle live voice WebSocket session for a given interview session_id."""
    session_graph = runtime.graph_store.get_session_graph(session_id)
    stt_factory = build_stt_factory(settings, session_graph=session_graph)
    await handle_interview_ws(
        websocket=websocket,
        session_id=session_id,
        settings=settings,
        stt_factory=stt_factory,
        llm_chain=llm_chain,
        tts_factory=tts_factory,
        tts_fallback_factory=tts_fallback_factory,
        interview_graph=session_graph,
    )
