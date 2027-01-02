"""In-memory asyncio-safe BuildJob, JobStore, and GraphStore with TTL purge."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.builder.schemas import (
    BuilderStats,
    CrossCheckSummary,
    QuestionGraph,
    SecretWarningSummary,
    SourceMode,
)

logger = logging.getLogger(__name__)

JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]
MAX_JOB_TOPICS = 10


def _empty_stage_timings() -> dict[str, float]:
    return {}


def _empty_str_list() -> list[str]:
    return []


def _empty_warnings() -> list[SecretWarningSummary]:
    return []


def _empty_cross_checks() -> list[CrossCheckSummary]:
    return []


@dataclass
class BuildJob:
    """In-memory build job record; resume_bytes is cleared once job terminates or expires."""

    id: str
    status: JobStatus = "queued"
    stage: str = "queued"
    stage_done: int = 0
    stage_total: int = 1
    stage_timings: dict[str, float] = field(default_factory=_empty_stage_timings)
    stage_started_at: float | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    error_code: str | None = None
    fallback_reason: str | None = None
    mode: SourceMode | None = None
    project_name: str | None = None
    node_count: int = 0
    topics: list[str] = field(default_factory=_empty_str_list)
    warnings: list[SecretWarningSummary] = field(default_factory=_empty_warnings)
    cross_check: list[CrossCheckSummary] = field(default_factory=_empty_cross_checks)
    stats: BuilderStats | None = None
    resume_bytes: bytes | None = None
    cancel_requested: bool = False
    expires_at: float = 0.0

    def release_resume(self) -> None:
        """Drop raw resume bytes immediately so they are never retained after completion."""
        self.resume_bytes = None


class BuildJobView(BaseModel):
    """Public status payload returned by GET /build-jobs/{job_id} (no questions/snippets/resume)."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: JobStatus
    stage: str
    stage_done: int
    stage_total: int
    stage_timings: dict[str, float]
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_s: float
    error_code: str | None = None
    fallback_reason: str | None = None
    mode: SourceMode | None = None
    project_name: str | None = None
    node_count: int
    topics: list[str]
    warnings: list[SecretWarningSummary]
    cross_check: list[CrossCheckSummary]
    stats: BuilderStats | None = None


def build_job_view(job: BuildJob, now: float) -> BuildJobView:
    """Project an internal BuildJob into the safe public view (concepts only, no questions)."""
    end_ts = job.finished_at if job.finished_at is not None else now
    elapsed_s = round(max(0.0, end_ts - job.created_at), 2)
    return BuildJobView(
        job_id=job.id,
        status=job.status,
        stage=job.stage,
        stage_done=job.stage_done,
        stage_total=job.stage_total,
        stage_timings=dict(job.stage_timings),
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        elapsed_s=elapsed_s,
        error_code=job.error_code,
        fallback_reason=job.fallback_reason,
        mode=job.mode,
        project_name=job.project_name,
        node_count=job.node_count,
        topics=list(job.topics[:MAX_JOB_TOPICS]),
        warnings=list(job.warnings),
        cross_check=list(job.cross_check),
        stats=job.stats,
    )


@dataclass
class SessionGraphEntry:
    """In-memory session binding pointing to a built QuestionGraph with expiry."""

    session_id: str
    job_id: str
    graph: QuestionGraph
    created_at: float
    expires_at: float


class JobStore:
    """In-memory store of BuildJob records with injectable clock and TTL expiry."""

    def __init__(
        self,
        *,
        ttl_s: float = 7200.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_s = max(1.0, float(ttl_s))
        self._clock = clock if clock is not None else time.monotonic
        self._jobs: dict[str, BuildJob] = {}
        self._lock = asyncio.Lock()

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    def now(self) -> float:
        return self._clock()

    def _purge_expired_unlocked(self, now: float) -> int:
        expired = [jid for jid, job in self._jobs.items() if now >= job.expires_at]
        for jid in expired:
            job = self._jobs.pop(jid)
            job.release_resume()
            logger.info("job_expired job_id=%s status=%s", jid, job.status)
        return len(expired)

    def create_job(self, resume_bytes: bytes) -> BuildJob:
        """Create and register a new queued BuildJob with a uuid4 hex id."""
        now = self._clock()
        self._purge_expired_unlocked(now)
        job_id = uuid.uuid4().hex
        job = BuildJob(
            id=job_id,
            status="queued",
            stage="queued",
            stage_done=0,
            stage_total=1,
            created_at=now,
            stage_started_at=now,
            resume_bytes=resume_bytes,
            expires_at=now + self._ttl_s,
        )
        self._jobs[job_id] = job
        logger.info("job_created job_id=%s", job_id)
        return job

    def get(self, job_id: str) -> BuildJob | None:
        """Return a live BuildJob by id (purges expired jobs on access)."""
        now = self._clock()
        self._purge_expired_unlocked(now)
        return self._jobs.get(job_id)

    def view(self, job_id: str) -> BuildJobView | None:
        """Return the safe public view of a BuildJob, or None if missing/expired."""
        job = self.get(job_id)
        if job is None:
            return None
        return build_job_view(job, self._clock())

    def queued_count(self) -> int:
        self._purge_expired_unlocked(self._clock())
        return sum(1 for job in self._jobs.values() if job.status == "queued")

    def delete(self, job_id: str) -> bool:
        """Remove a job and clear any retained resume bytes."""
        job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        job.release_resume()
        logger.info("job_purged job_id=%s", job_id)
        return True

    def purge_expired(self) -> int:
        """Synchronously purge all expired jobs and return the count removed."""
        return self._purge_expired_unlocked(self._clock())

    async def purge_expired_async(self) -> int:
        """Asyncio-safe TTL purge helper for periodic sweep tasks."""
        async with self._lock:
            return self._purge_expired_unlocked(self._clock())


class GraphStore:
    """In-memory store mapping job_id -> QuestionGraph and session_id -> SessionGraphEntry."""

    def __init__(
        self,
        *,
        ttl_s: float = 7200.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_s = max(1.0, float(ttl_s))
        self._clock = clock if clock is not None else time.monotonic
        self._job_graphs: dict[str, tuple[QuestionGraph, float]] = {}
        self._sessions: dict[str, SessionGraphEntry] = {}
        self._lock = asyncio.Lock()

    @property
    def ttl_s(self) -> float:
        return self._ttl_s

    def _purge_expired_unlocked(self, now: float) -> int:
        removed = 0
        exp_jobs = [jid for jid, (_g, exp) in self._job_graphs.items() if now >= exp]
        for jid in exp_jobs:
            self._job_graphs.pop(jid, None)
            removed += 1
        exp_sessions = [sid for sid, entry in self._sessions.items() if now >= entry.expires_at]
        for sid in exp_sessions:
            self._sessions.pop(sid, None)
            removed += 1
            logger.info("session_graph_expired session_id=%s", sid)
        return removed

    def put_job_graph(self, job_id: str, graph: QuestionGraph) -> None:
        """Store a completed QuestionGraph keyed by job_id until TTL."""
        now = self._clock()
        self._purge_expired_unlocked(now)
        self._job_graphs[job_id] = (graph, now + self._ttl_s)

    def get_job_graph(self, job_id: str) -> QuestionGraph | None:
        """Return the built QuestionGraph for a job_id, or None if missing/expired."""
        self._purge_expired_unlocked(self._clock())
        entry = self._job_graphs.get(job_id)
        return entry[0] if entry is not None else None

    def create_session(self, job_id: str) -> SessionGraphEntry | None:
        """Create a live interview session bound to a completed job's QuestionGraph."""
        now = self._clock()
        self._purge_expired_unlocked(now)
        job_entry = self._job_graphs.get(job_id)
        if job_entry is None:
            return None
        graph, _job_exp = job_entry
        session_id = uuid.uuid4().hex
        entry = SessionGraphEntry(
            session_id=session_id,
            job_id=job_id,
            graph=graph,
            created_at=now,
            expires_at=now + self._ttl_s,
        )
        self._sessions[session_id] = entry
        logger.info("session_created session_id=%s job_id=%s", session_id, job_id)
        return entry

    def get_session_graph(self, session_id: str) -> QuestionGraph | None:
        """Look up a live QuestionGraph by session_id (returns None if missing/expired)."""
        self._purge_expired_unlocked(self._clock())
        entry = self._sessions.get(session_id)
        return entry.graph if entry is not None else None

    def delete_session(self, session_id: str) -> bool:
        """Remove a session graph entry."""
        removed = self._sessions.pop(session_id, None) is not None
        if removed:
            logger.info("session_purged session_id=%s", session_id)
        return removed

    def purge_job(self, job_id: str, job_store: JobStore | None = None) -> None:
        """Remove a job's graph, any sessions referencing it, and optionally its BuildJob."""
        self._job_graphs.pop(job_id, None)
        sids = [sid for sid, entry in self._sessions.items() if entry.job_id == job_id]
        for sid in sids:
            self._sessions.pop(sid, None)
            logger.info("session_purged session_id=%s job_id=%s", sid, job_id)
        if job_store is not None:
            job_store.delete(job_id)

    def purge_expired(self) -> int:
        """Synchronously purge expired job graphs and session graphs."""
        return self._purge_expired_unlocked(self._clock())

    async def purge_expired_async(self) -> int:
        """Asyncio-safe TTL purge helper for periodic sweep tasks."""
        async with self._lock:
            return self._purge_expired_unlocked(self._clock())
