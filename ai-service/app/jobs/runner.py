"""Asyncio build job runner with bounded queue, cancellation, error mapping, and dev replay."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from app.builder.claims import ResumeClaims
from app.builder.graph import (
    BuildCancelledError,
    BuildFailedError,
    InsufficientNodesError,
    ProgressFn,
    ReplayBundle,
    build_question_graph,
)
from app.builder.llm import BudgetExceededError, BuilderLlmError, QuotaLowError
from app.builder.schemas import NodeDraft, QuestionGraph
from app.config import Settings
from app.ingest.repo_url import InvalidRepoUrlError, validate_repo_url
from app.ingest.resume_parser import ResumeValidationError, scan_resume
from app.jobs.store import MAX_JOB_TOPICS, BuildJob, GraphStore, JobStore

logger = logging.getLogger(__name__)

BuildFn = Callable[
    [bytes, str | None, Settings, str | None, ProgressFn, ReplayBundle | None, Callable[[], bool]],
    Awaitable[QuestionGraph],
]


class BuildSubmitError(RuntimeError):
    """Typed rejection raised synchronously when submitting a build job."""

    def __init__(self, error_code: str, status_code: int) -> None:
        super().__init__(error_code)
        self.error_code = error_code
        self.status_code = status_code


@dataclass(frozen=True)
class _QueuedRequest:
    job_id: str
    repo_url: str | None
    project: str | None
    replay: ReplayBundle | None


def load_replay_bundle(replay_dir: str | None, *, has_repo: bool) -> ReplayBundle:
    """Load saved claims+drafts JSON from DEV_BUILD_REPLAY_DIR for 0-LLM-call replay."""
    if not replay_dir or not replay_dir.strip():
        raise BuildSubmitError("replay_unavailable", 400)
    filename = "drafts_github.json" if has_repo else "drafts_resume_only.json"
    path = Path(replay_dir.strip()) / filename
    if not path.is_file():
        raise BuildSubmitError("replay_unavailable", 400)
    try:
        raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildSubmitError("replay_unavailable", 400) from exc
    if not isinstance(raw, dict):
        raise BuildSubmitError("replay_unavailable", 400)
    data = cast(dict[str, object], raw)
    claims: ResumeClaims | None = None
    if isinstance(data.get("claims"), dict):
        claims = ResumeClaims.model_validate(data["claims"])
    raw_drafts_obj = data.get("drafts", data)
    drafts: dict[str, NodeDraft] = {}
    if isinstance(raw_drafts_obj, dict):
        for plan_id, draft_val in cast(dict[str, object], raw_drafts_obj).items():
            if isinstance(draft_val, dict):
                drafts[plan_id] = NodeDraft.model_validate(draft_val)
    if claims is None or not drafts:
        raise BuildSubmitError("replay_unavailable", 400)
    return ReplayBundle(claims=claims, drafts=drafts)


async def _default_build_fn(
    resume_bytes: bytes,
    repo_url: str | None,
    settings: Settings,
    project: str | None,
    on_progress: ProgressFn,
    replay: ReplayBundle | None,
    is_cancelled: Callable[[], bool],
) -> QuestionGraph:
    return await build_question_graph(
        resume_bytes,
        repo_url,
        settings,
        on_progress=on_progress,
        replay=replay,
        project_name=project,
        is_cancelled=is_cancelled,
    )


def _map_error_code(exc: Exception) -> str:
    if isinstance(exc, ResumeValidationError):
        return "invalid_pdf"
    if isinstance(exc, InsufficientNodesError):
        return "insufficient_nodes"
    if isinstance(exc, QuotaLowError):
        return "quota_low"
    if isinstance(exc, BudgetExceededError):
        return "budget_exceeded"
    if isinstance(exc, BuilderLlmError):
        return "builder_unavailable"
    if isinstance(exc, BuildFailedError):
        if exc.reason == "claims_unavailable":
            return "claims_unavailable"
        return "builder_unavailable"
    return "internal_error"


class JobRunner:
    """Bounded asyncio worker pool running offline Question Graph builds into GraphStore."""

    def __init__(
        self,
        settings: Settings,
        job_store: JobStore,
        graph_store: GraphStore,
        *,
        build_fn: BuildFn | None = None,
    ) -> None:
        self._settings = settings
        self._job_store = job_store
        self._graph_store = graph_store
        self._build_fn: BuildFn = build_fn if build_fn is not None else _default_build_fn
        self._queue: asyncio.Queue[_QueuedRequest] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._started = False
        self._sweep_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Start worker tasks and periodic TTL sweep task (idempotent)."""
        if self._started:
            return
        self._started = True
        concurrency = max(1, self._settings.build_max_concurrent)
        for idx in range(concurrency):
            self._workers.append(asyncio.create_task(self._worker_loop(idx)))
        self._sweep_task = asyncio.create_task(self._sweep_loop())

    async def stop(self) -> None:
        """Cancel worker and sweep tasks cleanly on shutdown."""
        self._started = False
        tasks = [*self._workers]
        if self._sweep_task is not None:
            tasks.append(self._sweep_task)
        self._workers.clear()
        self._sweep_task = None
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(60.0)
            await self._job_store.purge_expired_async()
            await self._graph_store.purge_expired_async()

    def submit(
        self,
        *,
        resume_bytes: bytes,
        repo_url: str | None,
        project: str | None,
        consent: bool,
        replay: bool = False,
        allow_replay: bool = False,
    ) -> BuildJob:
        """Validate inputs, enforce queue cap, enqueue job, and return BuildJob."""
        if not consent:
            raise BuildSubmitError("consent_required", 400)

        try:
            scan_resume(resume_bytes)
        except ResumeValidationError as exc:
            raise BuildSubmitError("invalid_pdf", exc.status_code) from exc

        cleaned_repo: str | None = None
        if repo_url is not None and repo_url.strip():
            try:
                ref = validate_repo_url(repo_url.strip())
                cleaned_repo = ref.canonical_url
            except InvalidRepoUrlError as exc:
                raise BuildSubmitError("invalid_repo_url", 400) from exc

        replay_bundle: ReplayBundle | None = None
        if replay:
            if not allow_replay:
                raise BuildSubmitError("replay_unavailable", 403)
            replay_bundle = load_replay_bundle(
                self._settings.dev_build_replay_dir,
                has_repo=cleaned_repo is not None,
            )

        if self._job_store.queued_count() >= max(1, self._settings.build_max_queued):
            raise BuildSubmitError("queue_full", 429)

        cleaned_project = project.strip() if project and project.strip() else None
        job = self._job_store.create_job(resume_bytes)
        self.start()
        self._queue.put_nowait(
            _QueuedRequest(
                job_id=job.id,
                repo_url=cleaned_repo,
                project=cleaned_project,
                replay=replay_bundle,
            )
        )
        return job

    def cancel(self, job_id: str) -> bool:
        """Mark a job cancelled (checked between stages/LLM calls) and purge its data."""
        job = self._job_store.get(job_id)
        if job is None:
            return False
        job.cancel_requested = True
        job.status = "cancelled"
        job.finished_at = self._job_store.now()
        job.release_resume()
        self._graph_store.purge_job(job_id, job_store=self._job_store)
        logger.info("job_cancelled job_id=%s", job_id)
        return True

    def _record_stage(self, job: BuildJob, stage: str, done: int, total: int) -> None:
        now = self._job_store.now()
        if stage != job.stage:
            if job.stage_started_at is not None and job.stage:
                elapsed = round(max(0.0, now - job.stage_started_at), 3)
                job.stage_timings[job.stage] = round(
                    job.stage_timings.get(job.stage, 0.0) + elapsed, 3
                )
            job.stage = stage
            job.stage_started_at = now
            logger.info("job_stage job_id=%s stage=%s", job.id, stage)
        job.stage_done = done
        job.stage_total = max(1, total)

    async def _worker_loop(self, worker_idx: int) -> None:
        _ = worker_idx
        while True:
            req = await self._queue.get()
            try:
                await self._run_one(req)
            finally:
                self._queue.task_done()

    async def _run_one(self, req: _QueuedRequest) -> None:
        job = self._job_store.get(req.job_id)
        if job is None or job.cancel_requested or job.resume_bytes is None:
            self._graph_store.purge_job(req.job_id, job_store=self._job_store)
            return

        now = self._job_store.now()
        job.status = "running"
        job.started_at = now
        job.stage_started_at = now
        resume_bytes = job.resume_bytes
        logger.info("job_started job_id=%s has_repo=%s", job.id, req.repo_url is not None)

        def _is_cancelled() -> bool:
            live = self._job_store.get(req.job_id)
            return live is None or live.cancel_requested

        def _on_progress(stage: str, done: int, total: int) -> None:
            live = self._job_store.get(req.job_id)
            if live is not None and not live.cancel_requested:
                self._record_stage(live, stage, done, total)

        try:
            graph = await self._build_fn(
                resume_bytes,
                req.repo_url,
                self._settings,
                req.project,
                _on_progress,
                req.replay,
                _is_cancelled,
            )
            if _is_cancelled():
                raise BuildCancelledError("cancelled")

            # Placeholder stage for T4c audio pre-synthesis.
            _on_progress("preparing_voice", 0, 1)
            _on_progress("preparing_voice", 1, 1)

            live = self._job_store.get(req.job_id)
            if live is None or live.cancel_requested:
                raise BuildCancelledError("cancelled")

            self._graph_store.put_job_graph(live.id, graph)
            self._record_stage(live, "done", 1, 1)
            live.status = "done"
            live.finished_at = self._job_store.now()
            live.mode = graph.meta.mode
            live.fallback_reason = graph.meta.fallback_reason
            live.project_name = graph.meta.project_name
            live.node_count = len(graph.nodes)
            live.topics = [node.concept for node in graph.nodes[:MAX_JOB_TOPICS]]
            live.warnings = list(graph.meta.secret_warnings)
            live.cross_check = list(graph.meta.cross_check_summary)
            live.stats = graph.meta.builder_stats
            logger.info(
                "job_done job_id=%s mode=%s nodes=%d fallback=%s duration_s=%.2f",
                live.id,
                live.mode,
                live.node_count,
                live.fallback_reason or "none",
                round(max(0.0, live.finished_at - (live.started_at or live.created_at)), 2),
            )
        except BuildCancelledError:
            self._graph_store.purge_job(req.job_id, job_store=self._job_store)
        except Exception as exc:
            code = _map_error_code(exc)
            live = self._job_store.get(req.job_id)
            if live is not None and not live.cancel_requested:
                live.status = "failed"
                live.error_code = code
                live.finished_at = self._job_store.now()
                if live.stage_started_at is not None and live.stage:
                    elapsed = round(max(0.0, live.finished_at - live.stage_started_at), 3)
                    live.stage_timings[live.stage] = round(
                        live.stage_timings.get(live.stage, 0.0) + elapsed, 3
                    )
                logger.warning("job_failed job_id=%s error_code=%s", live.id, code)
        finally:
            job.release_resume()
