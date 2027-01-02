from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import fitz  # type: ignore[import-untyped]
import pytest

from app.builder.claims import ResumeClaims
from app.builder.graph import (
    BuildCancelledError,
    BuildFailedError,
    InsufficientNodesError,
    ProgressFn,
    ReplayBundle,
)
from app.builder.llm import BudgetExceededError, BuilderLlmError, QuotaLowError
from app.builder.schemas import (
    BuilderStats,
    CrossCheckSummary,
    NodeDraft,
    Probes,
    QuestionGraph,
    QuestionGraphMeta,
    QuestionNode,
    SecretWarningSummary,
)
from app.config import Settings
from app.ingest.resume_parser import ResumeValidationError
from app.jobs.runner import BuildSubmitError, JobRunner, load_replay_bundle
from app.jobs.store import GraphStore, JobStore


def _make_pdf(text: str = "Built a Node.js Express API with MongoDB.") -> bytes:
    fitz_mod = cast(Any, fitz)
    doc: Any = fitz_mod.open()
    page: Any = doc.new_page()
    page.insert_text((72, 72), text)
    data = bytes(doc.tobytes())
    doc.close()
    return data


def _sample_graph(
    *,
    concept: str = "JWT Verification",
    question: str = "How does auth middleware verify incoming JWT tokens?",
    mode: str = "github",
    fallback_reason: str | None = None,
) -> QuestionGraph:
    m = "github" if mode == "github" else "resume_only"
    return QuestionGraph(
        nodes=[
            QuestionNode(
                node_id="overview",
                source_mode=m,
                node_type="overview",
                source="overview",
                concept=concept,
                seed_question=question,
                expected_signals=["verifies jwt signature", "rejects missing token"],
                common_wrong_answers=["skips verification"],
                probes=Probes(
                    clarify=["What happens when the token is missing?"],
                    edge_case=["What if the token is expired?"],
                    trade_off=["Why cookies instead of Authorization headers?"],
                    scale=["How does stateless JWT help horizontal scaling?"],
                ),
                difficulty=1,
            )
        ],
        order=["overview"],
        meta=QuestionGraphMeta(
            mode=m,
            fallback_reason=fallback_reason,
            project_name="Demo App",
            builder_stats=BuilderStats(llm_calls=2, prompt_tokens=100, completion_tokens=50),
            secret_warnings=[
                SecretWarningSummary(
                    path="src/auth.js", rule="hardcoded_key", severity="LOW", line=9
                )
            ],
            cross_check_summary=[
                CrossCheckSummary(technology="JWT", status="found", confidence="high")
            ],
            created_at="2027-01-02T00:00:00Z",
        ),
    )


def test_job_store_and_graph_store_ttl_and_purge() -> None:
    now = [100.0]
    js = JobStore(ttl_s=60.0, clock=lambda: now[0])
    gs = GraphStore(ttl_s=60.0, clock=lambda: now[0])

    job = js.create_job(b"%PDF-raw-bytes")
    assert job.resume_bytes == b"%PDF-raw-bytes"
    gs.put_job_graph(job.id, _sample_graph())
    sess = gs.create_session(job.id)
    assert sess is not None
    assert gs.get_session_graph(sess.session_id) is not None

    # Before TTL: both live.
    now[0] = 159.9
    assert js.get(job.id) is not None
    assert gs.get_session_graph(sess.session_id) is not None

    # At TTL: expired and purged on access; resume bytes cleared.
    now[0] = 160.0
    assert js.get(job.id) is None
    assert job.resume_bytes is None
    assert gs.get_session_graph(sess.session_id) is None

    # Explicit purge_job removes job, graph, and referencing sessions.
    job2 = js.create_job(b"%PDF-second")
    gs.put_job_graph(job2.id, _sample_graph())
    s2 = gs.create_session(job2.id)
    assert s2 is not None
    gs.purge_job(job2.id, job_store=js)
    assert js.get(job2.id) is None
    assert job2.resume_bytes is None
    assert gs.get_job_graph(job2.id) is None
    assert gs.get_session_graph(s2.session_id) is None


async def test_runner_lifecycle_progress_and_resume_release() -> None:
    now = [10.0]
    settings = Settings(build_max_concurrent=1, build_max_queued=3, build_job_ttl_s=60)
    js = JobStore(ttl_s=60.0, clock=lambda: now[0])
    gs = GraphStore(ttl_s=60.0, clock=lambda: now[0])
    stages_seen: list[str] = []

    async def _fake_build(
        _pdf: bytes,
        _repo: str | None,
        _cfg: Settings,
        _proj: str | None,
        on_progress: ProgressFn,
        _replay: ReplayBundle | None,
        _is_cancelled: Any,
    ) -> QuestionGraph:
        for st, d, t in [
            ("scanning_resume", 1, 1),
            ("planning", 1, 1),
            ("generating_nodes", 1, 2),
            ("generating_nodes", 2, 2),
            ("validating", 1, 1),
        ]:
            stages_seen.append(st)
            on_progress(st, d, t)
            now[0] += 0.5
        return _sample_graph(fallback_reason="clone_failed", mode="resume_only")

    runner = JobRunner(settings, js, gs, build_fn=_fake_build)
    job = runner.submit(
        resume_bytes=_make_pdf(),
        repo_url="https://github.com/octocat/hello-world",
        project=None,
        consent=True,
    )
    assert job.status == "queued"
    for _ in range(50):
        await asyncio.sleep(0)
        live = js.get(job.id)
        if live is not None and live.status == "done":
            break
    await runner.stop()

    assert job.status == "done"
    assert job.mode == "resume_only"
    assert job.fallback_reason == "clone_failed"
    assert job.project_name == "Demo App"
    assert job.topics == ["JWT Verification"]
    assert job.node_count == 1
    assert job.resume_bytes is None
    assert "preparing_voice" in job.stage_timings or job.stage == "done"
    assert "validating" in job.stage_timings
    assert stages_seen[-1] == "validating"
    assert gs.get_job_graph(job.id) is not None


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        (BuildFailedError("claims_unavailable"), "claims_unavailable"),
        (InsufficientNodesError(1, 3), "insufficient_nodes"),
        (QuotaLowError(2, 15), "quota_low"),
        (BuilderLlmError("down"), "builder_unavailable"),
        (BudgetExceededError("cap"), "budget_exceeded"),
        (ResumeValidationError("bad", 400), "invalid_pdf"),
        (RuntimeError("secret details never leaked"), "internal_error"),
    ],
)
async def test_runner_maps_typed_errors_and_releases_resume(
    exc: Exception,
    expected_code: str,
) -> None:
    settings = Settings(build_max_concurrent=1, build_max_queued=3)
    js = JobStore()
    gs = GraphStore()

    async def _fail_build(*_args: Any) -> QuestionGraph:
        raise exc

    runner = JobRunner(settings, js, gs, build_fn=_fail_build)
    job = runner.submit(resume_bytes=_make_pdf(), repo_url=None, project=None, consent=True)
    for _ in range(50):
        await asyncio.sleep(0)
        if job.status == "failed":
            break
    await runner.stop()

    assert job.status == "failed"
    assert job.error_code == expected_code
    assert job.resume_bytes is None


async def test_runner_validation_queue_full_concurrency_and_cancel() -> None:
    settings = Settings(build_max_concurrent=1, build_max_queued=2)
    js = JobStore()
    gs = GraphStore()
    active = 0
    max_active = 0
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def _gated_build(
        _pdf: bytes,
        _repo: str | None,
        _cfg: Settings,
        _proj: str | None,
        on_progress: ProgressFn,
        _replay: ReplayBundle | None,
        is_cancelled: Any,
    ) -> QuestionGraph:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        entered.set()
        on_progress("generating_nodes", 1, 2)
        await gate.wait()
        active -= 1
        if is_cancelled():
            raise BuildCancelledError("cancelled")
        return _sample_graph()

    runner = JobRunner(settings, js, gs, build_fn=_gated_build)
    pdf = _make_pdf()

    with pytest.raises(BuildSubmitError) as ei_consent:
        runner.submit(resume_bytes=pdf, repo_url=None, project=None, consent=False)
    assert ei_consent.value.error_code == "consent_required"

    with pytest.raises(BuildSubmitError) as ei_pdf:
        runner.submit(resume_bytes=b"not-a-pdf", repo_url=None, project=None, consent=True)
    assert ei_pdf.value.error_code == "invalid_pdf"

    with pytest.raises(BuildSubmitError) as ei_repo:
        runner.submit(
            resume_bytes=pdf,
            repo_url="http://evil.com/owner/repo",
            project=None,
            consent=True,
        )
    assert ei_repo.value.error_code == "invalid_repo_url"

    # Submit 1 (starts running), 2 and 3 (queued -> hits queue cap of 2).
    j1 = runner.submit(resume_bytes=pdf, repo_url=None, project=None, consent=True)
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    j2 = runner.submit(resume_bytes=pdf, repo_url=None, project=None, consent=True)
    j3 = runner.submit(resume_bytes=pdf, repo_url=None, project=None, consent=True)

    with pytest.raises(BuildSubmitError) as ei_full:
        runner.submit(resume_bytes=pdf, repo_url=None, project=None, consent=True)
    assert ei_full.value.status_code == 429
    assert ei_full.value.error_code == "queue_full"

    # Cancel queued job before running and running job during execution.
    assert runner.cancel(j2.id) is True
    assert j2.resume_bytes is None
    assert js.get(j2.id) is None

    assert runner.cancel(j1.id) is True
    assert j1.resume_bytes is None
    assert js.get(j1.id) is None

    gate.set()
    for _ in range(100):
        await asyncio.sleep(0)
        if j3.status == "done":
            break
    await runner.stop()

    assert max_active == 1
    assert j3.status == "done"
    assert j3.resume_bytes is None


def test_load_replay_bundle_selects_github_vs_resume_only(tmp_path: Path) -> None:
    claims = ResumeClaims(projects=[], skills_technical=["Python"]).model_dump()
    draft = NodeDraft(
        concept="API Design",
        seed_question="How do you structure your Express route handlers?",
        expected_signals=["separates routing", "validates input"],
        common_wrong_answers=["puts everything in index"],
        probes=Probes(
            clarify=["How do routes share middleware?"],
            edge_case=["What if validation fails?"],
            trade_off=["Why REST over GraphQL?"],
            scale=["How do you scale stateless handlers?"],
        ),
        difficulty=1,
    ).model_dump()
    (tmp_path / "drafts_github.json").write_text(
        json.dumps({"claims": claims, "drafts": {"gh-1": draft}}),
        encoding="utf-8",
    )
    (tmp_path / "drafts_resume_only.json").write_text(
        json.dumps({"claims": claims, "drafts": {"ro-1": draft}}),
        encoding="utf-8",
    )

    gh = load_replay_bundle(str(tmp_path), has_repo=True)
    ro = load_replay_bundle(str(tmp_path), has_repo=False)
    assert gh.drafts is not None and "gh-1" in gh.drafts
    assert ro.drafts is not None and "ro-1" in ro.drafts
