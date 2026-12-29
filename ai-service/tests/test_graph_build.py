import logging
from typing import Protocol, TypeVar, cast

import pymupdf
import pytest
from pydantic import BaseModel

from app.builder.claims import ResumeClaim, ResumeClaims, ResumeProject
from app.builder.graph import (
    BuildFailedError,
    InsufficientNodesError,
    ReplayBundle,
    build_question_graph,
)
from app.builder.llm import BudgetExceededError, BuilderLlmError, BuilderResult, LlmUsage
from app.builder.schemas import NodeDraft, Probes
from app.config import Settings
from app.ingest.repo_cloner import (
    CloneFailedError,
    CloneTimeoutError,
    RepoNotFoundOrPrivateError,
    RepoTooLargeError,
    UnsupportedRepoError,
)
from app.ingest.repo_snapshot import RepoSnapshot, SecretWarning, SnapshotFile, SnapshotStats
from app.ingest.repo_url import RepoRef

_T = TypeVar("_T", bound=BaseModel)


class _PdfPageWriter(Protocol):
    def insert_text(self, point: tuple[float, float], text: str) -> int: ...


class _PdfDocWriter(Protocol):
    def new_page(self) -> _PdfPageWriter: ...
    def tobytes(self) -> bytes: ...
    def close(self) -> None: ...


def _make_resume_pdf(text: str) -> bytes:
    doc = cast(_PdfDocWriter, cast(object, pymupdf.open()))
    page = doc.new_page()
    page.insert_text((72.0, 72.0), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _canned_claims() -> ResumeClaims:
    return ResumeClaims(
        projects=[
            ResumeProject(
                name="PayHub",
                summary="Payment and JWT auth backend.",
                tech_line_quote="Node.js, Express, JWT, Redis",
                technologies=["Node.js", "Express", "JWT", "Redis"],
                claims=[
                    ResumeClaim(
                        id="c1",
                        text="Implemented JWT authentication for protected API routes.",
                        quote="Implemented JWT authentication for protected API routes.",
                        technologies=["JWT"],
                    ),
                    ResumeClaim(
                        id="c2",
                        text="Cached user rate limits using Redis in production.",
                        quote="Cached user rate limits using Redis in production.",
                        technologies=["Redis"],
                    ),
                    ResumeClaim(
                        id="c3",
                        text="Built Express webhook processing with signature checks.",
                        quote="Built Express webhook processing with signature checks.",
                        technologies=["Express"],
                    ),
                ],
            )
        ],
        skills_technical=["Node.js", "Express", "JWT", "Redis"],
    )


def _canned_draft(seed: str, *, signals: list[str] | None = None) -> NodeDraft:
    return NodeDraft(
        concept="Backend architecture",
        seed_question=seed,
        expected_signals=signals
        or ["token validation flow", "failure fallback plan", "latency tradeoffs"],
        common_wrong_answers=["Just trust every incoming request directly."],
        probes=Probes(
            clarify=["Which specific component owns that check during each request?"],
            edge_case=["What happens if an upstream dependency times out mid request?"],
            trade_off=["Why did you choose this design over a simpler alternative?"],
            scale=["How would this approach behave under ten times higher load?"],
        ),
        difficulty=2,
    )


class _FakeGraphLlm:
    def __init__(
        self,
        *,
        claims_err: Exception | None = None,
        draft_seq: list[NodeDraft] | None = None,
        draft_by_type: dict[str, NodeDraft] | None = None,
    ) -> None:
        self.claims_err = claims_err
        self.draft_seq = list(draft_seq or [])
        self.draft_by_type = draft_by_type or {}
        self.calls = 0
        self.draft_idx = 0

    async def generate_json(
        self,
        system: str,
        user: str,
        schema_model: type[_T],
    ) -> BuilderResult[_T]:
        self.calls += 1
        if schema_model is ResumeClaims:
            if self.claims_err is not None:
                raise self.claims_err
            return BuilderResult(
                parsed=schema_model.model_validate(_canned_claims().model_dump()),
                usage=LlmUsage(prompt_tokens=100, completion_tokens=50),
                provider="fake",
                model="fake-model",
                latency_ms=10.0,
            )
        picked: NodeDraft | None = None
        for nt in ("OVERVIEW", "CROSS_CHECK", "CODE", "CLAIM"):
            if f"Node type: {nt}" in system and nt in self.draft_by_type:
                picked = self.draft_by_type[nt]
                break
        if picked is not None:
            d = picked
        elif self.draft_idx < len(self.draft_seq):
            d = self.draft_seq[self.draft_idx]
            self.draft_idx += 1
        else:
            d = _canned_draft(
                f"How did design step number {self.draft_idx} handle failures and tradeoffs "
                "when traffic spiked across your backend?"
            )
            self.draft_idx += 1
        return BuilderResult(
            parsed=schema_model.model_validate(d.model_dump()),
            usage=LlmUsage(prompt_tokens=50, completion_tokens=40),
            provider="fake",
            model="fake-model",
            latency_ms=10.0,
        )


def _resume_bytes() -> bytes:
    return _make_resume_pdf(
        "PayHub\nNode.js, Express, JWT, Redis\n"
        "Implemented JWT authentication for protected API routes.\n"
        "Cached user rate limits using Redis in production.\n"
        "Built Express webhook processing with signature checks.\n"
    )


def _fake_snapshot() -> RepoSnapshot:
    auth_js = (
        'const jwt = require("jsonwebtoken");\n'
        "function login(req, res) {\n"
        "  return jwt.sign({ id: 1 }, process.env.JWT_SECRET);\n"
        "}\n"
    )
    hook_js = (
        'const crypto = require("crypto");\n'
        "function handleWebhook(req, res) {\n"
        "  return crypto.createHmac('sha256', process.env.HOOK_SECRET);\n"
        "}\n"
    )
    pkg = '{"dependencies":{"express":"^4","jsonwebtoken":"^9"}}'
    return RepoSnapshot(
        repo=RepoRef(
            owner="octo",
            repo="payhub",
            canonical_url="https://github.com/octo/payhub",
        ),
        files=[
            SnapshotFile(
                path="package.json", language="json", size=len(pkg), text=pkg, dropped=False
            ),
            SnapshotFile(
                path="src/auth.js",
                language="javascript",
                size=len(auth_js),
                text=auth_js,
                dropped=False,
            ),
            SnapshotFile(
                path="src/hook.js",
                language="javascript",
                size=len(hook_js),
                text=hook_js,
                dropped=False,
            ),
        ],
        warnings=[
            SecretWarning(
                path="src/auth.js",
                rule="generic_secret_assignment",
                severity="LOW",
                line=3,
                dropped=False,
            )
        ],
        stats=SnapshotStats(
            clone_ms=5.0,
            files_seen=3,
            files_kept=3,
            files_dropped_for_secrets=0,
            skipped_by_reason={},
            total_bytes_read=len(pkg) + len(auth_js) + len(hook_js),
            languages={"javascript": 2, "json": 1},
        ),
    )


@pytest.mark.asyncio
async def test_build_github_graph_ordering_progress_warnings_and_no_secret_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tests full GitHub build: stage order, cross_check in first 3, secret warnings, clean logs."""
    def _snap(_url: str, _s: Settings) -> RepoSnapshot:
        return _fake_snapshot()

    monkeypatch.setattr("app.builder.graph.build_snapshot", _snap)
    progress: list[str] = []

    draft_by_type = {
        "OVERVIEW": _canned_draft(
            "Can you walk me through how PayHub processes requests end to end?"
        ),
        "CROSS_CHECK": _canned_draft(
            "Redis was not visible in the repository; where do you use it?"
        ),
    }
    code_drafts = [
        _canned_draft(
            "What happens inside login when expired credentials arrive during concurrent attempts?"
        ),
        _canned_draft(
            "How does webhook verification reject tampered payloads before updating billing state?"
        ),
        _canned_draft(
            "Why would signature failures trigger retry loops when events arrive out of order?"
        ),
    ]
    llm = _FakeGraphLlm(draft_seq=code_drafts, draft_by_type=draft_by_type)
    settings = Settings(graph_min_nodes=3, graph_max_nodes=5, graph_llm_concurrency=2)

    caplog.set_level(logging.INFO)
    graph = await build_question_graph(
        _resume_bytes(),
        "https://github.com/octo/payhub",
        settings,
        llm=llm,
        on_progress=lambda stage, _d, _t: progress.append(stage),
    )

    assert graph.meta.mode == "github"
    assert graph.nodes[0].node_type == "overview"
    assert any(n.node_type == "cross_check" for n in graph.nodes[:3])
    assert len({n.node_id for n in graph.nodes}) == len(graph.nodes)
    assert graph.meta.secret_warnings[0].rule == "generic_secret_assignment"
    assert graph.meta.secret_warnings[0].path == "src/auth.js"
    expected_stages = (
        "scanning_resume",
        "cloning",
        "indexing",
        "extracting_claims",
        "planning",
        "generating_nodes",
        "validating",
        "done",
    )
    for stage in expected_stages:
        assert stage in progress
    assert "JWT_SECRET" not in caplog.text
    assert "PayHub" not in caplog.text
    assert "tampered payloads" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_reason"),
    [
        (RepoNotFoundOrPrivateError("priv"), "private_or_missing"),
        (RepoTooLargeError("big"), "too_large"),
        (CloneTimeoutError("slow"), "timeout"),
        (CloneFailedError("fail"), "clone_failed"),
        (UnsupportedRepoError("unsup"), "unsupported"),
    ],
)
async def test_ingest_errors_fallback_to_resume_only(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_reason: str,
) -> None:
    """Every typed ingest error gracefully falls back to resume_only with fallback_reason."""

    def _boom(_url: str, _s: Settings) -> RepoSnapshot:
        raise exc

    monkeypatch.setattr("app.builder.graph.build_snapshot", _boom)
    drafts = [
        _canned_draft("Can you walk me through how PayHub handles traffic end to end?"),
        _canned_draft(
            "How does your authentication flow keep active user sessions secure and reliable?"
        ),
        _canned_draft(
            "What happens in rate limiting when sudden traffic spikes hit your services?"
        ),
        _canned_draft(
            "Suppose webhook deliveries arrive duplicated; how would you protect backend state?"
        ),
    ]
    graph = await build_question_graph(
        _resume_bytes(),
        "https://github.com/octo/payhub",
        Settings(graph_min_nodes=3, graph_max_nodes=4),
        llm=_FakeGraphLlm(draft_seq=drafts),
    )
    assert graph.meta.mode == "resume_only"
    assert graph.meta.fallback_reason == expected_reason
    assert all(n.file_ref is None for n in graph.nodes)


@pytest.mark.asyncio
async def test_claims_failure_insufficient_nodes_repair_budget_and_replay() -> None:
    """Covers BuildFailedError, InsufficientNodesError, repair flow, budget, and 0-call replay."""
    # Claims failure -> BuildFailedError("claims_unavailable")
    with pytest.raises(BuildFailedError) as exc_info:
        await build_question_graph(
            _resume_bytes(),
            None,
            Settings(graph_min_nodes=3),
            llm=_FakeGraphLlm(claims_err=BuilderLlmError("bad", invalid_json=True)),
        )
    assert exc_info.value.reason == "claims_unavailable"

    # Repair flow: first draft bad (2 question marks), second valid -> succeeds with retry=1
    bad_draft = _canned_draft("Why use auth? And why use tokens too?")
    good_draft = _canned_draft(
        "Can you walk me through how PayHub keeps user sessions reliable overall?"
    )
    d2 = _canned_draft(
        "How does caching protect your backend when burst requests arrive suddenly?"
    )
    d3 = _canned_draft(
        "What happens when duplicate webhooks arrive before billing records finish updating?"
    )
    graph = await build_question_graph(
        _resume_bytes(),
        None,
        Settings(graph_min_nodes=3, graph_max_nodes=3),
        llm=_FakeGraphLlm(draft_seq=[bad_draft, good_draft, d2, d3]),
    )
    assert len(graph.nodes) == 3

    # Insufficient nodes -> InsufficientNodesError
    always_bad = [bad_draft] * 10
    with pytest.raises(InsufficientNodesError):
        await build_question_graph(
            _resume_bytes(),
            None,
            Settings(graph_min_nodes=3, graph_max_nodes=3),
            llm=_FakeGraphLlm(draft_seq=always_bad),
        )

    # Budget exhaustion propagates BudgetExceededError
    with pytest.raises(BudgetExceededError):
        await build_question_graph(
            _resume_bytes(),
            None,
            Settings(graph_min_nodes=3, graph_max_nodes=4, graph_max_llm_calls=1),
            llm=_FakeGraphLlm(draft_seq=[good_draft, d2, d3]),
        )

    # Replay mode makes ZERO LLM calls
    replay = ReplayBundle(
        claims=_canned_claims(),
        drafts={"p1": good_draft, "p2": d2, "p3": d3},
    )
    spy_llm = _FakeGraphLlm()
    replayed = await build_question_graph(
        _resume_bytes(),
        None,
        Settings(graph_min_nodes=3, graph_max_nodes=3),
        llm=spy_llm,
        replay=replay,
    )
    assert spy_llm.calls == 0
    assert len(replayed.nodes) == 3


@pytest.mark.asyncio
async def test_three_project_scoping_prevents_contamination_and_backfills() -> None:
    """3-project fixture: S3/Textract from A and JWT never leak into Project B; backfill works."""
    three_proj = ResumeClaims(
        projects=[
            ResumeProject(
                name="DocParser A",
                summary="Document OCR pipeline.",
                technologies=["AWS S3", "Textract", "Python"],
                claims=[
                    ResumeClaim(
                        id="a1",
                        text="Processed PDFs with AWS S3 and Textract asynchronously.",
                        quote="Processed PDFs with AWS S3 and Textract asynchronously.",
                        technologies=["AWS S3", "Textract"],
                    )
                ],
            ),
            ResumeProject(
                name="EAR Dashboard B",
                summary="Live analytics dashboard on Vercel.",
                technologies=["React", "Vercel"],
                claims=[
                    ResumeClaim(
                        id="b1",
                        text="Built live analytics dashboard updates using React state.",
                        quote="Built live analytics dashboard updates using React state.",
                        technologies=["React"],
                    ),
                    ResumeClaim(
                        id="b2",
                        text="Deployed dashboard frontend to Vercel with serverless previews.",
                        quote="Deployed dashboard frontend to Vercel with serverless previews.",
                        technologies=["Vercel"],
                    ),
                    ResumeClaim(
                        id="b3",
                        text="Added optimistic chart rendering for smoother live feedback.",
                        quote="Added optimistic chart rendering for smoother live feedback.",
                        technologies=["React"],
                    ),
                    ResumeClaim(
                        id="b4",
                        text="Handled offline reconnection gracefully in the React dashboard.",
                        quote="Handled offline reconnection gracefully in the React dashboard.",
                        technologies=["React"],
                    ),
                ],
            ),
            ResumeProject(
                name="Auth API C",
                summary="Auth microservice.",
                technologies=["JWT", "Express"],
                claims=[
                    ResumeClaim(
                        id="c1",
                        text="Issued JWT sessions in Express middleware.",
                        quote="Issued JWT sessions in Express middleware.",
                        technologies=["JWT", "Express"],
                    )
                ],
            ),
        ],
        skills_technical=["AWS S3", "Textract", "React", "Vercel", "JWT", "Express"],
    )
    pdf_bytes = _make_resume_pdf(
        "DocParser A AWS S3 Textract Python\n"
        "Processed PDFs with AWS S3 and Textract asynchronously.\n"
        "EAR Dashboard B React Vercel\n"
        "Built live analytics dashboard updates using React state.\n"
        "Deployed dashboard frontend to Vercel with serverless previews.\n"
        "Added optimistic chart rendering for smoother live feedback.\n"
        "Handled offline reconnection gracefully in the React dashboard.\n"
        "Auth API C JWT Express\n"
        "Issued JWT sessions in Express middleware.\n"
    )

    def _dash_draft(seed: str, *, clarify: str | None = None, sigs: list[str] | None = None):
        return NodeDraft(
            concept="Live dashboard",
            seed_question=seed,
            expected_signals=sigs
            or ["state update strategy", "render batching plan", "fallback UI handling"],
            common_wrong_answers=["Never handle stale data on the frontend."],
            probes=Probes(
                clarify=[clarify or "Which React hook owns live chart state updates?"],
                edge_case=["What happens when a Vercel preview request returns stale data?"],
                trade_off=["Why choose Vercel instead of Docker for hosting this frontend?"],
                scale=["How would dashboard rendering behave under ten times more users?"],
            ),
            difficulty=2,
        )

    # p2 carries contaminated JWT probe + S3 signal -> must drop & backfill from p5!
    contaminated = _dash_draft(
        "How does React manage live chart updates during bursts?",
        clarify="How did you manage JWT authentication for the dashboard requests?",
        sigs=[
            "state update strategy",
            "render batching plan",
            "fallback UI handling",
            "stores files in S3",
        ],
    )
    drafts = {
        "p1": _dash_draft("Can you walk me through EAR Dashboard B architecture overall?"),
        "p2": contaminated,
        "p3": _dash_draft(
            "What breaks on Vercel when serverless functions experience cold starts?"
        ),
        "p4": _dash_draft(
            "Why did optimistic chart rendering improve perceived dashboard speed for users?"
        ),
        "p5": _dash_draft(
            "Suppose connectivity drops briefly during usage; how do chart updates recover?"
        ),
    }
    graph = await build_question_graph(
        pdf_bytes,
        None,
        Settings(graph_min_nodes=3, graph_max_nodes=4),
        replay=ReplayBundle(claims=three_proj, drafts=drafts),
        project_name="EAR Dashboard B",
    )
    assert graph.meta.project_name == "EAR Dashboard B"
    assert graph.meta.projects_considered == ["DocParser A", "EAR Dashboard B", "Auth API C"]
    # Backfilled p5 kept graph at max_nodes=4 instead of dropping to 3!
    assert len(graph.nodes) == 4
    assert all(n.project_name == "EAR Dashboard B" for n in graph.nodes)
    blob = graph.model_dump_json().lower()
    assert "textract" not in blob
    assert "aws s3" not in blob
    assert "jwt" not in blob
    assert graph.meta.builder_stats.drops_by_reason.get("question_unsupported_technology") == 1


@pytest.mark.asyncio
async def test_headline_synthesis_signals_patch_and_offending_tokens() -> None:
    """Tests ensure_headline_claim, tiny SignalsPatch repair, defaults, and offending_tokens."""
    from app.builder.claims import ensure_headline_claim
    from app.builder.node_generation import NodeGenerationContext, SignalsPatch, generate_node
    from app.builder.planning import NodePlan

    s = Settings()
    assert s.graph_max_llm_calls == 16
    assert s.graph_min_signals == 2

    resume_text = (
        "AI Chat Content Generator\n"
        "Full-stack AI content platform built with React, Express, MongoDB, and OpenAI.\n"
        "Implemented JWT authentication.\n"
    )
    proj = ResumeProject(
        name="AI Chat Content Generator",
        summary="Full-stack AI content platform built with React, Express, MongoDB, and OpenAI.",
        technologies=["React", "Express", "MongoDB", "OpenAI"],
        claims=[
            ResumeClaim(
                id="c1",
                text="Implemented JWT authentication.",
                quote="Implemented JWT authentication.",
                technologies=["JWT"],
            )
        ],
    )
    updated = ensure_headline_claim(proj, resume_text)
    assert updated.claims[0].headline is True
    assert updated.claims[0].id == "h1"
    # Second call is idempotent.
    assert len(ensure_headline_claim(updated, resume_text).claims) == len(updated.claims)

    class _PatchLlm:
        def __init__(self) -> None:
            self.schemas: list[str] = []

        async def generate_json(
            self,
            system: str,
            user: str,
            schema_model: type[_T],
        ) -> BuilderResult[_T]:
            self.schemas.append(schema_model.__name__)
            if schema_model is SignalsPatch:
                return BuilderResult(
                    parsed=schema_model.model_validate(
                        {"expected_signals": ["error response mapping", "fallback retry plan"]}
                    ),
                    usage=LlmUsage(prompt_tokens=20, completion_tokens=15),
                    provider="fake",
                    model="fake",
                    latency_ms=5.0,
                )
            d = _canned_draft(
                "How does your authentication flow handle expired tokens during active sessions?",
                signals=["single surviving signal"],
            )
            return BuilderResult(
                parsed=schema_model.model_validate(d.model_dump()),
                usage=LlmUsage(prompt_tokens=40, completion_tokens=30),
                provider="fake",
                model="fake",
                latency_ms=5.0,
            )

    plan = NodePlan(
        plan_id="p2",
        node_type="claim",
        source="claim",
        project_name="PayHub",
        project_technologies=["JWT"],
        claim=ResumeClaim(id="c1", text="JWT auth.", quote="JWT auth.", technologies=["JWT"]),
        technologies=["JWT"],
        priority=10,
    )
    ctx = NodeGenerationContext(
        mode="resume_only",
        project_name="PayHub",
        project_summary="Auth API.",
        tech_stack=["JWT"],
        min_signals=2,
    )
    patch_llm = _PatchLlm()
    res = await generate_node(plan, ctx, patch_llm)
    assert patch_llm.schemas == ["NodeDraft", "SignalsPatch"]
    assert res.node is not None
    assert res.retries == 1
    assert len(res.node.expected_signals) == 3

    # Replay drop populates offending_tokens (names only).
    bad = _canned_draft(
        "How did fakeHelper handle expired tokens during active user sessions?"
    )
    drop_res = await generate_node(plan, ctx, None, replay_draft=bad)
    assert drop_res.node is None
    assert "fakeHelper" in drop_res.offending_tokens
