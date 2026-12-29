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
            "Walk me through how PayHub processes requests end to end and what you owned?"
        ),
        "CROSS_CHECK": _canned_draft(
            "Redis appears on your resume, though it was not visible in the repository; "
            "where and how do you use it?"
        ),
    }
    code_drafts = [
        _canned_draft(
            "How did your login flow validate expired credentials and prevent replay issues "
            "under repeated concurrent attempts?"
        ),
        _canned_draft(
            "How did your webhook verification reject tampered payloads before running "
            "downstream billing updates in production?"
        ),
        _canned_draft(
            "How did you handle failed signature checks and retry loops when external events "
            "arrived out of order?"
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
        _canned_draft("Walk me through how PayHub handles traffic end to end and your role?"),
        _canned_draft(
            "How did you design authentication to keep user sessions secure and reliable?"
        ),
        _canned_draft(
            "How did you structure rate limiting to protect services during traffic spikes?"
        ),
        _canned_draft(
            "How did you validate incoming webhook payloads before updating backend state?"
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
        "How did you structure authentication so tokens stay valid across active user sessions?"
    )
    d2 = _canned_draft(
        "How did you design caching so burst requests do not overwhelm your backend?"
    )
    d3 = _canned_draft(
        "How did you handle duplicate webhook deliveries before modifying stored billing records?"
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
