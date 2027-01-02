"""End-to-end offline Question Graph build orchestrator (in-memory only)."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypeVar

import httpx
from pydantic import BaseModel

from app.builder.claims import (
    ClaimExtractionError,
    ResumeClaim,
    ResumeClaims,
    ensure_headline_claim,
    extract_claims_with_stats,
    validate_and_filter_claims,
)
from app.builder.llm import (
    BudgetExceededError,
    BuildBudget,
    BuilderLlm,
    BuilderLlmChain,
    BuilderResult,
    QuotaLowError,
    build_llm_chain,
)
from app.builder.node_generation import (
    NodeGenerationContext,
    NodeResult,
    generate_node,
    generate_nodes,
)
from app.builder.node_validators import dedupe_nodes_by_seed, extract_seed_opening
from app.builder.planning import is_limit_claim, plan_node_pools
from app.builder.project_match import select_project
from app.builder.resume_text import redact_resume_pii_with_stats
from app.builder.schemas import (
    BuilderStats,
    CrossCheckSummary,
    NodeDraft,
    QuestionGraph,
    QuestionGraphMeta,
    QuestionNode,
    RepoSummary,
    SecretWarningSummary,
    SourceMode,
)
from app.config import Settings
from app.ingest.claim_mapping import Claim, CodeMatch, crosscheck, map_claim_to_code
from app.ingest.code_index import CodeIndex, build_code_index
from app.ingest.repo_cloner import RepoIngestError
from app.ingest.repo_snapshot import RepoSnapshot, build_snapshot
from app.ingest.repo_url import InvalidRepoUrlError, RepoRef
from app.ingest.resume_parser import scan_resume

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, int, int], None]


class BuildCancelledError(RuntimeError):
    """Raised when a build job is cancelled between stages or before an LLM call."""


_TModel = TypeVar("_TModel", bound=BaseModel)


class _CancellableBuilderLlm:
    """Wrapper that checks cancellation before every LLM call."""

    def __init__(self, inner: BuilderLlm, is_cancelled: Callable[[], bool]) -> None:
        self._inner = inner
        self._is_cancelled = is_cancelled

    async def generate_json(
        self,
        system: str,
        user: str,
        schema_model: type[_TModel],
    ) -> BuilderResult[_TModel]:
        if self._is_cancelled():
            raise BuildCancelledError("cancelled")
        return await self._inner.generate_json(
            system,
            user,
            schema_model,
        )


def _check_cancelled(is_cancelled: Callable[[], bool] | None) -> None:
    if is_cancelled is not None and is_cancelled():
        raise BuildCancelledError("cancelled")


class BuildFailedError(RuntimeError):
    """Raised when a required build stage fails (e.g., claims_unavailable)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class InsufficientNodesError(RuntimeError):
    """Raised when fewer than GRAPH_MIN_NODES valid nodes remain after validation."""

    def __init__(self, valid_count: int, min_required: int) -> None:
        super().__init__(
            f"Generated only {valid_count} valid nodes (< {min_required} required)"
        )
        self.valid_count = valid_count
        self.min_required = min_required


@dataclass(frozen=True)
class ReplayBundle:
    """Previously recorded claims and raw node drafts enabling 0-LLM-call replay."""

    claims: ResumeClaims | None = None
    drafts: dict[str, NodeDraft] | None = None


@dataclass(frozen=True)
class GraphBuildOutcome:
    """Assembled QuestionGraph plus in-memory drafts/claims/notes for CLI saving."""

    graph: QuestionGraph
    claims: ResumeClaims
    raw_drafts: dict[str, NodeDraft]
    node_results: list[NodeResult]
    selected_claims: list[tuple[str | None, ResumeClaim]]
    limit_claim_debug: list[tuple[str, list[CodeMatch]]]


def _emit(cb: ProgressFn | None, stage: str, done: int, total: int) -> None:
    if cb is not None:
        cb(stage, done, total)


def _extract_readme_title(snapshot: RepoSnapshot) -> str | None:
    for snap_file in snapshot.files:
        name = snap_file.path.rsplit("/", 1)[-1].lower()
        if name.startswith("readme") and "/" not in snap_file.path and snap_file.text:
            for line in snap_file.text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#"):
                    return stripped.lstrip("#").strip()[:120] or None
                if stripped:
                    return stripped[:120]
    return None


def _ensure_unique_ids(nodes: list[QuestionNode]) -> list[QuestionNode]:
    seen: dict[str, int] = {}
    out: list[QuestionNode] = []
    for node in nodes:
        base = node.node_id
        count = seen.get(base, 0) + 1
        seen[base] = count
        final_id = base if count == 1 else f"{base}-{count}"
        out.append(node.model_copy(update={"node_id": final_id}))
    return out


def _order_nodes(
    results: list[NodeResult],
    kept_nodes: list[QuestionNode],
) -> list[QuestionNode]:
    """Order: overview first, cross_check within first 3, code by prio desc, claim/discovery."""
    prio_by_plan_id: dict[str, int] = {
        r.plan.plan_id: r.plan.priority for r in results if r.node is not None
    }

    def _prio(n: QuestionNode) -> int:
        return prio_by_plan_id.get(n.plan_id or "", 0)

    overviews = [n for n in kept_nodes if n.node_type == "overview"]
    cross_checks = [n for n in kept_nodes if n.node_type == "cross_check"]
    code_claim = sorted(
        [n for n in kept_nodes if n.node_type == "code" and n.source == "claim"],
        key=lambda n: (-_prio(n), n.node_id),
    )
    claim_only = sorted(
        [n for n in kept_nodes if n.node_type == "claim"],
        key=lambda n: (-_prio(n), n.node_id),
    )
    discoveries = sorted(
        [n for n in kept_nodes if n.source == "discovery"],
        key=lambda n: (-_prio(n), n.node_id),
    )

    ordered: list[QuestionNode] = []
    if overviews:
        ordered.append(overviews.pop(0))
    if cross_checks:
        ordered.append(cross_checks.pop(0))
    ordered.extend(code_claim)
    ordered.extend(cross_checks)
    ordered.extend(claim_only)
    ordered.extend(discoveries)
    ordered.extend(overviews)
    return _ensure_unique_ids(ordered)


async def build_question_graph_with_drafts(
    resume_pdf_bytes: bytes,
    repo_url: str | None,
    settings: Settings,
    *,
    llm: BuilderLlm | None = None,
    on_progress: ProgressFn | None = None,
    replay: ReplayBundle | None = None,
    force: bool = False,
    project_name: str | None = None,
    max_nodes: int | None = None,
    allow_multi: bool = False,
    is_cancelled: Callable[[], bool] | None = None,
) -> GraphBuildOutcome:
    """Run the full in-memory build pipeline with backfill and return graph + replay data."""
    effective_settings = (
        settings.model_copy(update={"graph_max_nodes": max_nodes})
        if max_nodes is not None
        else settings
    )

    # 1. Scanning resume
    _check_cancelled(is_cancelled)
    _emit(on_progress, "scanning_resume", 0, 1)
    scan = scan_resume(resume_pdf_bytes)
    redacted = redact_resume_pii_with_stats(scan.extracted_text)
    _emit(on_progress, "scanning_resume", 1, 1)

    # 2. Cloning & 3. Indexing (any repo error gracefully falls back to resume_only)
    mode: SourceMode = "resume_only"
    fallback_reason: str | None = None
    snapshot: RepoSnapshot | None = None
    index: CodeIndex | None = None
    repo_ref: RepoRef | None = None
    readme_title: str | None = None
    repo_summary: RepoSummary | None = None
    secret_warnings: list[SecretWarningSummary] = []

    if repo_url:
        _check_cancelled(is_cancelled)
        _emit(on_progress, "cloning", 0, 1)
        try:
            snapshot = build_snapshot(repo_url, effective_settings)
            _emit(on_progress, "cloning", 1, 1)
            _check_cancelled(is_cancelled)
            _emit(on_progress, "indexing", 0, 1)
            index = build_code_index(snapshot)
            repo_ref = snapshot.repo
            readme_title = _extract_readme_title(snapshot)
            mode = "github"
            repo_summary = RepoSummary(
                owner=snapshot.repo.owner,
                repo=snapshot.repo.repo,
                canonical_url=snapshot.repo.canonical_url,
                languages=dict(index.stats.languages),
                file_count=snapshot.stats.files_kept,
                symbol_count=index.stats.symbol_count,
                route_count=index.stats.route_count,
            )
            secret_warnings = [
                SecretWarningSummary(
                    path=w.path,
                    rule=w.rule,
                    severity=w.severity,
                    line=w.line,
                )
                for w in snapshot.warnings
            ]
            _emit(on_progress, "indexing", 1, 1)
        except (InvalidRepoUrlError, RepoIngestError) as exc:
            mode = "resume_only"
            fallback_reason = exc.fallback_reason
            logger.warning("repo_fallback_to_resume_only reason=%s", fallback_reason)
            _emit(on_progress, "cloning", 1, 1)

    owns_client = False
    http_client: httpx.AsyncClient | None = None
    active_llm: BuilderLlm | None = llm
    budget = BuildBudget(effective_settings.graph_max_llm_calls)

    replay_has_all = replay is not None and replay.claims is not None and replay.drafts is not None
    if active_llm is None and not replay_has_all:
        owns_client = True
        http_client = httpx.AsyncClient()
        try:
            active_llm = build_llm_chain(
                http_client,
                effective_settings,
                budget=budget,
                force=force,
            )
        except ValueError:
            await http_client.aclose()
            http_client = None
            owns_client = False
            active_llm = None

    try:
        raw_llm = active_llm
        wrapped_llm: BuilderLlm | None = (
            _CancellableBuilderLlm(raw_llm, is_cancelled)
            if raw_llm is not None and is_cancelled is not None
            else raw_llm
        )

        # 4. Extracting claims
        _check_cancelled(is_cancelled)
        _emit(on_progress, "extracting_claims", 0, 1)
        if replay is not None and replay.claims is not None:
            resume_claims, _st = validate_and_filter_claims(replay.claims, redacted.text)
        else:
            if wrapped_llm is None:
                raise BuildFailedError("claims_unavailable")
            try:
                extracted = await extract_claims_with_stats(
                    redacted.text, wrapped_llm, effective_settings
                )
                resume_claims = extracted.resume_claims
                if isinstance(raw_llm, BuilderLlmChain):
                    raw_llm.check_quota()
            except BuildCancelledError:
                raise
            except QuotaLowError:
                raise
            except ClaimExtractionError as exc:
                raise BuildFailedError("claims_unavailable") from exc
        _emit(on_progress, "extracting_claims", 1, 1)

        # 5. Project matching & deterministic planning
        _check_cancelled(is_cancelled)
        _emit(on_progress, "planning", 0, 1)
        selection = select_project(
            resume_claims,
            repo_ref=repo_ref,
            index=index,
            readme_title=readme_title,
            project_name=project_name,
            allow_multi=allow_multi,
        )
        # Synthesize verbatim-grounded headline claim if project lacks a summary claim.
        if selection.projects:
            updated_projects = [
                ensure_headline_claim(proj, redacted.text) for proj in selection.projects
            ]
            primary_updated = (
                next(
                    (p for p in updated_projects if p.name == selection.project.name),
                    updated_projects[0],
                )
                if selection.project is not None
                else updated_projects[0]
            )
            merged_claims = [c for p in updated_projects for c in p.claims]
            selection = selection.model_copy(
                update={
                    "project": primary_updated,
                    "projects": updated_projects,
                    "claims": merged_claims,
                }
            )
        limit_claim_debug: list[tuple[str, list[CodeMatch]]] = []
        if index is not None:
            for c in selection.claims:
                if is_limit_claim(c):
                    cm_c = Claim(id=c.id, text=c.text, technologies=c.technologies)
                    limit_claim_debug.append((c.id, map_claim_to_code(cm_c, index, top_k=5)))
        primary_plans, backfill_plans = plan_node_pools(selection, index, effective_settings)
        _emit(on_progress, "planning", 1, 1)

        # 6. Generating nodes (scoped strictly per selected project)
        proj_name = selection.project.name if selection.project is not None else "Project"
        proj_summary = selection.project.summary if selection.project is not None else ""
        tech_stack = (
            list(selection.project.technologies)
            if selection.project is not None
            else list(resume_claims.skills_technical[:8])
        )
        ctx = NodeGenerationContext(
            mode=mode,
            project_name=proj_name,
            project_summary=proj_summary,
            tech_stack=tech_stack,
            index=index,
            repo_summary=repo_summary,
            min_signals=effective_settings.graph_min_signals,
        )

        def _gen_progress(done: int, total: int) -> None:
            _emit(on_progress, "generating_nodes", done, total)

        _check_cancelled(is_cancelled)
        replay_drafts = replay.drafts if replay is not None else None
        node_results = await generate_nodes(
            primary_plans,
            ctx,
            wrapped_llm,
            concurrency=effective_settings.graph_llm_concurrency,
            budget=budget,
            on_progress=_gen_progress,
            replay_drafts=replay_drafts,
        )

        # 7. Validating, deduplicating, backfilling dropped slots from unused plans
        _check_cancelled(is_cancelled)
        _emit(on_progress, "validating", 0, 1)
        drops: Counter[str] = Counter()
        retries: Counter[str] = Counter()
        raw_drafts: dict[str, NodeDraft] = {}
        valid_nodes: list[QuestionNode] = []

        for res in node_results:
            if res.raw_draft is not None:
                raw_drafts[res.plan.plan_id] = res.raw_draft
            if res.retries > 0:
                for rule in res.violation_rules[:1]:
                    retries[rule] += 1
            if res.node is not None:
                valid_nodes.append(res.node)
            elif res.drop_reason:
                drops[res.drop_reason] += 1

        deduped_nodes, dup_dropped = dedupe_nodes_by_seed(valid_nodes)
        if dup_dropped > 0:
            drops["duplicate_seed_question"] += dup_dropped

        # Backfill up to graph_max_nodes using remaining ranked plans when earlier plans dropped.
        target_nodes = max(0, effective_settings.graph_max_nodes)
        used_openings = [
            op
            for n in deduped_nodes
            if (op := extract_seed_opening(n.seed_question))
        ]
        for bf_plan in backfill_plans:
            if len(deduped_nodes) >= target_nodes:
                break
            _check_cancelled(is_cancelled)
            replay_d = replay_drafts.get(bf_plan.plan_id) if replay_drafts is not None else None
            if replay_d is None and wrapped_llm is None:
                continue
            try:
                bf_res = await generate_node(
                    bf_plan,
                    ctx,
                    wrapped_llm,
                    budget,
                    replay_draft=replay_d,
                    avoid_openings=list(used_openings),
                )
            except BuildCancelledError:
                raise
            except (BudgetExceededError, QuotaLowError):
                logger.warning("backfill_stopped_budget_or_quota plan_id=%s", bf_plan.plan_id)
                break
            node_results.append(bf_res)
            if bf_res.raw_draft is not None:
                raw_drafts[bf_plan.plan_id] = bf_res.raw_draft
            if bf_res.retries > 0:
                for rule in bf_res.violation_rules[:1]:
                    retries[rule] += 1
            if bf_res.node is None:
                if bf_res.drop_reason:
                    drops[bf_res.drop_reason] += 1
                continue
            merged, dup_cnt = dedupe_nodes_by_seed([*deduped_nodes, bf_res.node])
            if dup_cnt > 0:
                drops["duplicate_seed_question"] += dup_cnt
                continue
            deduped_nodes = merged
            new_op = extract_seed_opening(bf_res.node.seed_question)
            if new_op and new_op not in used_openings:
                used_openings.append(new_op)

        ordered_nodes = _order_nodes(node_results, deduped_nodes)
        _emit(on_progress, "validating", 1, 1)

        if len(ordered_nodes) < effective_settings.graph_min_nodes:
            raise InsufficientNodesError(len(ordered_nodes), effective_settings.graph_min_nodes)

        cc_summary: list[CrossCheckSummary] = []
        if index is not None:
            all_techs = list(tech_stack)
            for c in selection.claims:
                all_techs.extend(c.technologies)
            seen_t: set[str] = set()
            uniq_techs: list[str] = []
            for t in all_techs:
                tl = t.strip().lower()
                if tl and tl not in seen_t:
                    seen_t.add(tl)
                    uniq_techs.append(t.strip())
            for f in crosscheck(uniq_techs, index):
                cc_summary.append(
                    CrossCheckSummary(
                        technology=f.technology,
                        status=f.status,
                        confidence=f.confidence,
                    )
                )

        signals_low_nodes = [n.node_id for n in ordered_nodes if n.signals_low]
        if isinstance(active_llm, BuilderLlmChain):
            b_stats = BuilderStats(
                llm_calls=active_llm.calls_made,
                prompt_tokens=active_llm.prompt_tokens,
                completion_tokens=active_llm.completion_tokens,
                models_used=list(active_llm.models_used),
                providers_used=list(active_llm.providers_used),
                latency_ms=active_llm.total_latency_ms,
                pace_wait_ms=active_llm.pace_wait_ms,
                remaining_daily_requests=active_llm.remaining_daily_requests,
                drops_by_reason=dict(sorted(drops.items())),
                retries_by_reason=dict(sorted(retries.items())),
                signals_low_count=len(signals_low_nodes),
            )
        else:
            b_stats = BuilderStats(
                llm_calls=budget.calls_used,
                drops_by_reason=dict(sorted(drops.items())),
                retries_by_reason=dict(sorted(retries.items())),
                signals_low_count=len(signals_low_nodes),
            )

        meta = QuestionGraphMeta(
            mode=mode,
            fallback_reason=fallback_reason,
            project_name=selection.project.name if selection.project is not None else None,
            projects_considered=list(selection.projects_considered),
            repo=repo_summary,
            builder_stats=b_stats,
            secret_warnings=secret_warnings,
            cross_check_summary=cc_summary,
            signals_low_nodes=signals_low_nodes,
            created_at=datetime.now(UTC).isoformat(),
        )
        graph = QuestionGraph(
            nodes=ordered_nodes,
            order=[n.node_id for n in ordered_nodes],
            meta=meta,
        )

        selected_claims: list[tuple[str | None, ResumeClaim]] = []
        if selection.projects:
            for proj in selection.projects:
                for claim in proj.claims:
                    selected_claims.append((proj.name, claim))
        elif selection.project is not None:
            for claim in selection.claims:
                selected_claims.append((selection.project.name, claim))

        _emit(on_progress, "done", 1, 1)
        return GraphBuildOutcome(
            graph=graph,
            claims=resume_claims,
            raw_drafts=raw_drafts,
            node_results=node_results,
            selected_claims=selected_claims,
            limit_claim_debug=limit_claim_debug,
        )
    finally:
        if owns_client and http_client is not None:
            await http_client.aclose()


async def build_question_graph(
    resume_pdf_bytes: bytes,
    repo_url: str | None,
    settings: Settings,
    *,
    llm: BuilderLlm | None = None,
    on_progress: ProgressFn | None = None,
    replay: ReplayBundle | None = None,
    force: bool = False,
    project_name: str | None = None,
    max_nodes: int | None = None,
    allow_multi: bool = False,
    is_cancelled: Callable[[], bool] | None = None,
) -> QuestionGraph:
    """Build and return an in-memory QuestionGraph."""
    outcome = await build_question_graph_with_drafts(
        resume_pdf_bytes,
        repo_url,
        settings,
        llm=llm,
        on_progress=on_progress,
        replay=replay,
        force=force,
        project_name=project_name,
        max_nodes=max_nodes,
        allow_multi=allow_multi,
        is_cancelled=is_cancelled,
    )
    return outcome.graph
