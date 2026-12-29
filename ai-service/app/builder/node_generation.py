"""Per-plan QuestionNode generation with one-shot repair, opening diversity, and concurrency."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from app.builder.llm import (
    NODE_DRAFT_MAX_COMPLETION_TOKENS,
    BudgetExceededError,
    BuildBudget,
    BuilderLlm,
    BuilderLlmChain,
    BuilderLlmError,
    QuotaLowError,
)
from app.builder.node_prompts import build_node_messages
from app.builder.node_validators import (
    extract_seed_opening,
    format_violations_for_repair,
    validate_node_draft,
)
from app.builder.planning import NodePlan
from app.builder.schemas import (
    GroundingRef,
    NodeDraft,
    NodeSource,
    QuestionNode,
    RepoSummary,
    SourceMode,
)
from app.ingest.code_index import CodeIndex

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(value: str, max_len: int = 32) -> str:
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    return slug[:max_len].strip("-") or "node"


def _make_base_node_id(plan: NodePlan) -> str:
    if plan.node_type == "overview":
        return "overview"
    if plan.node_type == "cross_check" and plan.finding is not None:
        return f"cross-check-{_slugify(plan.finding.technology)}"
    if plan.source == "discovery":
        topic = plan.topic or (plan.technologies[0] if plan.technologies else plan.plan_id)
        return f"discovery-{_slugify(topic)}"
    if plan.node_type == "code" and plan.evidence:
        ev = plan.evidence[0]
        label = ev.symbol or ev.route or ev.file.rsplit("/", 1)[-1]
        return f"code-{_slugify(label)}"
    if plan.claim is not None:
        return f"claim-{_slugify(plan.claim.id)}"
    return f"node-{_slugify(plan.plan_id)}"


@dataclass(frozen=True)
class NodeGenerationContext:
    """Shared context for generating all planned nodes of one interview graph."""

    mode: SourceMode
    project_name: str
    project_summary: str
    tech_stack: list[str]
    index: CodeIndex | None = None
    repo_summary: RepoSummary | None = None
    max_completion_tokens: int = NODE_DRAFT_MAX_COMPLETION_TOKENS


def _empty_str_list() -> list[str]:
    return []


@dataclass
class NodeResult:
    """Outcome of generating and validating one NodePlan."""

    plan: NodePlan
    node: QuestionNode | None = None
    raw_draft: NodeDraft | None = None
    retries: int = 0
    drop_reason: str | None = None
    signals_removed: int = 0
    wrong_answers_removed: int = 0
    violation_rules: list[str] = field(default_factory=_empty_str_list)


def _node_source_from_plan(plan: NodePlan) -> NodeSource:
    if plan.node_type == "overview":
        return "overview"
    if plan.source == "discovery":
        return "discovery"
    return "claim"


def _assemble_node(
    plan: NodePlan,
    draft: NodeDraft,
    mode: SourceMode,
    default_project_name: str,
) -> QuestionNode:
    file_ref: str | None = None
    grounding: list[GroundingRef] = []
    if mode == "github" and plan.evidence:
        primary = plan.evidence[0]
        file_ref = f"{primary.file}:{primary.start_line}"
        grounding = [
            GroundingRef(
                file=ev.file,
                start_line=ev.start_line,
                end_line=ev.end_line,
                symbol=ev.symbol,
            )
            for ev in plan.evidence
        ]
    is_discovery = plan.source == "discovery"
    return QuestionNode(
        node_id=_make_base_node_id(plan),
        source_mode=mode,
        node_type=plan.node_type,
        source=_node_source_from_plan(plan),
        project_name=plan.project_name or default_project_name,
        plan_id=plan.plan_id,
        claim_id=(plan.claim.id if (plan.claim is not None and not is_discovery) else None),
        file_ref=file_ref,
        resume_claim=(
            plan.claim.text if (plan.claim is not None and not is_discovery) else None
        ),
        concept=draft.concept,
        seed_question=draft.seed_question,
        expected_signals=draft.expected_signals,
        common_wrong_answers=draft.common_wrong_answers,
        probes=draft.probes,
        difficulty=draft.difficulty,
        grounding=grounding,
        audio_ids=None,
    )


async def _call_llm_for_draft(
    llm: BuilderLlm,
    system: str,
    user: str,
    budget: BuildBudget | None,
    max_completion_tokens: int,
) -> NodeDraft:
    if isinstance(llm, BuilderLlmChain):
        res = await llm.generate_json(
            system,
            user,
            NodeDraft,
            max_completion_tokens=max_completion_tokens,
        )
        llm.check_quota()
        return res.parsed
    if budget is not None:
        budget.consume()
    res = await llm.generate_json(system, user, NodeDraft)
    return res.parsed


async def generate_node(
    plan: NodePlan,
    ctx: NodeGenerationContext,
    llm: BuilderLlm | None,
    budget: BuildBudget | None = None,
    *,
    replay_draft: NodeDraft | None = None,
    avoid_openings: list[str] | None = None,
) -> NodeResult:
    """Generate and validate one QuestionNode, retrying once on validator violations."""
    effective_proj = plan.project_name or ctx.project_name
    if replay_draft is not None:
        check = validate_node_draft(
            replay_draft,
            plan,
            ctx.index,
            ctx.mode,
            project_name=effective_proj,
            avoid_openings=avoid_openings,
        )
        if not check.is_valid:
            first_rule = check.violations[0].rule
            return NodeResult(
                plan=plan,
                raw_draft=replay_draft,
                drop_reason=first_rule,
                signals_removed=check.signals_removed,
                wrong_answers_removed=check.wrong_answers_removed,
                violation_rules=[v.rule for v in check.violations],
            )
        return NodeResult(
            plan=plan,
            node=_assemble_node(plan, check.draft, ctx.mode, ctx.project_name),
            raw_draft=replay_draft,
            signals_removed=check.signals_removed,
            wrong_answers_removed=check.wrong_answers_removed,
        )

    if llm is None:
        return NodeResult(plan=plan, drop_reason="llm_unavailable")

    system, user = build_node_messages(
        plan,
        mode=ctx.mode,
        project_name=ctx.project_name,
        project_summary=ctx.project_summary,
        tech_stack=ctx.tech_stack,
        repo_summary=ctx.repo_summary,
        avoid_openings=avoid_openings,
    )

    try:
        draft = await _call_llm_for_draft(llm, system, user, budget, ctx.max_completion_tokens)
    except (BudgetExceededError, QuotaLowError):
        raise
    except BuilderLlmError as exc:
        logger.warning("node_gen_failed plan_id=%s category=%s", plan.plan_id, exc.category)
        return NodeResult(plan=plan, drop_reason=f"llm_{exc.category}")

    check = validate_node_draft(
        draft,
        plan,
        ctx.index,
        ctx.mode,
        project_name=effective_proj,
        avoid_openings=avoid_openings,
    )
    if check.is_valid:
        return NodeResult(
            plan=plan,
            node=_assemble_node(plan, check.draft, ctx.mode, ctx.project_name),
            raw_draft=draft,
            signals_removed=check.signals_removed,
            wrong_answers_removed=check.wrong_answers_removed,
        )

    # One repair retry listing violated rule names and offending tokens only.
    repair_note = format_violations_for_repair(check.violations)
    logger.warning(
        "node_repair_retry plan_id=%s rules=%s",
        plan.plan_id,
        ",".join(v.rule for v in check.violations),
    )
    try:
        repaired_draft = await _call_llm_for_draft(
            llm,
            f"{system}\n\n{repair_note}",
            user,
            budget,
            ctx.max_completion_tokens,
        )
    except (BudgetExceededError, QuotaLowError):
        raise
    except BuilderLlmError as exc:
        return NodeResult(
            plan=plan,
            raw_draft=draft,
            retries=1,
            drop_reason=f"llm_{exc.category}",
            violation_rules=[v.rule for v in check.violations],
        )

    check2 = validate_node_draft(
        repaired_draft,
        plan,
        ctx.index,
        ctx.mode,
        project_name=effective_proj,
        avoid_openings=avoid_openings,
    )
    if check2.is_valid:
        return NodeResult(
            plan=plan,
            node=_assemble_node(plan, check2.draft, ctx.mode, ctx.project_name),
            raw_draft=repaired_draft,
            retries=1,
            signals_removed=check2.signals_removed,
            wrong_answers_removed=check2.wrong_answers_removed,
            violation_rules=[v.rule for v in check.violations],
        )

    return NodeResult(
        plan=plan,
        raw_draft=repaired_draft,
        retries=1,
        drop_reason=check2.violations[0].rule,
        signals_removed=check2.signals_removed,
        wrong_answers_removed=check2.wrong_answers_removed,
        violation_rules=[v.rule for v in check2.violations],
    )


async def generate_nodes(
    plans: list[NodePlan],
    ctx: NodeGenerationContext,
    llm: BuilderLlm | None,
    *,
    concurrency: int = 1,
    budget: BuildBudget | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    replay_drafts: dict[str, NodeDraft] | None = None,
    initial_avoid_openings: list[str] | None = None,
) -> list[NodeResult]:
    """Generate all planned nodes with opening diversity and bounded concurrency."""
    total = len(plans)
    used_openings: list[str] = list(initial_avoid_openings or [])

    if concurrency <= 1:
        seq_results: list[NodeResult] = []
        for idx, plan in enumerate(plans, start=1):
            replay_d = replay_drafts.get(plan.plan_id) if replay_drafts is not None else None
            res = await generate_node(
                plan,
                ctx,
                llm,
                budget,
                replay_draft=replay_d,
                avoid_openings=list(used_openings),
            )
            if res.node is not None:
                op = extract_seed_opening(res.node.seed_question)
                if op and op not in used_openings:
                    used_openings.append(op)
            seq_results.append(res)
            if on_progress is not None:
                on_progress(idx, total)
        return seq_results

    sem = asyncio.Semaphore(max(1, concurrency))
    completed = 0
    results: list[NodeResult | None] = [None] * total

    async def _worker(idx: int, plan: NodePlan) -> None:
        nonlocal completed
        replay_d = replay_drafts.get(plan.plan_id) if replay_drafts is not None else None
        async with sem:
            res = await generate_node(
                plan,
                ctx,
                llm,
                budget,
                replay_draft=replay_d,
                avoid_openings=list(used_openings),
            )
        results[idx] = res
        completed += 1
        if on_progress is not None:
            on_progress(completed, total)

    if total > 0:
        tasks = [asyncio.create_task(_worker(i, p)) for i, p in enumerate(plans)]
        try:
            await asyncio.gather(*tasks)
        except Exception:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    return [r for r in results if r is not None]
