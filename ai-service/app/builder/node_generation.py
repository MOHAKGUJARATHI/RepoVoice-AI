"""Per-plan QuestionNode generation with repair, signal patch, and opening diversity."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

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
    Violation,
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
_SIGNALS_PATCH_MAX_TOKENS = 400


class SignalsPatch(BaseModel):
    """Minimal JSON payload for adding missing expected_signals."""

    model_config = ConfigDict(extra="forbid")

    expected_signals: list[str]


def _slugify(value: str, max_len: int = 32) -> str:
    slug = _SLUG_RE.sub("-", value.lower()).strip("-")
    return slug[:max_len].strip("-") or "node"


def _make_base_node_id(plan: NodePlan) -> str:
    if plan.node_type == "overview":
        return "overview"
    if plan.node_type == "cross_check" and plan.finding is not None:
        return f"cross-check-{_slugify(plan.finding.technology)}"
    if plan.topic in ("route_chain", "core_handler"):
        prefix = "discovery" if plan.source == "discovery" else "code"
        return f"{prefix}-{_slugify(plan.topic)}"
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
    min_signals: int = 2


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
    signals_low: bool = False
    violation_rules: list[str] = field(default_factory=_empty_str_list)
    offending_tokens: list[str] = field(default_factory=_empty_str_list)


def _collect_offending_tokens(violations: list[Violation]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for v in violations:
        for tok in v.tokens:
            low = tok.lower()
            if low not in seen:
                seen.add(low)
                out.append(tok)
    return out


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
    *,
    signals_low: bool = False,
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
        signals_low=signals_low,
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


async def _call_llm_for_signals_patch(
    llm: BuilderLlm,
    concept: str,
    seed_question: str,
    existing_signals: list[str],
    budget: BuildBudget | None,
) -> list[str]:
    system = (
        "Return valid JSON ONLY matching {\"expected_signals\": [str]}.\n"
        "Add 2-4 concise concept phrases (each <= 60 chars) an excellent answer should cover "
        "WITHOUT inventing any code identifier, file path, URL, email, or unsupported technology."
    )
    user = (
        f"concept: {concept}\n"
        f"existing_signals_count: {len(existing_signals)}\n"
        f"question_topic_only: {seed_question}"
    )
    if isinstance(llm, BuilderLlmChain):
        res = await llm.generate_json(
            system,
            user,
            SignalsPatch,
            max_completion_tokens=_SIGNALS_PATCH_MAX_TOKENS,
        )
        llm.check_quota()
        return list(res.parsed.expected_signals)
    if budget is not None:
        budget.consume()
    res = await llm.generate_json(system, user, SignalsPatch)
    return list(res.parsed.expected_signals)


def _merge_signals(existing: list[str], additions: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *additions]:
        clean = item.strip()
        low = clean.lower()
        if clean and low not in seen:
            seen.add(low)
            out.append(clean)
        if len(out) >= 6:
            break
    return out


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
            min_signals=ctx.min_signals,
        )
        if not check.is_valid:
            first_rule = check.violations[0].rule
            return NodeResult(
                plan=plan,
                raw_draft=replay_draft,
                drop_reason=first_rule,
                signals_removed=check.signals_removed,
                wrong_answers_removed=check.wrong_answers_removed,
                signals_low=check.signals_low,
                violation_rules=[v.rule for v in check.violations],
                offending_tokens=_collect_offending_tokens(check.violations),
            )
        return NodeResult(
            plan=plan,
            node=_assemble_node(
                plan,
                check.draft,
                ctx.mode,
                ctx.project_name,
                signals_low=check.signals_low,
            ),
            raw_draft=replay_draft,
            signals_removed=check.signals_removed,
            wrong_answers_removed=check.wrong_answers_removed,
            signals_low=check.signals_low,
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
        min_signals=ctx.min_signals,
    )
    if check.is_valid:
        return NodeResult(
            plan=plan,
            node=_assemble_node(
                plan,
                check.draft,
                ctx.mode,
                ctx.project_name,
                signals_low=check.signals_low,
            ),
            raw_draft=draft,
            signals_removed=check.signals_removed,
            wrong_answers_removed=check.wrong_answers_removed,
            signals_low=check.signals_low,
        )

    # If expected_signals_count is the ONLY violation and signals are too few, run a tiny patch.
    only_low_signals = (
        len(check.violations) == 1
        and check.violations[0].rule == "expected_signals_count"
        and len(check.draft.expected_signals) < ctx.min_signals
    )
    if only_low_signals:
        logger.warning("node_signals_patch plan_id=%s", plan.plan_id)
        try:
            extra_sigs = await _call_llm_for_signals_patch(
                llm,
                check.draft.concept,
                check.draft.seed_question,
                check.draft.expected_signals,
                budget,
            )
        except (BudgetExceededError, QuotaLowError):
            raise
        except BuilderLlmError as exc:
            return NodeResult(
                plan=plan,
                raw_draft=draft,
                retries=1,
                drop_reason=f"llm_{exc.category}",
                signals_removed=check.signals_removed,
                wrong_answers_removed=check.wrong_answers_removed,
                violation_rules=[v.rule for v in check.violations],
                offending_tokens=_collect_offending_tokens(check.violations),
            )
        patched_draft = check.draft.model_copy(
            update={"expected_signals": _merge_signals(check.draft.expected_signals, extra_sigs)}
        )
        check_patch = validate_node_draft(
            patched_draft,
            plan,
            ctx.index,
            ctx.mode,
            project_name=effective_proj,
            avoid_openings=avoid_openings,
            min_signals=ctx.min_signals,
        )
        if check_patch.is_valid:
            return NodeResult(
                plan=plan,
                node=_assemble_node(
                    plan,
                    check_patch.draft,
                    ctx.mode,
                    ctx.project_name,
                    signals_low=check_patch.signals_low,
                ),
                raw_draft=patched_draft,
                retries=1,
                signals_removed=check.signals_removed + check_patch.signals_removed,
                wrong_answers_removed=check.wrong_answers_removed,
                signals_low=check_patch.signals_low,
                violation_rules=[v.rule for v in check.violations],
            )
        return NodeResult(
            plan=plan,
            raw_draft=patched_draft,
            retries=1,
            drop_reason=check_patch.violations[0].rule,
            signals_removed=check.signals_removed + check_patch.signals_removed,
            wrong_answers_removed=check.wrong_answers_removed,
            violation_rules=[v.rule for v in check_patch.violations],
            offending_tokens=_collect_offending_tokens(check_patch.violations),
        )

    # One repair retry listing violated rule names and offending identifiers/techs only.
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
            offending_tokens=_collect_offending_tokens(check.violations),
        )

    check2 = validate_node_draft(
        repaired_draft,
        plan,
        ctx.index,
        ctx.mode,
        project_name=effective_proj,
        avoid_openings=avoid_openings,
        min_signals=ctx.min_signals,
    )
    if check2.is_valid:
        return NodeResult(
            plan=plan,
            node=_assemble_node(
                plan,
                check2.draft,
                ctx.mode,
                ctx.project_name,
                signals_low=check2.signals_low,
            ),
            raw_draft=repaired_draft,
            retries=1,
            signals_removed=check2.signals_removed,
            wrong_answers_removed=check2.wrong_answers_removed,
            signals_low=check2.signals_low,
            violation_rules=[v.rule for v in check.violations],
        )

    return NodeResult(
        plan=plan,
        raw_draft=repaired_draft,
        retries=1,
        drop_reason=check2.violations[0].rule,
        signals_removed=check2.signals_removed,
        wrong_answers_removed=check2.wrong_answers_removed,
        signals_low=check2.signals_low,
        violation_rules=[v.rule for v in check2.violations],
        offending_tokens=_collect_offending_tokens(check2.violations),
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
