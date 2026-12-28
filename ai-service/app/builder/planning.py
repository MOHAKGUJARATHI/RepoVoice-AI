"""Deterministic Question Graph node planner (no LLM calls)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from app.builder.claims import ResumeClaim
from app.builder.project_match import ProjectSelection
from app.config import Settings
from app.ingest.claim_mapping import (
    Claim,
    CodeMatch,
    CrossCheckFinding,
    crosscheck,
    map_claim_to_code,
)
from app.ingest.code_index import (
    MAX_SNIPPET_BYTES,
    MAX_SNIPPET_LINES,
    CodeIndex,
)

HIGH_VALUE_CAPABILITIES: frozenset[str] = frozenset(
    {
        "hmac_signature",
        "jwt",
        "rate_limit",
        "webhook",
        "queue",
        "redis",
        "file_upload",
        "stripe",
    }
)
MAX_CROSS_CHECK_NODES = 2
MAX_CODE_NODES_PER_FILE = 2


class EvidenceBundle(BaseModel):
    """Redacted code snippet and metadata attached to a planned code node."""

    file: str
    symbol: str | None = None
    start_line: int
    end_line: int
    snippet: str = ""
    route: str | None = None
    reasons: list[str] = []


class NodePlan(BaseModel):
    """Single deterministic node plan ready for T3.3b LLM generation."""

    plan_id: str
    node_type: Literal["overview", "code", "claim", "cross_check"]
    claim: ResumeClaim | None = None
    technologies: list[str] = []
    evidence: list[EvidenceBundle] = []
    finding: CrossCheckFinding | None = None
    priority: int


@dataclass(frozen=True)
class _CodeCandidate:
    rank_score: int
    claim: ResumeClaim
    bundle: EvidenceBundle
    dedupe_key: tuple[str, str]


def _cap_snippet(text: str) -> str:
    lines = text.splitlines()[:MAX_SNIPPET_LINES]
    joined = "\n".join(lines)
    encoded = joined.encode("utf-8")
    if len(encoded) > MAX_SNIPPET_BYTES:
        joined = encoded[:MAX_SNIPPET_BYTES].decode("utf-8", errors="ignore")
    return joined


def _snippet_for_match(match: CodeMatch, index: CodeIndex) -> str:
    for sym in index.symbols:
        if (
            sym.file == match.file
            and sym.name == match.symbol
            and sym.start_line == match.start_line
        ):
            return _cap_snippet(sym.snippet)
    # Fallback: resolve handler symbol if match is a route pointing to a known symbol.
    if match.route is not None and match.symbol is not None:
        for sym in index.symbols:
            if sym.name == match.symbol:
                return _cap_snippet(sym.snippet)
    return ""


def _route_has_middleware(match: CodeMatch, index: CodeIndex) -> bool:
    if match.route is None:
        return False
    for route in index.routes:
        label = f"{route.method.upper()} {route.full_path or route.path}"
        if label == match.route and route.file == match.file and route.line == match.start_line:
            return len(route.middleware) > 0
    return False


def _high_value_cap_bonus(match: CodeMatch, index: CodeIndex) -> int:
    tags_hit: set[str] = set()
    for hit in index.capabilities:
        if (
            hit.file == match.file
            and match.start_line <= hit.line <= match.end_line
            and hit.tag.lower() in HIGH_VALUE_CAPABILITIES
        ):
            tags_hit.add(hit.tag.lower())
    return len(tags_hit) * 3


def _score_code_candidate(match: CodeMatch, index: CodeIndex) -> int:
    score = match.score
    if any(r.startswith("evidence_lines:") for r in match.reasons):
        score += 4
    if _route_has_middleware(match, index):
        score += 3
    score += _high_value_cap_bonus(match, index)
    span = match.end_line - match.start_line + 1
    if 8 <= span <= 80:
        score += 2
    return score


def _project_technologies(selection: ProjectSelection) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for proj in selection.projects:
        for tech in proj.technologies:
            key = tech.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(tech.strip())
    for claim in selection.claims:
        for tech in claim.technologies:
            key = tech.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(tech.strip())
    return out


def _plan_resume_only(selection: ProjectSelection, max_nodes: int) -> list[NodePlan]:
    if max_nodes <= 0:
        return []
    plans: list[NodePlan] = [
        NodePlan(
            plan_id="p1",
            node_type="overview",
            technologies=_project_technologies(selection),
            priority=1000,
        )
    ]
    ranked_claims = sorted(
        selection.claims,
        key=lambda c: (-len({t.lower() for t in c.technologies}), -len(c.text), c.id),
    )
    for claim in ranked_claims[: max(0, max_nodes - 1)]:
        prio = 100 + len({t.lower() for t in claim.technologies}) * 10 + min(len(claim.text), 200)
        plans.append(
            NodePlan(
                plan_id=f"p{len(plans) + 1}",
                node_type="claim",
                claim=claim,
                technologies=list(claim.technologies),
                evidence=[],
                finding=None,
                priority=prio,
            )
        )
    return plans


def plan_nodes(
    selection: ProjectSelection,
    index: CodeIndex | None,
    settings: Settings,
) -> list[NodePlan]:
    """Deterministically plan up to GRAPH_MAX_NODES interview nodes (no LLM calls)."""
    max_nodes = max(0, settings.graph_max_nodes)
    max_claims = max(0, settings.graph_max_claims)
    if max_nodes == 0:
        return []

    if index is None:
        return _plan_resume_only(selection, max_nodes)

    overview = NodePlan(
        plan_id="p1",
        node_type="overview",
        technologies=_project_technologies(selection),
        priority=1000,
    )

    claims_to_consider = selection.claims[:max_claims]
    code_candidates: list[_CodeCandidate] = []
    unmatched_claims: list[ResumeClaim] = []
    cross_check_findings: dict[str, CrossCheckFinding] = {}

    for claim in claims_to_consider:
        cm_claim = Claim(id=claim.id, text=claim.text, technologies=claim.technologies)
        matches = map_claim_to_code(cm_claim, index, top_k=3)
        if not matches:
            unmatched_claims.append(claim)
        else:
            for match in matches:
                bundle = EvidenceBundle(
                    file=match.file,
                    symbol=match.symbol,
                    start_line=match.start_line,
                    end_line=match.end_line,
                    snippet=_snippet_for_match(match, index),
                    route=match.route,
                    reasons=list(match.reasons),
                )
                dedupe_key = (
                    match.file,
                    match.symbol or match.route or str(match.start_line),
                )
                code_candidates.append(
                    _CodeCandidate(
                        rank_score=_score_code_candidate(match, index),
                        claim=claim,
                        bundle=bundle,
                        dedupe_key=dedupe_key,
                    )
                )

        if claim.technologies:
            for finding in crosscheck(claim.technologies, index):
                if finding.status == "missing" and finding.confidence == "high":
                    key = finding.technology.strip().lower()
                    if key not in cross_check_findings:
                        cross_check_findings[key] = finding

    # Also cross-check selected project-level technologies for high-confidence gaps.
    proj_techs = _project_technologies(selection)
    if proj_techs:
        for finding in crosscheck(proj_techs, index):
            if finding.status == "missing" and finding.confidence == "high":
                key = finding.technology.strip().lower()
                if key not in cross_check_findings:
                    cross_check_findings[key] = finding

    cc_plans: list[NodePlan] = []
    for tech_key in sorted(cross_check_findings)[:MAX_CROSS_CHECK_NODES]:
        finding = cross_check_findings[tech_key]
        cc_plans.append(
            NodePlan(
                plan_id="",
                node_type="cross_check",
                technologies=[finding.technology],
                evidence=[],
                finding=finding,
                priority=500,
            )
        )

    # Deduplicate symbols and cap at MAX_CODE_NODES_PER_FILE per file, deterministic tie-breaks.
    code_candidates.sort(
        key=lambda c: (
            -c.rank_score,
            c.bundle.file,
            c.bundle.start_line,
            c.bundle.symbol or "",
            c.bundle.route or "",
        )
    )
    seen_symbols: set[tuple[str, str]] = set()
    per_file_counts: dict[str, int] = {}
    code_plans: list[NodePlan] = []
    for cand in code_candidates:
        if cand.dedupe_key in seen_symbols:
            continue
        if per_file_counts.get(cand.bundle.file, 0) >= MAX_CODE_NODES_PER_FILE:
            continue
        seen_symbols.add(cand.dedupe_key)
        per_file_counts[cand.bundle.file] = per_file_counts.get(cand.bundle.file, 0) + 1
        code_plans.append(
            NodePlan(
                plan_id="",
                node_type="code",
                claim=cand.claim,
                technologies=list(cand.claim.technologies),
                evidence=[cand.bundle],
                finding=None,
                priority=cand.rank_score,
            )
        )

    claim_only_plans = [
        NodePlan(
            plan_id="",
            node_type="claim",
            claim=claim,
            technologies=list(claim.technologies),
            evidence=[],
            finding=None,
            priority=10 + len(claim.technologies),
        )
        for claim in unmatched_claims
    ]

    # Order: overview, one cross_check inside first 3 slots if any, code plans, remaining cc,
    # then claim-only plans; cap at GRAPH_MAX_NODES.
    ordered: list[NodePlan] = [overview]
    remaining_cc = list(cc_plans)
    if remaining_cc and max_nodes >= 2:
        ordered.append(remaining_cc.pop(0))
    for plan in code_plans:
        if len(ordered) >= max_nodes:
            break
        ordered.append(plan)
    for plan in remaining_cc:
        if len(ordered) >= max_nodes:
            break
        ordered.append(plan)
    for plan in claim_only_plans:
        if len(ordered) >= max_nodes:
            break
        ordered.append(plan)

    final_plans: list[NodePlan] = []
    for idx, plan in enumerate(ordered[:max_nodes], start=1):
        final_plans.append(plan.model_copy(update={"plan_id": f"p{idx}"}))
    return final_plans
