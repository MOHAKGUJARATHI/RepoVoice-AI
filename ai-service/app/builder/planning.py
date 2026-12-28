"""Deterministic Question Graph node planner (no LLM calls)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from app.builder.claims import ResumeClaim
from app.builder.project_match import ProjectSelection
from app.config import Settings
from app.ingest.claim_mapping import (
    TECH_TO_CAPABILITY,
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
    SymbolEntry,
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
DISCOVERY_PRIORITY_TOPICS: tuple[tuple[str, str], ...] = (
    ("webhook", "payment webhook"),
    ("hmac_signature", "webhook signature verification"),
    ("queue", "scheduled job"),
    ("rate_limit", "rate limiting"),
    ("file_upload", "file upload"),
    ("redis", "redis caching"),
    ("jwt", "auth middleware"),
    ("error_middleware", "error-handling middleware"),
    ("stripe", "payment integration"),
)
EXCLUDED_DISCOVERY_TAGS: frozenset[str] = frozenset(
    {"cors", "helmet", "express", "react_hooks", "dotenv", "tests", "docker", "ci"}
)
MAX_CROSS_CHECK_NODES = 2
MAX_DISCOVERY_NODES = 2
MAX_CODE_NODES_PER_FILE = 2
DISCOVERY_PRIORITY = 15

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")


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
    source: Literal["overview", "cross_check", "claim", "discovery"] = "claim"
    topic: str | None = None
    claim: ResumeClaim | None = None
    technologies: list[str] = []
    evidence: list[EvidenceBundle] = []
    finding: CrossCheckFinding | None = None
    priority: int


@dataclass(frozen=True)
class _CodeCandidate:
    rank_score: float
    claim: ResumeClaim
    bundle: EvidenceBundle
    dedupe_key: tuple[str, str]


def _symbol_tokens(name: str | None) -> set[str]:
    if not name:
        return set()
    expanded = _CAMEL_RE.sub(" ", name)
    return {p.lower() for p in _SPLIT_RE.split(expanded) if len(p) >= 2}


def symbol_name_overlap(a: str | None, b: str | None) -> float:
    """Jaccard token overlap between two symbol names."""
    ta = _symbol_tokens(a)
    tb = _symbol_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _is_near_duplicate(cand: EvidenceBundle, chosen: list[EvidenceBundle]) -> bool:
    for prev in chosen:
        if prev.file != cand.file:
            continue
        if prev.symbol and cand.symbol and prev.symbol == cand.symbol:
            return True
        if prev.route and cand.route and prev.route == cand.route:
            return True
        if symbol_name_overlap(prev.symbol, cand.symbol) > 0.6:
            return True
    return False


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


def _score_code_candidate(match: CodeMatch, index: CodeIndex) -> float:
    score = float(match.score)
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


def _covered_capability_tags(
    selection: ProjectSelection,
    chosen_bundles: list[EvidenceBundle],
    index: CodeIndex,
) -> set[str]:
    covered: set[str] = set()
    for tech in _project_technologies(selection):
        tag = TECH_TO_CAPABILITY.get(tech.strip().lower())
        if tag is not None:
            covered.add(tag.lower())
    for bundle in chosen_bundles:
        if bundle.symbol is None:
            continue
        for hit in index.capabilities:
            if (
                hit.evidence_kind in ("call", "import")
                and hit.file == bundle.file
                and bundle.start_line <= hit.line <= bundle.end_line
            ):
                covered.add(hit.tag.lower())
    return covered


def _enclosing_symbol(file_path: str, line: int, index: CodeIndex) -> SymbolEntry | None:
    matches = [
        sym
        for sym in index.symbols
        if sym.file == file_path and sym.start_line <= line <= sym.end_line
    ]
    if not matches:
        return None
    matches.sort(key=lambda s: (s.end_line - s.start_line, s.start_line, s.name))
    return matches[0]


def _find_error_middleware_symbol(index: CodeIndex) -> SymbolEntry | None:
    """Find Express 4-arg error middleware (err, req, res, next) or *error*handler* symbols."""
    candidates: list[SymbolEntry] = []
    for sym in index.symbols:
        lower = sym.name.lower()
        is_named_err = "error" in lower and ("handler" in lower or "middleware" in lower)
        is_four_arg = len(sym.params) == 4 and any(
            p.lower() in ("err", "error") for p in sym.params[:1]
        )
        if is_named_err or is_four_arg:
            candidates.append(sym)
    candidates.sort(key=lambda s: (s.file, s.start_line, s.name))
    return candidates[0] if candidates else None


def _build_discovery_plans(
    covered_tags: set[str],
    chosen_bundles: list[EvidenceBundle],
    per_file_counts: dict[str, int],
    index: CodeIndex,
) -> list[NodePlan]:
    discovery: list[NodePlan] = []
    local_chosen = list(chosen_bundles)
    local_counts = dict(per_file_counts)

    for cap_tag, topic_hint in DISCOVERY_PRIORITY_TOPICS:
        if len(discovery) >= MAX_DISCOVERY_NODES:
            break
        if cap_tag in EXCLUDED_DISCOVERY_TAGS or cap_tag in covered_tags:
            continue

        picked_bundle: EvidenceBundle | None = None
        if cap_tag == "error_middleware":
            err_sym = _find_error_middleware_symbol(index)
            if err_sym is not None and local_counts.get(err_sym.file, 0) < MAX_CODE_NODES_PER_FILE:
                cand = EvidenceBundle(
                    file=err_sym.file,
                    symbol=err_sym.name,
                    start_line=err_sym.start_line,
                    end_line=err_sym.end_line,
                    snippet=_cap_snippet(err_sym.snippet),
                    route=None,
                    reasons=[
                        "discovery:error_middleware",
                        f"evidence_lines:{err_sym.file}:{err_sym.start_line}",
                    ],
                )
                if not _is_near_duplicate(cand, local_chosen):
                    picked_bundle = cand
        else:
            cap_hits = [
                h
                for h in index.capabilities
                if h.tag.lower() == cap_tag and h.evidence_kind in ("call", "import")
            ]
            cap_hits.sort(key=lambda h: (0 if h.evidence_kind == "call" else 1, h.file, h.line))
            for hit in cap_hits:
                sym = _enclosing_symbol(hit.file, hit.line, index)
                if sym is None:
                    continue
                if local_counts.get(sym.file, 0) >= MAX_CODE_NODES_PER_FILE:
                    continue
                cand = EvidenceBundle(
                    file=sym.file,
                    symbol=sym.name,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    snippet=_cap_snippet(sym.snippet),
                    route=None,
                    reasons=[
                        f"discovery:{cap_tag}",
                        f"evidence_lines:{hit.file}:{hit.line}",
                    ],
                )
                if not _is_near_duplicate(cand, local_chosen):
                    picked_bundle = cand
                    break

        if picked_bundle is not None:
            local_chosen.append(picked_bundle)
            local_counts[picked_bundle.file] = local_counts.get(picked_bundle.file, 0) + 1
            covered_tags.add(cap_tag)
            discovery.append(
                NodePlan(
                    plan_id="",
                    node_type="code",
                    source="discovery",
                    topic=topic_hint,
                    claim=None,
                    technologies=[cap_tag],
                    evidence=[picked_bundle],
                    finding=None,
                    priority=DISCOVERY_PRIORITY,
                )
            )

    return discovery


def _plan_resume_only(selection: ProjectSelection, max_nodes: int) -> list[NodePlan]:
    if max_nodes <= 0:
        return []
    plans: list[NodePlan] = [
        NodePlan(
            plan_id="p1",
            node_type="overview",
            source="overview",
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
                source="claim",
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
        source="overview",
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
                if match.symbol is None and match.route is None:
                    continue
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
                source="cross_check",
                technologies=[finding.technology],
                evidence=[],
                finding=finding,
                priority=500,
            )
        )

    code_candidates.sort(
        key=lambda c: (
            -c.rank_score,
            c.bundle.file,
            c.bundle.start_line,
            c.bundle.symbol or "",
            c.bundle.route or "",
        )
    )

    chosen_bundles: list[EvidenceBundle] = []
    per_file_counts: dict[str, int] = {}
    chosen_claims_first_pass: set[str] = set()
    first_pass_plans: list[NodePlan] = []
    leftover_cands: list[_CodeCandidate] = []

    # First pass: at most 1 evidence bundle per claim.
    for cand in code_candidates:
        if cand.claim.id in chosen_claims_first_pass:
            leftover_cands.append(cand)
            continue
        if per_file_counts.get(cand.bundle.file, 0) >= MAX_CODE_NODES_PER_FILE:
            continue
        if _is_near_duplicate(cand.bundle, chosen_bundles):
            continue
        chosen_claims_first_pass.add(cand.claim.id)
        chosen_bundles.append(cand.bundle)
        per_file_counts[cand.bundle.file] = per_file_counts.get(cand.bundle.file, 0) + 1
        first_pass_plans.append(
            NodePlan(
                plan_id="",
                node_type="code",
                source="claim",
                claim=cand.claim,
                technologies=list(cand.claim.technologies),
                evidence=[cand.bundle],
                finding=None,
                priority=round(cand.rank_score),
            )
        )

    # Second pass: fill additional code candidates (respecting distinct/near-dup/per-file caps).
    second_pass_plans: list[NodePlan] = []
    for cand in leftover_cands:
        if per_file_counts.get(cand.bundle.file, 0) >= MAX_CODE_NODES_PER_FILE:
            continue
        if _is_near_duplicate(cand.bundle, chosen_bundles):
            continue
        chosen_bundles.append(cand.bundle)
        per_file_counts[cand.bundle.file] = per_file_counts.get(cand.bundle.file, 0) + 1
        second_pass_plans.append(
            NodePlan(
                plan_id="",
                node_type="code",
                source="claim",
                claim=cand.claim,
                technologies=list(cand.claim.technologies),
                evidence=[cand.bundle],
                finding=None,
                priority=round(cand.rank_score),
            )
        )

    covered_tags = _covered_capability_tags(selection, chosen_bundles, index)
    discovery_plans = _build_discovery_plans(covered_tags, chosen_bundles, per_file_counts, index)

    claim_only_plans = [
        NodePlan(
            plan_id="",
            node_type="claim",
            source="claim",
            claim=claim,
            technologies=list(claim.technologies),
            evidence=[],
            finding=None,
            priority=10 + len(claim.technologies),
        )
        for claim in unmatched_claims
    ]

    # Order: overview, one cross_check in first 3 slots if any, first-pass claim plans,
    # discovery plans (below top claim plans, above low-score/extra plans), second-pass plans,
    # remaining cross_checks, claim-only plans.
    ordered: list[NodePlan] = [overview]
    remaining_cc = list(cc_plans)
    if remaining_cc and max_nodes >= 2:
        ordered.append(remaining_cc.pop(0))
    for plan in first_pass_plans:
        if len(ordered) >= max_nodes:
            break
        ordered.append(plan)
    for plan in discovery_plans:
        if len(ordered) >= max_nodes:
            break
        ordered.append(plan)
    for plan in second_pass_plans:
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
