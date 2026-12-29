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
    route_middleware: list[str] = []
    reasons: list[str] = []


class NodePlan(BaseModel):
    """Single deterministic node plan ready for T3.3b LLM generation."""

    plan_id: str
    node_type: Literal["overview", "code", "claim", "cross_check"]
    source: Literal["overview", "cross_check", "claim", "discovery"] = "claim"
    project_name: str | None = None
    project_summary: str = ""
    project_technologies: list[str] = []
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
    owner_project_name: str | None = None
    owner_project_summary: str = ""
    owner_project_technologies: tuple[str, ...] = ()
    is_post_route_with_mw: bool = False
    has_llm_api: bool = False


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


def _route_middleware_for_match(match: CodeMatch, index: CodeIndex) -> list[str]:
    if match.route is None:
        return []
    for route in index.routes:
        label = f"{route.method.upper()} {route.full_path or route.path}"
        if label == match.route and route.file == match.file and route.line == match.start_line:
            return list(route.middleware)
    return []


def _route_has_middleware(match: CodeMatch, index: CodeIndex) -> bool:
    return len(_route_middleware_for_match(match, index)) > 0


def _match_has_llm_api(match: CodeMatch, index: CodeIndex) -> bool:
    if any("llm_api" in r for r in match.reasons):
        return True
    for hit in index.capabilities:
        if (
            hit.tag.lower() == "llm_api"
            and hit.file == match.file
            and match.start_line <= hit.line <= match.end_line
        ):
            return True
    if match.route is not None and match.symbol is not None:
        for sym in index.symbols:
            if sym.name == match.symbol:
                for hit in index.capabilities:
                    if (
                        hit.tag.lower() == "llm_api"
                        and hit.file == sym.file
                        and sym.start_line <= hit.line <= sym.end_line
                    ):
                        return True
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


def _single_project_technologies(
    proj_techs: list[str],
    proj_claims: list[ResumeClaim],
) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for tech in proj_techs:
        key = tech.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(tech.strip())
    for claim in proj_claims:
        for tech in claim.technologies:
            key = tech.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(tech.strip())
    return out


def _project_technologies(selection: ProjectSelection) -> list[str]:
    if selection.project is not None:
        return _single_project_technologies(
            list(selection.project.technologies),
            list(selection.project.claims),
        )
    seen: set[str] = set()
    out: list[str] = []
    for proj in selection.projects:
        for tech in _single_project_technologies(list(proj.technologies), list(proj.claims)):
            key = tech.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(tech)
    return out


def _build_claim_owners(
    selection: ProjectSelection,
) -> list[tuple[str | None, str, list[str], ResumeClaim]]:
    """Return (project_name, project_summary, project_techs, claim) scoped strictly per project."""
    if selection.projects:
        owners: list[tuple[str | None, str, list[str], ResumeClaim]] = []
        seen_keys: set[tuple[str, str]] = set()
        for proj in selection.projects:
            p_techs = _single_project_technologies(list(proj.technologies), list(proj.claims))
            for claim in proj.claims:
                key = (proj.name.strip().lower(), claim.text.strip().lower())
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                owners.append((proj.name, proj.summary, p_techs, claim))
        return owners
    if selection.project is not None:
        p_techs = _single_project_technologies(
            list(selection.project.technologies),
            list(selection.project.claims),
        )
        return [
            (selection.project.name, selection.project.summary, p_techs, c)
            for c in selection.claims
        ]
    return [(None, "", [], c) for c in selection.claims]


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
    *,
    primary_project_name: str | None = None,
    primary_project_summary: str = "",
    primary_project_techs: list[str] | None = None,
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
                    project_name=primary_project_name,
                    project_summary=primary_project_summary,
                    project_technologies=list(primary_project_techs or []),
                    topic=topic_hint,
                    claim=None,
                    technologies=[cap_tag],
                    evidence=[picked_bundle],
                    finding=None,
                    priority=DISCOVERY_PRIORITY,
                )
            )

    return discovery


def _plan_resume_only_pools(
    selection: ProjectSelection,
    max_nodes: int,
) -> tuple[list[NodePlan], list[NodePlan]]:
    if max_nodes <= 0:
        return [], []
    primary_proj = selection.project
    primary_name = primary_proj.name if primary_proj is not None else None
    primary_summary = primary_proj.summary if primary_proj is not None else ""
    primary_techs = _project_technologies(selection)

    all_plans: list[NodePlan] = [
        NodePlan(
            plan_id="",
            node_type="overview",
            source="overview",
            project_name=primary_name,
            project_summary=primary_summary,
            project_technologies=primary_techs,
            technologies=primary_techs,
            priority=1000,
        )
    ]
    owners = _build_claim_owners(selection)
    ranked_owners = sorted(
        owners,
        key=lambda item: (
            -len({t.lower() for t in item[3].technologies}),
            -len(item[3].text),
            item[0] or "",
            item[3].id,
        ),
    )
    for p_name, p_summary, p_techs, claim in ranked_owners:
        prio = 100 + len({t.lower() for t in claim.technologies}) * 10 + min(len(claim.text), 200)
        all_plans.append(
            NodePlan(
                plan_id="",
                node_type="claim",
                source="claim",
                project_name=p_name,
                project_summary=p_summary,
                project_technologies=p_techs,
                claim=claim,
                technologies=list(claim.technologies),
                evidence=[],
                finding=None,
                priority=prio,
            )
        )
    numbered = [
        plan.model_copy(update={"plan_id": f"p{idx}"})
        for idx, plan in enumerate(all_plans, start=1)
    ]
    return numbered[:max_nodes], numbered[max_nodes:]


def plan_node_pools(
    selection: ProjectSelection,
    index: CodeIndex | None,
    settings: Settings,
) -> tuple[list[NodePlan], list[NodePlan]]:
    """Return (primary_plans[:max_nodes], backfill_plans) deterministically (no LLM calls)."""
    max_nodes = max(0, settings.graph_max_nodes)
    max_claims = max(0, settings.graph_max_claims)
    if max_nodes == 0:
        return [], []

    if index is None:
        return _plan_resume_only_pools(selection, max_nodes)

    primary_proj = selection.project
    primary_name = primary_proj.name if primary_proj is not None else None
    primary_summary = primary_proj.summary if primary_proj is not None else ""
    primary_techs = _project_technologies(selection)

    overview = NodePlan(
        plan_id="",
        node_type="overview",
        source="overview",
        project_name=primary_name,
        project_summary=primary_summary,
        project_technologies=primary_techs,
        technologies=primary_techs,
        priority=1000,
    )

    owners_to_consider = _build_claim_owners(selection)[:max_claims]
    code_candidates: list[_CodeCandidate] = []
    unmatched_owners: list[tuple[str | None, str, list[str], ResumeClaim]] = []
    cross_check_findings: dict[str, tuple[str | None, str, list[str], CrossCheckFinding]] = {}
    claim_coverage_score: dict[tuple[str | None, str], tuple[bool, int]] = {}

    for p_name, p_summary, p_techs, claim in owners_to_consider:
        cm_claim = Claim(id=claim.id, text=claim.text, technologies=claim.technologies)
        matches = map_claim_to_code(cm_claim, index, top_k=5)
        code_matches = [m for m in matches if m.symbol is not None or m.route is not None]
        if not code_matches:
            unmatched_owners.append((p_name, p_summary, p_techs, claim))
        else:
            distinct_targets: set[str] = set()
            has_llm = False
            for match in code_matches:
                mw = _route_middleware_for_match(match, index)
                is_post_mw = bool(
                    match.route and match.route.startswith("POST ") and len(mw) > 0
                )
                llm_hit = _match_has_llm_api(match, index)
                has_llm = has_llm or llm_hit
                distinct_targets.add(match.route or f"{match.file}:{match.symbol}")
                bundle = EvidenceBundle(
                    file=match.file,
                    symbol=match.symbol,
                    start_line=match.start_line,
                    end_line=match.end_line,
                    snippet=_snippet_for_match(match, index),
                    route=match.route,
                    route_middleware=mw,
                    reasons=list(match.reasons),
                )
                dedupe_key = (
                    match.file,
                    match.symbol or match.route or str(match.start_line),
                )
                bonus = 6.0 if is_post_mw else 0.0
                if llm_hit:
                    bonus += 5.0
                code_candidates.append(
                    _CodeCandidate(
                        rank_score=_score_code_candidate(match, index) + bonus,
                        claim=claim,
                        bundle=bundle,
                        dedupe_key=dedupe_key,
                        owner_project_name=p_name,
                        owner_project_summary=p_summary,
                        owner_project_technologies=tuple(p_techs),
                        is_post_route_with_mw=is_post_mw,
                        has_llm_api=llm_hit,
                    )
                )
            claim_coverage_score[(p_name, claim.id)] = (has_llm, len(distinct_targets))

        if claim.technologies:
            for finding in crosscheck(claim.technologies, index):
                if finding.status == "missing" and finding.confidence == "high":
                    key = finding.technology.strip().lower()
                    if key not in cross_check_findings:
                        cross_check_findings[key] = (p_name, p_summary, p_techs, finding)

    if primary_techs:
        for finding in crosscheck(primary_techs, index):
            if finding.status == "missing" and finding.confidence == "high":
                key = finding.technology.strip().lower()
                if key not in cross_check_findings:
                    cross_check_findings[key] = (
                        primary_name,
                        primary_summary,
                        primary_techs,
                        finding,
                    )

    cc_plans: list[NodePlan] = []
    for tech_key in sorted(cross_check_findings)[:MAX_CROSS_CHECK_NODES]:
        p_name, p_summary, p_techs, finding = cross_check_findings[tech_key]
        cc_plans.append(
            NodePlan(
                plan_id="",
                node_type="cross_check",
                source="cross_check",
                project_name=p_name,
                project_summary=p_summary,
                project_technologies=p_techs,
                technologies=[finding.technology],
                evidence=[],
                finding=finding,
                priority=500,
            )
        )

    # Identify the core feature claim (llm_api tag or largest distinct routes+symbols count).
    core_claim_key: tuple[str | None, str] | None = None
    if claim_coverage_score:
        ranked_keys = sorted(
            claim_coverage_score.items(),
            key=lambda kv: (-(1 if kv[1][0] else 0), -kv[1][1], kv[0][0] or "", kv[0][1]),
        )
        core_claim_key = ranked_keys[0][0]

    def _cand_sort_key(c: _CodeCandidate) -> tuple[object, ...]:
        is_core = (c.owner_project_name, c.claim.id) == core_claim_key
        return (
            0 if is_core else 1,
            0 if (is_core and c.is_post_route_with_mw) else 1,
            0 if (is_core and c.has_llm_api) else 1,
            -c.rank_score,
            c.bundle.file,
            c.bundle.start_line,
            c.bundle.symbol or "",
            c.bundle.route or "",
        )

    code_candidates.sort(key=_cand_sort_key)

    chosen_bundles: list[EvidenceBundle] = []
    per_file_counts: dict[str, int] = {}
    chosen_claims_first_pass: set[tuple[str | None, str]] = set()
    first_pass_plans: list[NodePlan] = []
    leftover_cands: list[_CodeCandidate] = []

    # First pass: core feature claim first (preferring POST route + middleware), then 1 per claim.
    for cand in code_candidates:
        ckey = (cand.owner_project_name, cand.claim.id)
        if ckey in chosen_claims_first_pass:
            leftover_cands.append(cand)
            continue
        if per_file_counts.get(cand.bundle.file, 0) >= MAX_CODE_NODES_PER_FILE:
            continue
        if _is_near_duplicate(cand.bundle, chosen_bundles):
            continue
        chosen_claims_first_pass.add(ckey)
        chosen_bundles.append(cand.bundle)
        per_file_counts[cand.bundle.file] = per_file_counts.get(cand.bundle.file, 0) + 1
        first_pass_plans.append(
            NodePlan(
                plan_id="",
                node_type="code",
                source="claim",
                project_name=cand.owner_project_name,
                project_summary=cand.owner_project_summary,
                project_technologies=list(cand.owner_project_technologies),
                claim=cand.claim,
                technologies=list(cand.claim.technologies),
                evidence=[cand.bundle],
                finding=None,
                priority=round(cand.rank_score) + (50 if ckey == core_claim_key else 0),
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
                project_name=cand.owner_project_name,
                project_summary=cand.owner_project_summary,
                project_technologies=list(cand.owner_project_technologies),
                claim=cand.claim,
                technologies=list(cand.claim.technologies),
                evidence=[cand.bundle],
                finding=None,
                priority=round(cand.rank_score),
            )
        )

    covered_tags = _covered_capability_tags(selection, chosen_bundles, index)
    discovery_plans = _build_discovery_plans(
        covered_tags,
        chosen_bundles,
        per_file_counts,
        index,
        primary_project_name=primary_name,
        primary_project_summary=primary_summary,
        primary_project_techs=primary_techs,
    )

    claim_only_plans = [
        NodePlan(
            plan_id="",
            node_type="claim",
            source="claim",
            project_name=p_name,
            project_summary=p_summary,
            project_technologies=p_techs,
            claim=claim,
            technologies=list(claim.technologies),
            evidence=[],
            finding=None,
            priority=10 + len(claim.technologies),
        )
        for p_name, p_summary, p_techs, claim in unmatched_owners
    ]

    # Full priority-ordered pool: overview, 1 cross_check early, first-pass claim plans
    # (core feature guaranteed first), discovery plans, second-pass plans, remaining cross_checks,
    # and unmatched claim-only plans (used for backfill when earlier plans drop).
    all_ordered: list[NodePlan] = [overview]
    remaining_cc = list(cc_plans)
    if remaining_cc and max_nodes >= 2:
        all_ordered.append(remaining_cc.pop(0))
    all_ordered.extend(first_pass_plans)
    all_ordered.extend(discovery_plans)
    all_ordered.extend(second_pass_plans)
    all_ordered.extend(remaining_cc)
    all_ordered.extend(claim_only_plans)

    # Invariant: discovery plans never carry a resume claim.
    numbered: list[NodePlan] = []
    for idx, plan in enumerate(all_ordered, start=1):
        safe_claim = None if plan.source == "discovery" else plan.claim
        numbered.append(plan.model_copy(update={"plan_id": f"p{idx}", "claim": safe_claim}))

    return numbered[:max_nodes], numbered[max_nodes:]


def plan_nodes(
    selection: ProjectSelection,
    index: CodeIndex | None,
    settings: Settings,
) -> list[NodePlan]:
    """Deterministically plan up to GRAPH_MAX_NODES interview nodes (no LLM calls)."""
    primary, _backfill = plan_node_pools(selection, index, settings)
    return primary
