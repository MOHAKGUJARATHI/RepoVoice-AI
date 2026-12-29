"""Deterministic Question Graph node planner with core-flow guarantee and diversity."""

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
    tokenize,
)
from app.ingest.code_index import (
    MAX_SNIPPET_BYTES,
    MAX_SNIPPET_LINES,
    CodeIndex,
    RouteEntry,
    SymbolEntry,
)

HIGH_VALUE_CAPABILITIES: frozenset[str] = frozenset(
    {
        "llm_api",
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
LIMIT_CLAIM_TOKENS: frozenset[str] = frozenset(
    {
        "limit",
        "limits",
        "quota",
        "quotas",
        "trial",
        "usage",
        "usag",
        "rate",
        "credit",
        "credits",
        "subscription",
        "subscrip",
    }
)
_LIMIT_SEMANTIC_KEYWORDS: tuple[str, ...] = (
    "limit",
    "quota",
    "ratelimit",
    "throttle",
    "requestcount",
    "monthlyrequestcount",
    "apirequestcount",
    "maxrequests",
)
MAX_CROSS_CHECK_NODES = 2
MAX_DISCOVERY_NODES = 2
MAX_CODE_NODES_PER_FILE = 2
DISCOVERY_PRIORITY = 15
CORE_FLOW_PRIORITY = 400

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
    """Single deterministic node plan ready for T3.3b/c LLM generation."""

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


def _find_symbol(index: CodeIndex, file_path: str | None, name: str | None) -> SymbolEntry | None:
    if name is None:
        return None
    if file_path is not None:
        for sym in index.symbols:
            if sym.file == file_path and sym.name == name:
                return sym
    for sym in index.symbols:
        if sym.name == name:
            return sym
    return None


def _snippet_for_match(match: CodeMatch, index: CodeIndex) -> str:
    for sym in index.symbols:
        if (
            sym.file == match.file
            and sym.name == match.symbol
            and sym.start_line == match.start_line
        ):
            return _cap_snippet(sym.snippet)
    if match.route is not None and match.symbol is not None:
        sym = _find_symbol(index, None, match.symbol)
        if sym is not None:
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


def _symbol_touches_llm_api(sym: SymbolEntry | None, index: CodeIndex) -> bool:
    if sym is None:
        return False
    for hit in index.capabilities:
        if hit.tag.lower() != "llm_api":
            continue
        if (
            hit.file == sym.file
            and (sym.start_line <= hit.line <= sym.end_line or hit.evidence_kind == "import")
        ):
            return True
    return False


def _route_touches_llm_api(route: RouteEntry, index: CodeIndex) -> bool:
    # Check resolved handler and middleware symbols first.
    for rh in route.resolved_handlers:
        if rh.resolved and rh.file and rh.symbol:
            sym = _find_symbol(index, rh.file, rh.symbol)
            if _symbol_touches_llm_api(sym, index):
                return True
    # Fall back to matching handler name against indexed symbols.
    for h_name in route.handlers:
        if h_name == "<inline>":
            continue
        sym = _find_symbol(index, None, h_name)
        if _symbol_touches_llm_api(sym, index):
            return True
    # Fall back to file-level llm_api capability in the route's own file.
    return any(
        hit.tag.lower() == "llm_api" and hit.file == route.file for hit in index.capabilities
    )


def detect_core_routes(index: CodeIndex) -> list[RouteEntry]:
    """Rank application core routes independent of resume claims.

    Priority: (1) touches llm_api capability, (2) longest middleware chain,
    (3) most-mutating POST route.
    """
    candidates = [
        r for r in index.routes if not (r.method.upper() == "USE" and r.resolved)
    ]
    if not candidates:
        return []

    def _sort_key(r: RouteEntry) -> tuple[object, ...]:
        touches_llm = _route_touches_llm_api(r, index)
        mw_len = len(r.middleware)
        is_post = r.method.upper() == "POST"
        tier = 3 if touches_llm else (2 if mw_len > 0 else (1 if is_post else 0))
        return (
            -tier,
            -mw_len,
            0 if is_post else 1,
            -len(r.handlers),
            r.file,
            r.line,
        )

    return sorted(candidates, key=_sort_key)


def _core_chain_symbols(core_routes: list[RouteEntry], index: CodeIndex) -> set[tuple[str, str]]:
    """Return (file, symbol_name) pairs belonging to the top core route's chain."""
    keys: set[tuple[str, str]] = set()
    if not core_routes:
        return keys
    top = core_routes[0]
    for rh in top.resolved_handlers:
        if rh.resolved and rh.file and rh.symbol:
            keys.add((rh.file, rh.symbol))
    for name in [*top.middleware, *top.handlers]:
        sym = _find_symbol(index, None, name)
        if sym is not None:
            keys.add((sym.file, sym.name))
    return keys


def is_limit_claim(claim: Claim | ResumeClaim) -> bool:
    """Return True when claim tokens reference limits, quotas, trials, usage, or subscriptions."""
    toks = tokenize(claim.text)
    return bool(toks & LIMIT_CLAIM_TOKENS)


def _symbol_has_limit_semantics(sym: SymbolEntry | None, snippet: str) -> bool:
    name_low = sym.name.lower() if sym is not None else ""
    if any(kw in name_low for kw in _LIMIT_SEMANTIC_KEYWORDS):
        return True
    snip_low = snippet.lower()
    if any(kw in snip_low for kw in _LIMIT_SEMANTIC_KEYWORDS):
        return True
    return "429" in snip_low or "403" in snip_low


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
        sym = _find_symbol(index, None, match.symbol)
        if _symbol_touches_llm_api(sym, index):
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


def _score_code_candidate(
    match: CodeMatch,
    index: CodeIndex,
    *,
    claim: ResumeClaim,
    snippet: str,
    core_chain_keys: set[tuple[str, str]],
) -> float:
    score = float(match.score)
    if any(r.startswith("evidence_lines:") for r in match.reasons):
        score += 4
    if _route_has_middleware(match, index):
        score += 3
    score += _high_value_cap_bonus(match, index)
    span = match.end_line - match.start_line + 1
    if 8 <= span <= 80:
        score += 2
    if is_limit_claim(claim):
        sym = _find_symbol(index, match.file, match.symbol) or _find_symbol(
            index, None, match.symbol
        )
        sym_name_low = sym.name.lower() if sym is not None else (match.symbol or "").lower()
        has_name_limit = any(kw in sym_name_low for kw in _LIMIT_SEMANTIC_KEYWORDS)
        has_body_limit = _symbol_has_limit_semantics(sym, snippet)
        in_core_chain = sym is not None and (sym.file, sym.name) in core_chain_keys
        if has_name_limit:
            score += 12
        elif has_body_limit:
            score += 6
        if in_core_chain and has_body_limit:
            score += 10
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


def _build_core_flow_plans(
    core_route: RouteEntry,
    index: CodeIndex,
    *,
    owners: list[tuple[str | None, str, list[str], ResumeClaim]],
    primary_project_name: str | None,
    primary_project_summary: str,
    primary_project_techs: list[str],
) -> list[NodePlan]:
    """Always emit up to 2 core-flow plans (route_chain, core_handler) independent of claims."""
    route_label = f"{core_route.method.upper()} {core_route.full_path or core_route.path}"
    handler_name = (
        core_route.handlers[-1]
        if core_route.handlers and core_route.handlers[-1] != "<inline>"
        else None
    )
    handler_sym = None
    for rh in core_route.resolved_handlers:
        if rh.role == "handler" and rh.resolved and rh.file and rh.symbol:
            handler_sym = _find_symbol(index, rh.file, rh.symbol)
            if handler_sym is not None:
                break
    if handler_sym is None and handler_name is not None:
        handler_sym = _find_symbol(index, None, handler_name)

    # Check whether a claim (or headline claim) genuinely describes the core route/handler.
    route_is_llm = _route_touches_llm_api(core_route, index)
    matched_owner: tuple[str | None, str, list[str], ResumeClaim] | None = None
    headline_owner = next((o for o in owners if o[3].headline), None)
    for owner in owners:
        c_obj = owner[3]
        if route_is_llm and not c_obj.headline:
            c_toks = tokenize(f"{c_obj.text} {' '.join(c_obj.technologies)}")
            llm_tech_match = bool(
                c_toks & {"openai", "ai", "llm", "gpt", "chatgpt", "gemini", "claude", "groq"}
            )
            if not llm_tech_match:
                continue
        cm_claim = Claim(id=c_obj.id, text=c_obj.text, technologies=c_obj.technologies)
        matches = map_claim_to_code(cm_claim, index, top_k=5)
        for m in matches:
            if m.route == route_label:
                matched_owner = owner
                break
            if (
                handler_sym is not None
                and m.file == handler_sym.file
                and m.symbol == handler_sym.name
            ):
                matched_owner = owner
                break
        if matched_owner is not None:
            break
    if matched_owner is None and headline_owner is not None:
        matched_owner = headline_owner

    source: Literal["claim", "discovery"] = "claim" if matched_owner is not None else "discovery"
    p_name = matched_owner[0] if matched_owner is not None else primary_project_name
    p_summary = matched_owner[1] if matched_owner is not None else primary_project_summary
    p_techs = matched_owner[2] if matched_owner is not None else primary_project_techs
    claim_obj = matched_owner[3] if matched_owner is not None else None
    node_techs = (
        list(claim_obj.technologies)
        if (claim_obj is not None and claim_obj.technologies)
        else (["llm_api"] if _route_touches_llm_api(core_route, index) else [])
    )

    # Plan (a): route_chain (route registration + resolved middleware symbols)
    chain_evidence: list[EvidenceBundle] = [
        EvidenceBundle(
            file=core_route.file,
            symbol=handler_sym.name if handler_sym is not None else handler_name,
            start_line=core_route.line,
            end_line=core_route.line,
            snippet=(
                _cap_snippet(handler_sym.snippet) if handler_sym is not None else ""
            ),
            route=route_label,
            route_middleware=list(core_route.middleware),
            reasons=["core_flow:route_chain"],
        )
    ]
    seen_mw_keys: set[tuple[str, str]] = set()
    for rh in core_route.resolved_handlers:
        if rh.role == "middleware" and rh.resolved and rh.file and rh.symbol:
            key = (rh.file, rh.symbol)
            if key in seen_mw_keys:
                continue
            seen_mw_keys.add(key)
            mw_sym = _find_symbol(index, rh.file, rh.symbol)
            if mw_sym is not None:
                chain_evidence.append(
                    EvidenceBundle(
                        file=mw_sym.file,
                        symbol=mw_sym.name,
                        start_line=mw_sym.start_line,
                        end_line=mw_sym.end_line,
                        snippet=_cap_snippet(mw_sym.snippet),
                        route=None,
                        reasons=["core_flow:middleware"],
                    )
                )
    if not seen_mw_keys:
        for mw_name in core_route.middleware:
            mw_sym = _find_symbol(index, None, mw_name)
            if mw_sym is not None and (mw_sym.file, mw_sym.name) not in seen_mw_keys:
                seen_mw_keys.add((mw_sym.file, mw_sym.name))
                chain_evidence.append(
                    EvidenceBundle(
                        file=mw_sym.file,
                        symbol=mw_sym.name,
                        start_line=mw_sym.start_line,
                        end_line=mw_sym.end_line,
                        snippet=_cap_snippet(mw_sym.snippet),
                        route=None,
                        reasons=["core_flow:middleware"],
                    )
                )

    plans: list[NodePlan] = []
    if core_route.middleware:
        plans.append(
            NodePlan(
                plan_id="",
                node_type="code",
                source=source,
                project_name=p_name,
                project_summary=p_summary,
                project_technologies=list(p_techs),
                topic="route_chain",
                claim=claim_obj if source == "claim" else None,
                technologies=list(node_techs),
                evidence=chain_evidence,
                finding=None,
                priority=CORE_FLOW_PRIORITY + 10,
            )
        )

    # Plan (b): core_handler (controller internals)
    if handler_sym is not None:
        plans.append(
            NodePlan(
                plan_id="",
                node_type="code",
                source=source,
                project_name=p_name,
                project_summary=p_summary,
                project_technologies=list(p_techs),
                topic="core_handler",
                claim=claim_obj if source == "claim" else None,
                technologies=list(node_techs),
                evidence=[
                    EvidenceBundle(
                        file=handler_sym.file,
                        symbol=handler_sym.name,
                        start_line=handler_sym.start_line,
                        end_line=handler_sym.end_line,
                        snippet=_cap_snippet(handler_sym.snippet),
                        route=route_label,
                        route_middleware=list(core_route.middleware),
                        reasons=["core_flow:core_handler"],
                    )
                ],
                finding=None,
                priority=CORE_FLOW_PRIORITY,
            )
        )

    return plans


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
            -(1 if item[3].headline else 0),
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
    core_routes = detect_core_routes(index)
    core_chain_keys = _core_chain_symbols(core_routes, index)

    core_flow_plans: list[NodePlan] = []
    if core_routes:
        core_flow_plans = _build_core_flow_plans(
            core_routes[0],
            index,
            owners=owners_to_consider,
            primary_project_name=primary_name,
            primary_project_summary=primary_summary,
            primary_project_techs=primary_techs,
        )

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
                snippet = _snippet_for_match(match, index)
                distinct_targets.add(match.route or f"{match.file}:{match.symbol}")
                bundle = EvidenceBundle(
                    file=match.file,
                    symbol=match.symbol,
                    start_line=match.start_line,
                    end_line=match.end_line,
                    snippet=snippet,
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
                        rank_score=_score_code_candidate(
                            match,
                            index,
                            claim=claim,
                            snippet=snippet,
                            core_chain_keys=core_chain_keys,
                        )
                        + bonus,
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

    # Track bundles and per-file counts already seeded by core-flow plans.
    chosen_bundles: list[EvidenceBundle] = []
    per_file_counts: dict[str, int] = {}
    per_claim_counts: dict[tuple[str | None, str], int] = {}
    for cp in core_flow_plans:
        if cp.evidence:
            primary_ev = cp.evidence[0]
            chosen_bundles.append(primary_ev)
            per_file_counts[primary_ev.file] = per_file_counts.get(primary_ev.file, 0) + 1
        if cp.claim is not None:
            ckey = (cp.project_name, cp.claim.id)
            per_claim_counts[ckey] = per_claim_counts.get(ckey, 0) + 1

    # Also allow limit-enforcement middleware on core chain to be chosen directly by a limit claim.
    max_per_claim_total = 3 if len(owners_to_consider) <= 2 else 2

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

    chosen_claims_first_pass: set[tuple[str | None, str]] = set()
    first_pass_plans: list[NodePlan] = []
    leftover_cands: list[_CodeCandidate] = []
    overflow_same_file_cands: list[_CodeCandidate] = []

    # First pass: at most 1 plan per claim (excluding core-flow plans already added).
    for cand in code_candidates:
        ckey = (cand.owner_project_name, cand.claim.id)
        if _is_near_duplicate(cand.bundle, chosen_bundles):
            continue
        if ckey in chosen_claims_first_pass:
            leftover_cands.append(cand)
            continue
        if per_file_counts.get(cand.bundle.file, 0) >= MAX_CODE_NODES_PER_FILE:
            overflow_same_file_cands.append(cand)
            continue
        chosen_claims_first_pass.add(ckey)
        chosen_bundles.append(cand.bundle)
        per_file_counts[cand.bundle.file] = per_file_counts.get(cand.bundle.file, 0) + 1
        per_claim_counts[ckey] = per_claim_counts.get(ckey, 0) + 1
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

    # Second pass: at most max_per_claim_total (2, or 3 when <= 2 claims) and <= 2 per file.
    second_pass_plans: list[NodePlan] = []
    for cand in leftover_cands:
        ckey = (cand.owner_project_name, cand.claim.id)
        if per_claim_counts.get(ckey, 0) >= max_per_claim_total:
            continue
        if _is_near_duplicate(cand.bundle, chosen_bundles):
            continue
        if per_file_counts.get(cand.bundle.file, 0) >= MAX_CODE_NODES_PER_FILE:
            overflow_same_file_cands.append(cand)
            continue
        chosen_bundles.append(cand.bundle)
        per_file_counts[cand.bundle.file] = per_file_counts.get(cand.bundle.file, 0) + 1
        per_claim_counts[ckey] = per_claim_counts.get(ckey, 0) + 1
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

    # Full priority-ordered pool:
    # overview, 1 early cross_check, core-flow plans (route_chain, core_handler),
    # first-pass claim plans (<=1/claim), discovery plans, second-pass plans (<=2/claim),
    # remaining cross_checks, claim-only plans, and last-resort overflow plans.
    all_ordered: list[NodePlan] = [overview]
    remaining_cc = list(cc_plans)
    if remaining_cc and max_nodes >= 2:
        all_ordered.append(remaining_cc.pop(0))
    all_ordered.extend(core_flow_plans)
    all_ordered.extend(first_pass_plans)
    all_ordered.extend(discovery_plans)
    all_ordered.extend(second_pass_plans)
    all_ordered.extend(remaining_cc)
    all_ordered.extend(claim_only_plans)

    # Last-resort same-file fallback only if fewer than max_nodes plans exist otherwise.
    if len(all_ordered) < max_nodes:
        for cand in overflow_same_file_cands:
            ckey = (cand.owner_project_name, cand.claim.id)
            if per_claim_counts.get(ckey, 0) >= max_per_claim_total:
                continue
            if _is_near_duplicate(cand.bundle, chosen_bundles):
                continue
            chosen_bundles.append(cand.bundle)
            per_claim_counts[ckey] = per_claim_counts.get(ckey, 0) + 1
            all_ordered.append(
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
