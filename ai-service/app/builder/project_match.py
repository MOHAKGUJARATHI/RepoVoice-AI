"""Deterministic project selection matching ResumeClaims against a GitHub RepoRef/CodeIndex."""

from __future__ import annotations

import re

from pydantic import BaseModel

from app.builder.claims import ResumeClaim, ResumeClaims, ResumeProject
from app.ingest.claim_mapping import TECH_TO_CAPABILITY
from app.ingest.code_index import CodeIndex
from app.ingest.repo_url import RepoRef

_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "for",
        "to",
        "in",
        "with",
        "app",
        "application",
        "project",
        "repo",
        "system",
        "platform",
        "tool",
        "service",
        "web",
        "site",
        "final",
        "main",
        "new",
        "demo",
        "test",
        "v1",
        "v2",
        "v3",
    }
)
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")

MIN_MATCH_SCORE = 0.25
AMBIGUITY_REL_GAP = 0.10


class ProjectSelection(BaseModel):
    """Result of matching a resume's projects against an optional repository."""

    project: ResumeProject | None = None
    score: float = 0.0
    reason: str = ""
    ambiguous: bool = False
    alternatives: list[str] = []
    projects_considered: list[str] = []
    claims: list[ResumeClaim] = []
    projects: list[ResumeProject] = []


def _name_tokens(value: str) -> set[str]:
    expanded = _CAMEL_RE.sub(" ", value)
    tokens: set[str] = set()
    for part in _SPLIT_RE.split(expanded):
        lower = part.lower()
        if lower and len(lower) >= 2 and lower not in _NAME_STOPWORDS:
            tokens.add(lower)
    return tokens


def _token_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    # Blend Jaccard and recall against the smaller set so short repo names match full titles.
    jaccard = inter / len(a | b)
    containment = inter / min(len(a), len(b))
    return 0.5 * jaccard + 0.5 * containment


def _dedupe_claims(projects: list[ResumeProject]) -> list[ResumeClaim]:
    out: list[ResumeClaim] = []
    seen_text: set[str] = set()
    for proj in projects:
        for claim in proj.claims:
            key = claim.text.strip().lower()
            if key and key not in seen_text:
                seen_text.add(key)
                out.append(claim)
    return out


def _tech_overlap_score(project: ResumeProject, index: CodeIndex | None) -> float:
    if index is None:
        return 0.0
    proj_techs: list[str] = list(project.technologies)
    for claim in project.claims:
        proj_techs.extend(claim.technologies)
    if not proj_techs:
        return 0.0

    cap_tags = {h.tag.lower() for h in index.capabilities}
    dep_names = {d.name.lower() for d in index.dependencies if d.section != "scripts"}

    detectable = 0
    matched = 0
    seen_norm: set[str] = set()
    for tech in proj_techs:
        norm = tech.strip().lower()
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        cap_tag = TECH_TO_CAPABILITY.get(norm)
        if cap_tag is not None:
            detectable += 1
            if cap_tag in cap_tags or norm in dep_names:
                matched += 1
        elif norm in dep_names:
            detectable += 1
            matched += 1

    if detectable == 0:
        return 0.0
    return matched / detectable


def select_project(
    resume_claims: ResumeClaims,
    repo_ref: RepoRef | None = None,
    index: CodeIndex | None = None,
    readme_title: str | None = None,
    *,
    project_name: str | None = None,
    allow_multi: bool = False,
) -> ProjectSelection:
    """Deterministically select the resume project matching the repo (or explicit name)."""
    projects = resume_claims.projects
    all_names = [p.name for p in projects]
    if not projects:
        return ProjectSelection(
            project=None,
            score=0.0,
            reason="no_projects_in_resume",
            ambiguous=False,
            projects_considered=[],
        )

    # Explicit --project NAME override (exact case-insensitive, then fuzzy token match).
    if project_name is not None and project_name.strip():
        target = project_name.strip()
        target_lower = target.lower()
        for proj in projects:
            if proj.name.strip().lower() == target_lower:
                return ProjectSelection(
                    project=proj,
                    score=1.0,
                    reason="explicit_exact_match",
                    ambiguous=False,
                    projects_considered=all_names,
                    claims=list(proj.claims),
                    projects=[proj],
                )
        target_toks = _name_tokens(target)
        scored_name = sorted(
            (
                (_token_similarity(target_toks, _name_tokens(p.name)), p)
                for p in projects
            ),
            key=lambda item: (-item[0], item[1].name.lower()),
        )
        best_sim, best_proj = scored_name[0]
        if best_sim >= 0.4:
            return ProjectSelection(
                project=best_proj,
                score=round(best_sim, 3),
                reason="explicit_fuzzy_match",
                ambiguous=False,
                projects_considered=all_names,
                claims=list(best_proj.claims),
                projects=[best_proj],
            )
        if allow_multi:
            return ProjectSelection(
                project=projects[0],
                score=round(best_sim, 3),
                reason="explicit_project_not_found_multi",
                ambiguous=True,
                alternatives=all_names,
                projects_considered=all_names,
                claims=_dedupe_claims(projects[:2]),
                projects=projects[:2],
            )
        ordered_fallback = sorted(projects, key=lambda p: (-len(p.claims), p.name.lower()))
        top_proj = ordered_fallback[0]
        return ProjectSelection(
            project=top_proj,
            score=round(best_sim, 3),
            reason="explicit_project_not_found_top_only",
            ambiguous=True,
            alternatives=all_names,
            projects_considered=all_names,
            claims=list(top_proj.claims),
            projects=[top_proj],
        )

    # Resume-only mode (no repo): select the single project with the most claims unless allow_multi.
    if repo_ref is None:
        ordered = sorted(projects, key=lambda p: (-len(p.claims), p.name.lower()))
        chosen_projects = ordered if allow_multi else [ordered[0]]
        chosen_claims = _dedupe_claims(ordered) if allow_multi else list(ordered[0].claims)
        return ProjectSelection(
            project=ordered[0],
            score=1.0,
            reason=(
                "no_repo_multi_projects" if allow_multi else "no_repo_top_by_claim_count"
            ),
            ambiguous=False,
            alternatives=[p.name for p in ordered[1:]],
            projects_considered=all_names,
            claims=chosen_claims,
            projects=chosen_projects,
        )

    repo_tokens = _name_tokens(repo_ref.repo)
    readme_tokens: set[str] = _name_tokens(readme_title) if readme_title else set()

    scored: list[tuple[float, float, float, float, ResumeProject]] = []
    for proj in projects:
        p_tokens = _name_tokens(proj.name)
        name_sim = _token_similarity(repo_tokens, p_tokens)
        tech_sim = _tech_overlap_score(proj, index)
        readme_sim = _token_similarity(readme_tokens, p_tokens) if readme_tokens else 0.0
        total = min(1.0, 0.60 * name_sim + 0.35 * tech_sim + 0.10 * readme_sim)
        scored.append((round(total, 4), name_sim, tech_sim, readme_sim, proj))

    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[4].name.lower()))
    best_total, best_name, best_tech, best_readme, best_proj = scored[0]

    reason = f"name={best_name:.2f},tech={best_tech:.2f},readme={best_readme:.2f}"

    is_below_threshold = best_total < MIN_MATCH_SCORE
    is_close_tie = (
        len(scored) >= 2
        and best_total > 0.0
        and (best_total - scored[1][0]) <= AMBIGUITY_REL_GAP * best_total
    )
    if is_below_threshold or is_close_tie:
        top_two = [item[4] for item in scored[:2]]
        why = "below_threshold" if is_below_threshold else "top_two_within_10pct"
        if allow_multi:
            return ProjectSelection(
                project=best_proj,
                score=round(best_total, 3),
                reason=f"ambiguous:{why} ({reason})",
                ambiguous=True,
                alternatives=[p.name for p in top_two],
                projects_considered=all_names,
                claims=_dedupe_claims(top_two),
                projects=top_two,
            )
        return ProjectSelection(
            project=best_proj,
            score=round(best_total, 3),
            reason=f"ambiguous:{why}:top_only ({reason})",
            ambiguous=True,
            alternatives=[p.name for p in top_two],
            projects_considered=all_names,
            claims=list(best_proj.claims),
            projects=[best_proj],
        )

    return ProjectSelection(
        project=best_proj,
        score=round(best_total, 3),
        reason=f"matched ({reason})",
        ambiguous=False,
        alternatives=[item[4].name for item in scored[1:3]],
        projects_considered=all_names,
        claims=list(best_proj.claims),
        projects=[best_proj],
    )
