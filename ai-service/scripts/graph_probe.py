"""CLI probe for T3.3a: PII redaction, claim extraction, matching, and node planning."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import cast

import httpx

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.builder.claims import (  # noqa: E402
    CLAIM_EXTRACTION_SYSTEM_PROMPT,
    ClaimExtractionError,
    ResumeClaims,
    build_claim_extraction_user_prompt,
    extract_claims_with_stats,
    validate_and_filter_claims,
)
from app.builder.llm import BudgetExceededError, build_llm_chain  # noqa: E402
from app.builder.planning import NodePlan, plan_nodes  # noqa: E402
from app.builder.project_match import select_project  # noqa: E402
from app.builder.resume_text import redact_resume_pii_with_stats  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.ingest.claim_mapping import Claim, map_claim_to_code  # noqa: E402
from app.ingest.code_index import CodeIndex, build_code_index  # noqa: E402
from app.ingest.repo_cloner import RepoIngestError  # noqa: E402
from app.ingest.repo_snapshot import RepoSnapshot, build_snapshot  # noqa: E402
from app.ingest.repo_url import InvalidRepoUrlError, RepoRef  # noqa: E402
from app.ingest.resume_parser import ResumeValidationError, scan_resume  # noqa: E402

_TRIAL_LIMIT_CLAIM = (
    "Designed trial subscription with per-user generation limits stored in MongoDB"
)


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


def _print_plan(plans: list[NodePlan]) -> None:
    print(f"\nplan ({len(plans)} nodes):")
    for plan in plans:
        cid = plan.claim.id if plan.claim is not None else "-"
        techs = ",".join(plan.technologies) if plan.technologies else "-"
        ev_items: list[str] = []
        for ev in plan.evidence:
            sym = ev.route or ev.symbol or "<file>"
            ev_items.append(f"{ev.file}:{ev.start_line}({sym})")
        ev_str = ", ".join(ev_items) if ev_items else "-"
        gap_str = (
            f" gap={plan.finding.technology}({plan.finding.confidence})"
            if plan.finding
            else ""
        )
        topic_str = f' topic="{plan.topic}"' if plan.topic else ""
        print(
            f"  {plan.plan_id:<3} type={plan.node_type:<11} src={plan.source:<11} "
            f"prio={plan.priority:<4} claim={cid:<4} techs=[{techs}] "
            f"ev=[{ev_str}]{gap_str}{topic_str}"
        )


def _print_selected_claim_matches(
    index: CodeIndex | None,
    claims: list[tuple[str, str, list[str]]],
) -> None:
    if index is None:
        return
    for cid, text, techs in claims:
        matches = map_claim_to_code(
            Claim(id=cid, text=text, technologies=techs),
            index,
            top_k=5,
        )
        print(f'\ntop_5_matches [{cid}]: "{text}"')
        for m in matches:
            target = m.route or (m.symbol or "<file>")
            print(f"  {m.file}:{m.start_line} {target} score={m.score} reasons={m.reasons}")


def _strip_snippets(plans: list[NodePlan]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for plan in plans:
        data = plan.model_dump()
        ev_list = data.get("evidence")
        if isinstance(ev_list, list):
            for ev in cast(list[object], ev_list):
                if isinstance(ev, dict):
                    cast(dict[str, object], ev)["snippet"] = ""
        out.append(data)
    return out


def _load_claims_json(path: Path) -> ResumeClaims:
    raw_obj = cast(object, json.loads(path.read_text(encoding="utf-8")))
    if isinstance(raw_obj, dict):
        raw_dict = cast(dict[str, object], raw_obj)
        if "claims" in raw_dict and isinstance(raw_dict["claims"], dict):
            return ResumeClaims.model_validate(raw_dict["claims"])
        return ResumeClaims.model_validate(raw_dict)
    raise ValueError("Invalid claims JSON payload")


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    resume_path = Path(args.resume)
    if not resume_path.is_file():
        print("error: resume PDF file not found")
        return 1

    try:
        scan = scan_resume(resume_path.read_bytes())
    except ResumeValidationError as exc:
        print(f"error: invalid resume ({exc})")
        return 1

    redacted = redact_resume_pii_with_stats(scan.extracted_text)
    print(
        f"resume: pages={scan.page_count} raw_chars={scan.char_count} "
        f"redacted_chars={len(redacted.text)} repo_candidates={len(scan.repo_candidates)}"
    )
    print(
        f"pii_redacted: emails={redacted.emails_removed} "
        f"phones={redacted.phones_removed} urls={redacted.urls_removed}"
    )

    repo_ref: RepoRef | None = None
    index: CodeIndex | None = None
    readme_title: str | None = None
    if args.repo:
        try:
            snapshot = build_snapshot(args.repo, settings)
        except (InvalidRepoUrlError, RepoIngestError) as exc:
            print(f"repo_error fallback_reason={exc.fallback_reason}")
            return 1
        repo_ref = snapshot.repo
        readme_title = _extract_readme_title(snapshot)
        index = build_code_index(snapshot)
        print(
            f"repo: {snapshot.repo.canonical_url} kept={snapshot.stats.files_kept} "
            f"dropped={snapshot.stats.files_dropped_for_secrets} "
            f"symbols={index.stats.symbol_count} routes={index.stats.route_count} "
            f"caps={index.stats.capability_count}"
        )

    if args.claims_json:
        claims_path = Path(args.claims_json)
        if not claims_path.is_file():
            print("error: claims JSON file not found")
            return 1
        loaded = _load_claims_json(claims_path)
        rc, st = validate_and_filter_claims(loaded, redacted.text)
        print(f"\nclaims_loaded: path={args.claims_json} (0 LLM calls)")
        print(
            f"drop_stats: projects={st.projects_kept} claims={st.claims_kept} "
            f"skills_tech={st.skills_technical_kept} langs={st.languages_spoken_count} "
            f"soft={st.soft_skills_count} techs_dropped={st.techs_dropped_ungrounded} "
            f"claim_techs_dropped={st.claim_techs_dropped_not_in_quote} "
            f"proj_techs_dropped={st.project_techs_dropped_not_in_quotes} "
            f"bad_quotes={st.claims_dropped_bad_quote} "
            f"claims_dropped={st.claims_dropped_ungrounded} "
            f"injection_dropped={st.injection_dropped} truncated={st.truncated_items}"
        )
        print(f"\nskills_technical ({len(rc.skills_technical)}): {', '.join(rc.skills_technical)}")
        print(f"languages_spoken ({len(rc.languages_spoken)}): ignored")
        print(f"soft_skills ({len(rc.soft_skills)}): ignored")
        print(f"\nprojects ({len(rc.projects)}):")
        for proj in rc.projects:
            print(f"  - {proj.name} | techs={proj.technologies}")
            if proj.tech_line_quote:
                print(f"    tech_line_quote: {proj.tech_line_quote!r}")
            print(f"    summary: {proj.summary}")
            for claim in proj.claims:
                print(f"    [{claim.id}] {claim.text} | techs={claim.technologies}")
                print(f"         quote: {claim.quote!r}")

        selection = select_project(
            rc,
            repo_ref=repo_ref,
            index=index,
            readme_title=readme_title,
            project_name=args.project,
        )
        print(
            f"\nproject_selection: project={selection.project.name if selection.project else None} "
            f"score={selection.score} ambiguous={selection.ambiguous} "
            f"alternatives={selection.alternatives} reason={selection.reason}"
        )
        plans = plan_nodes(selection, index, settings)
        _print_plan(plans)
        _print_selected_claim_matches(
            index,
            [(c.id, c.text, c.technologies) for c in selection.claims],
        )
        return 0

    sys_prompt = CLAIM_EXTRACTION_SYSTEM_PROMPT
    user_prompt = build_claim_extraction_user_prompt(redacted.text)

    if args.dry_run:
        total_chars = len(sys_prompt) + len(user_prompt)
        est_tokens = max(1, total_chars // 4)
        print(
            f"dry_run_payload: system_chars={len(sys_prompt)} user_chars={len(user_prompt)} "
            f"total_chars={total_chars} est_tokens={est_tokens}"
        )
        print(
            f"dry_run_llm_config: primary={settings.graph_builder_provider}/"
            f"{settings.graph_builder_model or 'unset'} "
            f"fallback={settings.graph_builder_fallback_provider or 'none'}/"
            f"{settings.graph_builder_fallback_model or 'unset'} "
            f"max_calls={settings.graph_max_llm_calls} max_nodes={settings.graph_max_nodes}"
        )
        selection = select_project(
            ResumeClaims(),
            repo_ref=repo_ref,
            index=index,
            readme_title=readme_title,
            project_name=args.project,
        )
        print(
            f"\nproject_selection: project={selection.project.name if selection.project else None} "
            f"score={selection.score} ambiguous={selection.ambiguous} reason={selection.reason}"
        )
        plans = plan_nodes(selection, index, settings)
        _print_plan(plans)
        _print_selected_claim_matches(
            index,
            [("trial", _TRIAL_LIMIT_CLAIM, ["MongoDB"])],
        )
        return 0

    async with httpx.AsyncClient() as client:
        try:
            chain = build_llm_chain(client, settings)
            extracted = await extract_claims_with_stats(redacted.text, chain, settings)
        except (ValueError, BudgetExceededError, ClaimExtractionError) as exc:
            print(f"error: {exc}")
            return 1

    print(
        f"\nllm_call: provider={extracted.provider} model={extracted.model} "
        f"latency_ms={extracted.latency_ms} prompt_tokens={extracted.prompt_tokens} "
        f"completion_tokens={extracted.completion_tokens}"
    )
    st = extracted.stats
    print(
        f"drop_stats: projects={st.projects_kept} claims={st.claims_kept} "
        f"skills_tech={st.skills_technical_kept} langs={st.languages_spoken_count} "
        f"soft={st.soft_skills_count} techs_dropped={st.techs_dropped_ungrounded} "
        f"claim_techs_dropped={st.claim_techs_dropped_not_in_quote} "
        f"proj_techs_dropped={st.project_techs_dropped_not_in_quotes} "
        f"bad_quotes={st.claims_dropped_bad_quote} "
        f"claims_dropped={st.claims_dropped_ungrounded} "
        f"injection_dropped={st.injection_dropped} truncated={st.truncated_items}"
    )

    rc = extracted.resume_claims
    print(f"\nskills_technical ({len(rc.skills_technical)}): {', '.join(rc.skills_technical)}")
    print(f"languages_spoken ({len(rc.languages_spoken)}): ignored")
    print(f"soft_skills ({len(rc.soft_skills)}): ignored")
    print(f"\nprojects ({len(rc.projects)}):")
    for proj in rc.projects:
        print(f"  - {proj.name} | techs={proj.technologies}")
        if proj.tech_line_quote:
            print(f"    tech_line_quote: {proj.tech_line_quote!r}")
        print(f"    summary: {proj.summary}")
        for claim in proj.claims:
            print(f"    [{claim.id}] {claim.text} | techs={claim.technologies}")
            print(f"         quote: {claim.quote!r}")

    selection = select_project(
        rc,
        repo_ref=repo_ref,
        index=index,
        readme_title=readme_title,
        project_name=args.project,
    )
    print(
        f"\nproject_selection: project={selection.project.name if selection.project else None} "
        f"score={selection.score} ambiguous={selection.ambiguous} "
        f"alternatives={selection.alternatives} reason={selection.reason}"
    )
    plans = plan_nodes(selection, index, settings)
    _print_plan(plans)
    _print_selected_claim_matches(
        index,
        [(c.id, c.text, c.technologies) for c in selection.claims],
    )

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(
            json.dumps(
                {
                    "mode": "live",
                    "claims": rc.model_dump(),
                    "stats": st.model_dump(),
                    "selection": selection.model_dump(),
                    "plan": _strip_snippets(plans),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nsaved: {args.save}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Probe resume PII redaction, claim extraction, matching, and node planning."
    )
    parser.add_argument("--resume", required=True, help="Path to resume PDF.")
    parser.add_argument("--repo", default=None, help="Optional HTTPS GitHub repo URL.")
    parser.add_argument("--project", default=None, help="Optional explicit project name.")
    parser.add_argument("--dry-run", action="store_true", help="Skip LLM call and print estimates.")
    parser.add_argument(
        "--claims-json", default=None, help="Reuse saved claims JSON (0 LLM calls)."
    )
    parser.add_argument("--save", default=None, help="Save claims+plan JSON (snippets stripped).")
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
