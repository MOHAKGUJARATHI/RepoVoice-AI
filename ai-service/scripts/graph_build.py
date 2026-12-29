"""CLI to build or replay a full QuestionGraph (prints questions and stats, never snippets)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import cast

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.builder.claims import ResumeClaims  # noqa: E402
from app.builder.graph import (  # noqa: E402
    BuildFailedError,
    InsufficientNodesError,
    ReplayBundle,
    build_question_graph_with_drafts,
)
from app.builder.llm import BudgetExceededError, QuotaLowError  # noqa: E402
from app.builder.schemas import NodeDraft  # noqa: E402
from app.config import get_settings  # noqa: E402


def _load_claims(path: Path) -> ResumeClaims:
    raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
    if isinstance(raw, dict):
        d = cast(dict[str, object], raw)
        if "claims" in d and isinstance(d["claims"], dict):
            return ResumeClaims.model_validate(d["claims"])
        return ResumeClaims.model_validate(d)
    raise ValueError("Invalid claims JSON")


def _load_drafts(path: Path) -> tuple[ResumeClaims | None, dict[str, NodeDraft]]:
    raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(raw, dict):
        raise ValueError("Invalid drafts JSON")
    d = cast(dict[str, object], raw)
    claims: ResumeClaims | None = None
    if isinstance(d.get("claims"), dict):
        claims = ResumeClaims.model_validate(d["claims"])
    raw_drafts_obj = d.get("drafts", d)
    drafts: dict[str, NodeDraft] = {}
    if isinstance(raw_drafts_obj, dict):
        for plan_id, draft_val in cast(dict[str, object], raw_drafts_obj).items():
            if isinstance(draft_val, dict):
                drafts[plan_id] = NodeDraft.model_validate(draft_val)
    return claims, drafts


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    resume_path = Path(args.resume)
    if not resume_path.is_file():
        print("error: resume PDF file not found")
        return 1

    claims: ResumeClaims | None = None
    drafts: dict[str, NodeDraft] | None = None
    if args.claims_json:
        claims = _load_claims(Path(args.claims_json))
    if args.drafts_json:
        d_claims, drafts = _load_drafts(Path(args.drafts_json))
        if claims is None and d_claims is not None:
            claims = d_claims

    replay = ReplayBundle(claims=claims, drafts=drafts) if (claims or drafts) else None
    t0 = time.monotonic()

    def _on_progress(stage: str, done: int, total: int) -> None:
        elapsed = round(time.monotonic() - t0, 1)
        print(f"[{elapsed:5.1f}s] stage={stage} {done}/{total}")

    try:
        outcome = await build_question_graph_with_drafts(
            resume_path.read_bytes(),
            args.repo,
            settings,
            on_progress=_on_progress,
            replay=replay,
            force=args.force,
            project_name=args.project,
            max_nodes=args.max_nodes,
        )
    except (QuotaLowError, BuildFailedError, InsufficientNodesError, BudgetExceededError) as exc:
        print(f"build_error: {type(exc).__name__}: {exc}")
        return 2

    total_s = round(time.monotonic() - t0, 1)
    graph = outcome.graph
    notes_by_plan = {r.plan.plan_id: r for r in outcome.node_results if r.node is not None}

    print(
        f"\ngraph: mode={graph.meta.mode} fallback_reason={graph.meta.fallback_reason} "
        f"project={graph.meta.project_name} nodes={len(graph.nodes)}"
    )
    if graph.meta.repo is not None:
        r = graph.meta.repo
        print(
            f"repo: {r.owner}/{r.repo} files={r.file_count} symbols={r.symbol_count} "
            f"routes={r.route_count} langs={r.languages}"
        )

    for idx, node in enumerate(graph.nodes, start=1):
        print(
            f"\n[{idx}] id={node.node_id} type={node.node_type} src={node.source} "
            f"file_ref={node.file_ref or '-'} diff={node.difficulty}"
        )
        print(f"  concept: {node.concept}")
        if node.resume_claim:
            print(f"  claim: {node.resume_claim}")
        print(f"  seed: {node.seed_question}")
        print(f"  signals ({len(node.expected_signals)}): {node.expected_signals}")
        print(f"  wrong ({len(node.common_wrong_answers)}): {node.common_wrong_answers}")
        print(f"  probes.clarify: {node.probes.clarify}")
        print(f"  probes.edge_case: {node.probes.edge_case}")
        print(f"  probes.trade_off: {node.probes.trade_off}")
        print(f"  probes.scale: {node.probes.scale}")
        for res in notes_by_plan.values():
            if res.node is not None and res.node.seed_question == node.seed_question:
                print(
                    f"  validator: retries={res.retries} signals_removed={res.signals_removed} "
                    f"wrong_removed={res.wrong_answers_removed} "
                    f"rules={res.violation_rules or []}"
                )
                break

    dropped_results = [r for r in outcome.node_results if r.node is None]
    if dropped_results:
        print(f"\ndropped_plans ({len(dropped_results)}):")
        for dr in dropped_results:
            print(
                f"  plan={dr.plan.plan_id} type={dr.plan.node_type} retries={dr.retries} "
                f"reason={dr.drop_reason} rules={dr.violation_rules}"
            )

    st = graph.meta.builder_stats
    print(
        f"\nstats: total_s={total_s} llm_calls={st.llm_calls} "
        f"prompt_tokens={st.prompt_tokens} completion_tokens={st.completion_tokens} "
        f"providers={st.providers_used} models={st.models_used} "
        f"llm_latency_ms={st.latency_ms} pace_wait_ms={st.pace_wait_ms} "
        f"remaining_daily_requests={st.remaining_daily_requests}"
    )
    print(f"drops_by_reason: {st.drops_by_reason}")
    print(f"retries_by_reason: {st.retries_by_reason}")
    if graph.meta.secret_warnings:
        print("secret_warnings:")
        for w in graph.meta.secret_warnings:
            print(f"  {w.path}:{w.line} {w.rule} ({w.severity})")
    else:
        print("secret_warnings: none")
    if graph.meta.cross_check_summary:
        print("cross_check_summary:")
        for cc in graph.meta.cross_check_summary:
            print(f"  {cc.technology}: {cc.status} ({cc.confidence})")

    if args.save_drafts:
        out_p = Path(args.save_drafts)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "claims": outcome.claims.model_dump(),
                    "drafts": {k: v.model_dump() for k, v in outcome.raw_drafts.items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nsaved_drafts: {args.save_drafts}")

    if args.save_graph:
        out_g = Path(args.save_graph)
        out_g.parent.mkdir(parents=True, exist_ok=True)
        out_g.write_text(json.dumps(graph.model_dump(), indent=2), encoding="utf-8")
        print(f"saved_graph: {args.save_graph}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or replay an offline QuestionGraph.")
    parser.add_argument("--resume", required=True, help="Path to resume PDF.")
    parser.add_argument("--repo", default=None, help="Optional HTTPS GitHub repo URL.")
    parser.add_argument("--project", default=None, help="Optional explicit project name.")
    parser.add_argument("--max-nodes", type=int, default=None, help="Override GRAPH_MAX_NODES.")
    parser.add_argument("--claims-json", default=None, help="Reuse saved claims JSON.")
    parser.add_argument("--drafts-json", default=None, help="Replay saved drafts JSON (0 calls).")
    parser.add_argument("--save-drafts", default=None, help="Save claims+drafts for replay.")
    parser.add_argument("--save-graph", default=None, help="Save final QuestionGraph JSON.")
    parser.add_argument("--force", action="store_true", help="Bypass daily quota guard.")
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
