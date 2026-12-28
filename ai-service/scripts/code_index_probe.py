"""CLI probe running build_snapshot + build_code_index and printing non-secret summaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.ingest.claim_mapping import (  # noqa: E402
    Claim,
    crosscheck,
    map_claim_to_code,
    tech_inventory,
)
from app.ingest.code_index import build_code_index  # noqa: E402
from app.ingest.repo_cloner import RepoIngestError  # noqa: E402
from app.ingest.repo_snapshot import build_snapshot  # noqa: E402
from app.ingest.repo_url import InvalidRepoUrlError  # noqa: E402


def main() -> int:
    """Probe a GitHub repository with Tree-sitter indexing, claim mapping, and cross-checks."""
    parser = argparse.ArgumentParser(
        description="Build a Tree-sitter CodeIndex and run claim-mapping/cross-check probes."
    )
    parser.add_argument("url", type=str, help="HTTPS GitHub repository URL")
    parser.add_argument(
        "--claim",
        action="append",
        default=[],
        help="Resume claim text to map to code (repeatable).",
    )
    parser.add_argument(
        "--tech",
        action="append",
        default=[],
        help="Claimed technology name to cross-check (repeatable).",
    )
    args = parser.parse_args()

    settings = get_settings()
    try:
        snapshot = build_snapshot(args.url, settings)
    except (InvalidRepoUrlError, RepoIngestError) as exc:
        print(f"error fallback_reason={exc.fallback_reason}")
        return 1

    index = build_code_index(snapshot)
    inv = tech_inventory(index)

    print(f"repo: {snapshot.repo.canonical_url}")
    print(f"snapshot_stats: clone_ms={snapshot.stats.clone_ms} seen={snapshot.stats.files_seen} "
          f"kept={snapshot.stats.files_kept} dropped={snapshot.stats.files_dropped_for_secrets} "
          f"bytes={snapshot.stats.total_bytes_read}")
    print(f"index_stats: index_ms={index.stats.index_ms} files={index.stats.files_indexed} "
          f"dropped_skipped={index.stats.dropped_files_skipped} "
          f"syntax_errors={index.stats.syntax_error_files} symbols={index.stats.symbol_count} "
          f"routes={index.stats.route_count} middleware={index.stats.global_middleware_count} "
          f"imports={index.stats.import_count} deps={index.stats.dependency_count} "
          f"manifests={index.stats.manifest_count} env_vars={index.stats.env_var_count} "
          f"capabilities={index.stats.capability_count}")
    print(f"languages: {index.stats.languages}")

    print(f"\nroutes (showing {min(30, len(index.routes))} of {len(index.routes)}):")
    for route in index.routes[:30]:
        full = route.full_path or route.path
        mw_str = ",".join(route.middleware) if route.middleware else "-"
        final_h = route.resolved_handlers[-1] if route.resolved_handlers else None
        if final_h is not None and final_h.role == "handler":
            if final_h.resolved and final_h.file and final_h.line:
                h_str = f"{final_h.name}->{final_h.file}:{final_h.line}"
            else:
                h_str = f"{final_h.name}[unresolved]"
        elif route.handlers:
            h_str = route.handlers[-1]
        else:
            h_str = "-"
        res_flag = "" if route.resolved else " [unresolved]"
        print(
            f"  {route.method:<6} {full:<36} mw=[{mw_str}] handler={h_str} "
            f"({route.file}:{route.line}){res_flag}"
        )

    first_cap: dict[str, str] = {}
    first_code_cap: dict[str, str] = {}
    for hit in index.capabilities:
        if hit.tag not in first_cap:
            first_cap[hit.tag] = f"{hit.file}:{hit.line} ({hit.evidence_kind})"
        if hit.evidence_kind in ("import", "call") and hit.tag not in first_code_cap:
            first_code_cap[hit.tag] = f"{hit.file}:{hit.line} ({hit.evidence_kind})"
    print(f"\ncapabilities ({len(first_cap)} tags):")
    for tag in sorted(first_cap):
        code_ev = first_code_cap.get(tag)
        if code_ev and code_ev != first_cap[tag]:
            print(f"  {tag:<18} {first_cap[tag]} | code: {code_ev}")
        else:
            print(f"  {tag:<18} {first_cap[tag]}")

    print(f"\ntech_inventory deps ({len(inv.dependencies)}): {', '.join(inv.dependencies)}")
    print(f"tech_inventory cap_counts: {inv.capability_counts}")

    for idx, claim_text in enumerate(args.claim, start=1):
        claim = Claim(id=f"c{idx}", text=claim_text, technologies=[])
        matches = map_claim_to_code(claim, index, top_k=5)
        print(f"\nclaim[{idx}]: {claim_text}")
        if not matches:
            print("  (no matches)")
        for m in matches:
            target = m.route or (m.symbol or "<file>")
            sym_note = f" handler={m.symbol}" if (m.route and m.symbol) else ""
            print(
                f"  {m.file}:{m.start_line} {target}{sym_note} "
                f"score={m.score} reasons={m.reasons}"
            )

    if args.tech:
        print("\ncrosscheck:")
        for finding in crosscheck(args.tech, index):
            ev_list = [f"{e.file}:{e.line}({e.kind})" for e in finding.evidence[:3]]
            ev_str = ", ".join(ev_list) if ev_list else "none"
            print(
                f"  {finding.technology:<14} status={finding.status:<14} "
                f"confidence={finding.confidence:<6} evidence={ev_str}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
