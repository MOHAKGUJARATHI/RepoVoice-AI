"""CLI probe running build_snapshot on a GitHub URL and printing non-secret stats only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.ingest.repo_cloner import RepoIngestError  # noqa: E402
from app.ingest.repo_snapshot import build_snapshot  # noqa: E402
from app.ingest.repo_url import InvalidRepoUrlError  # noqa: E402


def main() -> int:
    """Run build_snapshot and print stats, language/skip counts, and warning metadata only."""
    parser = argparse.ArgumentParser(
        description="Probe a GitHub repository via hardened shallow clone and secret scan."
    )
    parser.add_argument("url", type=str, help="HTTPS GitHub repository URL")
    args = parser.parse_args()

    settings = get_settings()
    try:
        snapshot = build_snapshot(args.url, settings)
    except (InvalidRepoUrlError, RepoIngestError) as exc:
        print(f"error fallback_reason={exc.fallback_reason}")
        return 1

    print(f"repo: {snapshot.repo.canonical_url}")
    print(f"clone_ms: {snapshot.stats.clone_ms}")
    print(f"files_seen: {snapshot.stats.files_seen}")
    print(f"files_kept: {snapshot.stats.files_kept}")
    print(f"files_dropped_for_secrets: {snapshot.stats.files_dropped_for_secrets}")
    print(f"total_bytes_read: {snapshot.stats.total_bytes_read}")
    print(f"languages: {snapshot.stats.languages}")
    print(f"skipped_by_reason: {snapshot.stats.skipped_by_reason}")
    print(f"warnings ({len(snapshot.warnings)}):")
    for warning in snapshot.warnings:
        print(f"  {warning.path}:{warning.line} {warning.rule} {warning.severity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
