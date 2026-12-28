"""In-memory repository snapshot pipeline: validate -> clone -> filter -> secret-scan."""

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from app.config import Settings
from app.ingest.file_filter import FilterStats, iter_candidate_files
from app.ingest.repo_cloner import UnsupportedRepoError, clone_repo, remove_tree_safe
from app.ingest.repo_url import RepoRef, validate_repo_url
from app.ingest.secret_scanner import Severity, scan_text

SUPPORTED_SOURCE_LANGUAGES: frozenset[str] = frozenset(
    {"typescript", "javascript", "python"}
)

CloneFn = Callable[[RepoRef, Path, Settings], Path]


class SnapshotFile(BaseModel):
    """Single filtered and secret-scanned file stored in memory only."""

    path: str
    language: str
    size: int
    text: str | None
    dropped: bool


class SecretWarning(BaseModel):
    """Non-sensitive secret finding tied to a repo-relative path."""

    path: str
    rule: str
    severity: Severity
    line: int
    dropped: bool


class SnapshotStats(BaseModel):
    """Non-secret counters summarizing one repository ingestion run."""

    clone_ms: float
    files_seen: int
    files_kept: int
    files_dropped_for_secrets: int
    skipped_by_reason: dict[str, int]
    total_bytes_read: int
    languages: dict[str, int]


class RepoSnapshot(BaseModel):
    """In-memory sanitized snapshot of a cloned GitHub repository."""

    repo: RepoRef
    files: list[SnapshotFile]
    warnings: list[SecretWarning]
    stats: SnapshotStats


def build_snapshot(
    repo_url: str,
    settings: Settings,
    *,
    clone_fn: CloneFn = clone_repo,
) -> RepoSnapshot:
    """Validate, shallow-clone, filter, and secret-scan a GitHub repo strictly in memory.

    Always removes the temporary clone directory before returning or raising.
    """
    ref = validate_repo_url(repo_url)
    dest_root = Path(settings.clone_tmp_dir).resolve()
    t0 = time.monotonic()
    checkout_path = clone_fn(ref, dest_root, settings)
    clone_ms = round((time.monotonic() - t0) * 1000.0, 1)

    # clone_repo creates <dest_root>/<run_id>/repo; remove the wrapper dir in finally.
    cleanup_target = (
        checkout_path.parent
        if checkout_path.parent.parent == dest_root
        else checkout_path
    )

    files: list[SnapshotFile] = []
    warnings: list[SecretWarning] = []
    filter_stats = FilterStats()
    lang_counts: Counter[str] = Counter()
    total_bytes_read = 0
    dropped_for_secrets = 0

    try:
        for candidate in iter_candidate_files(checkout_path, settings, stats=filter_stats):
            full_path = checkout_path / candidate.path_rel
            try:
                raw_bytes = full_path.read_bytes()
            except OSError:
                filter_stats.skip("unreadable")
                continue

            total_bytes_read += len(raw_bytes)
            text = raw_bytes.decode("utf-8", errors="replace")
            scan = scan_text(text)

            for finding in scan.findings:
                warnings.append(
                    SecretWarning(
                        path=candidate.path_rel,
                        rule=finding.rule,
                        severity=finding.severity,
                        line=finding.line,
                        dropped=scan.drop,
                    )
                )

            if scan.drop:
                dropped_for_secrets += 1
                files.append(
                    SnapshotFile(
                        path=candidate.path_rel,
                        language=candidate.language,
                        size=candidate.size,
                        text=None,
                        dropped=True,
                    )
                )
            else:
                files.append(
                    SnapshotFile(
                        path=candidate.path_rel,
                        language=candidate.language,
                        size=candidate.size,
                        text=scan.redacted_text,
                        dropped=False,
                    )
                )
            lang_counts[candidate.language] += 1
    finally:
        remove_tree_safe(cleanup_target)

    source_count = sum(
        1
        for f in files
        if f.language in SUPPORTED_SOURCE_LANGUAGES and not f.dropped and f.text is not None
    )
    if source_count == 0:
        raise UnsupportedRepoError("Repository contains no supported JS/TS/Python files")

    stats = SnapshotStats(
        clone_ms=clone_ms,
        files_seen=filter_stats.files_seen,
        files_kept=len(files),
        files_dropped_for_secrets=dropped_for_secrets,
        skipped_by_reason=dict(sorted(filter_stats.skipped_by_reason.items())),
        total_bytes_read=total_bytes_read,
        languages=dict(sorted(lang_counts.items())),
    )
    return RepoSnapshot(repo=ref, files=files, warnings=warnings, stats=stats)
