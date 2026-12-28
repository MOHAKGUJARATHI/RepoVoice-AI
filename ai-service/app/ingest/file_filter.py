"""Repository file allowlist/denylist filter that never opens denied files."""

import fnmatch
import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from app.config import Settings

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "dist",
        "build",
        "out",
        "vendor",
        "venv",
        ".venv",
        "__pycache__",
        ".next",
        ".nuxt",
        "coverage",
        ".turbo",
        ".cache",
        "target",
    }
)

ALLOWED_ENV_DOCS: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
    }
)

DENY_PATTERNS: tuple[str, ...] = (
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "id_rsa*",
    "id_ed25519*",
    "*.ppk",
    "credentials.json",
    "serviceaccount*.json",
    "service-account*.json",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "*.tfstate",
    "*.tfstate.*",
    "*.tfvars",
    "secrets.*",
    "secret.*",
    "*.keystore",
)

LOCKFILES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "bun.lockb",
        "bun.lock",
        "poetry.lock",
        "uv.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
    }
)

GENERATED_PATTERNS: tuple[str, ...] = (
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.map",
    "*.generated.*",
)

SOURCE_EXTENSIONS: dict[str, str] = {
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".py": "python",
}

DOCKER_FILENAMES: frozenset[str] = frozenset(
    {
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "compose.yml",
        "compose.yaml",
        "procfile",
    }
)

BINARY_CHECK_BYTES = 8 * 1024
MAX_LINE_LENGTH = 5000


class FileCandidate(BaseModel):
    """Metadata for a file permitted past name, symlink, binary, and budget checks."""

    path_rel: str
    size: int
    language: str


def _empty_counter() -> Counter[str]:
    return Counter()


@dataclass
class FilterStats:
    """Counters recorded during candidate file filtering."""

    files_seen: int = 0
    files_kept: int = 0
    total_bytes_selected: int = 0
    skipped_by_reason: Counter[str] = field(default_factory=_empty_counter)

    def skip(self, reason: str) -> None:
        """Increment skip counter for a non-secret reason code."""
        self.skipped_by_reason[reason] += 1


def is_denied_filename(filename: str) -> bool:
    """Return True if filename matches sensitive denylist (checked BEFORE any open())."""
    lower = filename.lower()
    if lower in ALLOWED_ENV_DOCS:
        return False
    if lower == ".env" or lower.startswith(".env."):
        return True
    return any(fnmatch.fnmatch(lower, pattern) for pattern in DENY_PATTERNS)


def detect_language(filename: str, rel_path: str = "") -> str | None:
    """Return language tag for supported source/manifest/infra files, or None to skip."""
    lower = filename.lower()
    if lower in ALLOWED_ENV_DOCS:
        return "dotenv_example"
    if lower in ("package.json", "tsconfig.json"):
        return "json"
    if lower == "requirements.txt" or (
        lower.startswith("requirements") and lower.endswith(".txt")
    ):
        return "requirements"
    if lower == "pyproject.toml":
        return "toml"
    if lower.startswith("readme"):
        return "markdown"
    if lower in DOCKER_FILENAMES or lower.startswith("dockerfile."):
        return "docker"
    norm_rel = rel_path.replace("\\", "/").lower()
    if norm_rel.startswith(".github/workflows/") and lower.endswith((".yml", ".yaml")):
        return "ci"
    ext = os.path.splitext(lower)[1]
    return SOURCE_EXTENSIONS.get(ext)


def _is_lock_or_generated(filename: str) -> bool:
    lower = filename.lower()
    if lower in LOCKFILES:
        return True
    return any(fnmatch.fnmatch(lower, pattern) for pattern in GENERATED_PATTERNS)


def _is_within_root(path: Path, root_real: str) -> bool:
    resolved = os.path.realpath(path)
    try:
        return os.path.commonpath([root_real, resolved]) == root_real
    except ValueError:
        return False


def _is_binary_or_minified(path: Path) -> str | None:
    """Return 'binary' or 'minified' if file fails inspection, else None."""
    try:
        with path.open("rb") as fh:
            head = fh.read(BINARY_CHECK_BYTES)
            if b"\x00" in head:
                return "binary"
            fh.seek(0)
            for raw_line in fh:
                if len(raw_line) > MAX_LINE_LENGTH:
                    return "minified"
    except OSError:
        return "unreadable"
    return None


def iter_candidate_files(
    root: Path,
    settings: Settings,
    stats: FilterStats | None = None,
) -> Iterator[FileCandidate]:
    """Yield allowed FileCandidate entries under root without ever opening denied files."""
    tracker = stats if stats is not None else FilterStats()
    root_real = os.path.realpath(root)
    max_file_bytes = settings.repo_max_file_kb * 1024
    max_total_bytes = settings.repo_max_total_read_mb * 1024 * 1024

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            full_dir = Path(dirpath) / dirname
            if dirname in SKIP_DIRS:
                tracker.skip("skipped_dir")
                continue
            if full_dir.is_symlink() or not _is_within_root(full_dir, root_real):
                tracker.skip("symlink_or_outside_root")
                continue
            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            tracker.files_seen += 1
            full_path = Path(dirpath) / filename

            # Check symlink/path escape and denylist BEFORE calling open() or reading bytes.
            if full_path.is_symlink() or not _is_within_root(full_path, root_real):
                tracker.skip("symlink_or_outside_root")
                continue

            if is_denied_filename(filename):
                tracker.skip("denied_sensitive_file")
                continue

            if _is_lock_or_generated(filename):
                tracker.skip("lock_or_generated")
                continue

            rel_path = os.path.relpath(full_path, root).replace("\\", "/")
            language = detect_language(filename, rel_path)
            if language is None:
                tracker.skip("unsupported_extension")
                continue

            try:
                size = full_path.stat().st_size
            except OSError:
                tracker.skip("unreadable")
                continue

            if size > max_file_bytes:
                tracker.skip("file_too_large")
                continue

            if tracker.files_kept >= settings.repo_max_files:
                tracker.skip("max_files_cap")
                continue

            if tracker.total_bytes_selected + size > max_total_bytes:
                tracker.skip("max_total_bytes_cap")
                continue

            content_issue = _is_binary_or_minified(full_path)
            if content_issue is not None:
                tracker.skip(content_issue)
                continue

            tracker.files_kept += 1
            tracker.total_bytes_selected += size
            yield FileCandidate(path_rel=rel_path, size=size, language=language)
