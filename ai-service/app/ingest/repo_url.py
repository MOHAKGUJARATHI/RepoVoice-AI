"""Shared GitHub repository URL validation and normalization helpers."""

import re
from urllib.parse import urlsplit

from pydantic import BaseModel

ALLOWED_GITHUB_HOSTS: frozenset[str] = frozenset({"github.com", "www.github.com"})

RESERVED_GITHUB_OWNERS: frozenset[str] = frozenset(
    {
        "orgs",
        "settings",
        "topics",
        "marketplace",
        "sponsors",
        "features",
        "about",
        "pricing",
        "login",
        "join",
        "explore",
        "notifications",
        "issues",
        "pulls",
        "codespaces",
        "collections",
        "events",
        "apps",
    }
)

_TRAILING_PUNCT = ".,;:!?)]}'\""
_CONTROL_OR_WS_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")


class InvalidRepoUrlError(ValueError):
    """Raised when a repository URL fails strict GitHub allowlist validation."""

    fallback_reason: str = "invalid_url"

    def __init__(self, message: str, reason: str = "invalid_url") -> None:
        super().__init__(message)
        self.reason = reason


class RepoRef(BaseModel):
    """Validated GitHub repository identity and canonical HTTPS clone URL."""

    owner: str
    repo: str
    canonical_url: str


def clean_raw_url(raw_url: str) -> str:
    """Trim surrounding whitespace and trailing prose punctuation from a raw URL."""
    return raw_url.strip().rstrip(_TRAILING_PUNCT)


def parse_github_repo_url(
    raw_url: str,
    *,
    allow_http: bool,
    allow_subpaths: bool,
    allow_query_fragment: bool,
    reject_control_chars: bool,
) -> tuple[RepoRef | None, str | None, str]:
    """Parse and validate a GitHub repository URL.

    Returns (RepoRef, None, scheme) on success, or (None, reason_code, scheme) on rejection.
    """
    if reject_control_chars and _CONTROL_OR_WS_RE.search(raw_url):
        return None, "whitespace_or_control_chars", ""

    cleaned = clean_raw_url(raw_url)
    if not cleaned:
        return None, "empty_url", ""

    candidate = cleaned
    if (
        allow_subpaths
        and "://" not in candidate
        and candidate.lower().startswith(
            ("github.com/", "www.github.com/", "linkedin.com/", "www.linkedin.com/")
        )
    ):
        candidate = f"https://{candidate}"

    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None, "malformed_url", ""

    scheme = parsed.scheme.lower()
    allowed_schemes = {"http", "https"} if allow_http else {"https"}
    if scheme not in allowed_schemes:
        return None, "unsupported_scheme", scheme

    if parsed.username is not None or parsed.password is not None:
        return None, "credentials_in_url", scheme

    # Check netloc directly so explicit ports (e.g. github.com:443) are rejected.
    netloc = parsed.netloc.lower()
    host = (parsed.hostname or "").lower()
    if netloc not in ALLOWED_GITHUB_HOSTS:
        if host == "linkedin.com" or host.endswith(".linkedin.com"):
            return None, "linkedin_url", scheme
        if "github" in host:
            return None, "disallowed_github_host", scheme
        return None, "non_github_host", scheme

    if not allow_query_fragment and (parsed.query or parsed.fragment):
        return None, "unexpected_query_or_fragment", scheme

    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        return None, "bare_github_root", scheme

    owner = parts[0]
    if owner.lower() in RESERVED_GITHUB_OWNERS:
        return None, "reserved_github_path", scheme

    if len(parts) < 2:
        return None, "bare_profile_link", scheme

    if not allow_subpaths and len(parts) > 2:
        return None, "extra_path_segments", scheme

    repo = parts[1]
    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    if allow_subpaths:
        repo = repo.rstrip(_TRAILING_PUNCT)

    if (
        owner in {".", ".."}
        or repo in {".", ".."}
        or not _GITHUB_SEGMENT_RE.match(owner)
        or not _GITHUB_SEGMENT_RE.match(repo)
    ):
        return None, "invalid_repo_path", scheme

    canonical = f"https://github.com/{owner}/{repo}"
    return RepoRef(owner=owner, repo=repo, canonical_url=canonical), None, scheme


def validate_repo_url(url: str) -> RepoRef:
    """Strictly validate a GitHub repository URL for cloning.

    Accepts HTTPS github.com / www.github.com URLs only (rejects http://, ports,
    credentials, IP/localhost hosts, extra path segments beyond optional '.git',
    query/fragment, whitespace, and control characters).
    """
    ref, reason, _scheme = parse_github_repo_url(
        url,
        allow_http=False,
        allow_subpaths=False,
        allow_query_fragment=False,
        reject_control_chars=True,
    )
    if ref is None:
        raise InvalidRepoUrlError(f"Rejected repository URL ({reason})", reason=reason or "invalid")
    return ref
