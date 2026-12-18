import re
from typing import Literal, Protocol, cast
from urllib.parse import urlsplit

import pymupdf
from pydantic import BaseModel

MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 10
PDF_MAGIC_HEADER = b"%PDF-"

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

_URL_RE = re.compile(
    r"""https?://[^\s<>"'`{}\[\]()]+|(?<![A-Za-z0-9.@-])(?:www\.)?(?:github|linkedin)\.com/[^\s<>"'`{}\[\]()]+""",
    re.IGNORECASE,
)
_TRAILING_PUNCT = ".,;:!?)]}'\""
_GITHUB_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+$")

LinkSource = Literal["annotation", "text"]


class _PdfPage(Protocol):
    def get_text(self, option: str) -> str: ...
    def get_links(self) -> list[dict[str, object]]: ...


class ResumeValidationError(ValueError):
    """Base error for invalid resume PDF inputs."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class InvalidPdfError(ResumeValidationError):
    """Raised when uploaded bytes are not a valid PDF document."""


class ResumeTooLargeError(ResumeValidationError):
    """Raised when PDF exceeds the 5 MB size cap."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=413)


class TooManyPagesError(ResumeValidationError):
    """Raised when PDF exceeds the 10-page limit."""


class RepoCandidate(BaseModel):
    """Normalized GitHub repository candidate extracted from a resume."""

    url: str
    source: LinkSource
    page: int


class FilteredUrlLink(BaseModel):
    """Extracted http(s) URL rejected or filtered out during resume scanning."""

    url: str
    reason: str
    source: LinkSource
    page: int


class FilteredSchemeLink(BaseModel):
    """Non-http(s) URI filtered out without exposing its potentially sensitive payload."""

    scheme: str
    reason: Literal["unsupported_scheme"] = "unsupported_scheme"
    source: LinkSource
    page: int


FilteredLink = FilteredUrlLink | FilteredSchemeLink


class ScanResult(BaseModel):
    """Output of scanning a resume PDF, keeping extracted text in memory only."""

    repo_candidates: list[RepoCandidate]
    filtered_out: list[FilteredLink]
    page_count: int
    char_count: int
    extracted_text: str


def _clean_raw_url(raw_url: str) -> str:
    return raw_url.strip().rstrip(_TRAILING_PUNCT)


def _classify_url(
    raw_url: str,
    source: LinkSource,
    page_num: int,
) -> tuple[str | None, FilteredLink | None]:
    """Normalize a GitHub repository URL or return a filtered link record."""
    cleaned = _clean_raw_url(raw_url)
    if not cleaned:
        return None, FilteredUrlLink(
            url="",
            reason="empty_url",
            source=source,
            page=page_num,
        )

    candidate = cleaned
    if "://" not in candidate and candidate.lower().startswith(
        ("github.com/", "www.github.com/", "linkedin.com/", "www.linkedin.com/")
    ):
        candidate = f"https://{candidate}"

    parsed = urlsplit(candidate)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None, FilteredSchemeLink(
            scheme=scheme or "unknown",
            source=source,
            page=page_num,
        )

    if parsed.username is not None or parsed.password is not None:
        return None, FilteredUrlLink(
            url=cleaned,
            reason="credentials_in_url",
            source=source,
            page=page_num,
        )

    netloc = parsed.netloc.lower()
    host = (parsed.hostname or "").lower()

    if netloc not in {"github.com", "www.github.com"}:
        if host == "linkedin.com" or host.endswith(".linkedin.com"):
            reason = "linkedin_url"
        elif "github" in host:
            reason = "disallowed_github_host"
        else:
            reason = "non_github_host"
        return None, FilteredUrlLink(url=cleaned, reason=reason, source=source, page=page_num)

    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        return None, FilteredUrlLink(
            url=cleaned,
            reason="bare_github_root",
            source=source,
            page=page_num,
        )

    owner = parts[0]
    if owner.lower() in RESERVED_GITHUB_OWNERS:
        return None, FilteredUrlLink(
            url=cleaned,
            reason="reserved_github_path",
            source=source,
            page=page_num,
        )

    if len(parts) < 2:
        return None, FilteredUrlLink(
            url=cleaned,
            reason="bare_profile_link",
            source=source,
            page=page_num,
        )

    repo = parts[1]
    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    repo = repo.rstrip(_TRAILING_PUNCT)

    if (
        not repo
        or repo in {".", ".."}
        or not _GITHUB_OWNER_RE.match(owner)
        or not _GITHUB_REPO_RE.match(repo)
    ):
        return None, FilteredUrlLink(
            url=cleaned,
            reason="invalid_repo_path",
            source=source,
            page=page_num,
        )

    return f"https://github.com/{owner}/{repo}", None


def scan_resume(pdf_bytes: bytes) -> ScanResult:
    """Validate and scan a resume PDF for GitHub repository links without network access."""
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ResumeTooLargeError(f"Resume PDF exceeds {MAX_PDF_BYTES} byte limit")

    if not pdf_bytes.startswith(PDF_MAGIC_HEADER):
        raise InvalidPdfError("Resume bytes must start with %PDF-")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPdfError("Unable to open PDF document") from exc

    try:
        page_count = len(doc)
        if page_count == 0:
            raise InvalidPdfError("PDF document contains no pages")
        if page_count > MAX_PDF_PAGES:
            raise TooManyPagesError(f"PDF exceeds maximum of {MAX_PDF_PAGES} pages")

        page_texts: list[str] = []
        repo_candidates: list[RepoCandidate] = []
        filtered_out: list[FilteredLink] = []
        seen_repos: set[str] = set()
        seen_filtered: set[tuple[str, str, str]] = set()

        for page_idx in range(page_count):
            page_num = page_idx + 1
            page = cast(_PdfPage, cast(object, doc[page_idx]))
            page_text = page.get_text("text")
            page_texts.append(page_text)

            raw_entries: list[tuple[str, LinkSource]] = []
            raw_links = page.get_links()
            for link in raw_links:
                uri = link.get("uri")
                if isinstance(uri, str) and uri.strip():
                    raw_entries.append((uri, "annotation"))

            for match in _URL_RE.finditer(page_text):
                raw_entries.append((match.group(0), "text"))

            for raw_url, source in raw_entries:
                normalized, filtered = _classify_url(raw_url, source, page_num)
                if normalized is not None:
                    dedupe_key = normalized.lower()
                    if dedupe_key not in seen_repos:
                        seen_repos.add(dedupe_key)
                        repo_candidates.append(
                            RepoCandidate(url=normalized, source=source, page=page_num)
                        )
                elif filtered is not None:
                    if isinstance(filtered, FilteredSchemeLink):
                        filtered_key = ("scheme", filtered.scheme, filtered.reason)
                    else:
                        filtered_key = ("url", filtered.url.lower(), filtered.reason)
                    if filtered_key not in seen_filtered:
                        seen_filtered.add(filtered_key)
                        filtered_out.append(filtered)
    finally:
        doc.close()

    extracted_text = "\n".join(page_texts)
    return ScanResult(
        repo_candidates=repo_candidates,
        filtered_out=filtered_out,
        page_count=page_count,
        char_count=len(extracted_text),
        extracted_text=extracted_text,
    )
