"""Pure PII and URL redaction for resume text before any LLM call."""

import re

from pydantic import BaseModel

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

_SCHEME_URL_RE = re.compile(
    r"""(?i)\b(?:https?://|www\.)[^\s<>"'`{}\[\](),]+"""
)

# Bare domain URLs without scheme; intentionally excludes code extensions (.js, .ts, .json, etc.)
# and bare .io without a path so Node.js, express.json, socket.io, v1.2, etc. stay intact.
_BARE_HOST_WITH_PATH_RE = re.compile(
    r"""(?i)(?<![A-Za-z0-9.@-])(?:[A-Za-z0-9-]+\.)+"""
    r"""(?:com|org|net|edu|gov|dev|app|site|me|co|info|xyz|tech|in|ai|io|cloud|ly|ee)\b"""
    r"""(?:/[^\s<>"'`{}\[\](),]*)?"""
)
_CODE_FILE_TLDS = frozenset(
    {
        "js",
        "ts",
        "tsx",
        "jsx",
        "mjs",
        "cjs",
        "py",
        "json",
        "yml",
        "yaml",
        "md",
        "css",
        "html",
        "sql",
    }
)

# Phone numbers: supports +91 98765 43210, +91-9876543210, (020) 1234-5678,
# +1 (555) 123-4567, 555-123-4567, and 10-digit mobile numbers.
# Avoids years (2022-2026), versions (v1.2), GPAs (3.5), and React 18.
_PHONE_RE = re.compile(
    r"""(?<!\w)(?:"""
    r"""\+\d{1,3}[\s.-]?\(?\d{2,5}\)?[\s.-]?\d{3,5}[\s.-]?\d{3,5}"""
    r"""|\(\d{2,5}\)[\s.-]?\d{3,5}[\s.-]?\d{3,5}"""
    r"""|\b\d{3}[-.]\d{3}[-.]\d{4}\b"""
    r"""|\b[6-9]\d{4}[\s-]?\d{5}\b"""
    r""")(?!\w)"""
)


class RedactionResult(BaseModel):
    """Redacted resume text plus non-secret removal counts."""

    text: str
    emails_removed: int
    phones_removed: int
    urls_removed: int


def _replace_bare_url(match: re.Match[str], counter: list[int]) -> str:
    token = match.group(0)
    host_part = token.split("/", 1)[0]
    tld = host_part.rsplit(".", 1)[-1].lower()
    if tld in _CODE_FILE_TLDS:
        return token
    # Keep bare "socket.io" intact when there is no path segment.
    if tld == "io" and "/" not in token:
        return token
    counter[0] += 1
    return "[REDACTED_URL]"


def _replace_phone(match: re.Match[str], counter: list[int]) -> str:
    raw = match.group(0)
    digits = sum(1 for ch in raw if ch.isdigit())
    if digits < 8 or digits > 15:
        return raw
    counter[0] += 1
    return "[REDACTED_PHONE]"


def redact_resume_pii_with_stats(text: str) -> RedactionResult:
    """Redact emails, phone numbers, and all URLs while keeping technical tokens intact."""
    emails_count = 0
    urls_count = [0]
    phones_count = [0]

    def _email_sub(_match: re.Match[str]) -> str:
        nonlocal emails_count
        emails_count += 1
        return "[REDACTED_EMAIL]"

    def _scheme_url_sub(_match: re.Match[str]) -> str:
        urls_count[0] += 1
        return "[REDACTED_URL]"

    cleaned = _EMAIL_RE.sub(_email_sub, text)
    cleaned = _SCHEME_URL_RE.sub(_scheme_url_sub, cleaned)
    cleaned = _BARE_HOST_WITH_PATH_RE.sub(lambda m: _replace_bare_url(m, urls_count), cleaned)
    cleaned = _PHONE_RE.sub(lambda m: _replace_phone(m, phones_count), cleaned)

    return RedactionResult(
        text=cleaned,
        emails_removed=emails_count,
        phones_removed=phones_count[0],
        urls_removed=urls_count[0],
    )


def redact_resume_pii(text: str) -> str:
    """Remove emails, phone numbers, and all URLs from resume text."""
    return redact_resume_pii_with_stats(text).text
