"""Conservative, allowlist-only display normalization for software-interview transcripts."""

import re

from app.voice.stt_vocab import BASE_TECH_TERMS

_DOT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "express",
        "req",
        "res",
        "process",
        "console",
        "package",
        "node",
        "next",
        "vue",
        "react",
        "window",
        "document",
        "json",
        "math",
        "object",
        "array",
        "fs",
        "os",
    }
)

# Common English words that should not be unconditionally uppercased in running prose.
_SKIP_CANONICAL_CASE: frozenset[str] = frozenset({"rest"})

# Match "<obj(.prop)*> dot <identifier>" so allowlisted roots normalize chained properties too.
_DOT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
    r"\s+dot\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _build_canonical_patterns() -> list[tuple[re.Pattern[str], str]]:
    """Build case-insensitive exact-match replacement rules from BASE_TECH_TERMS."""
    # Sort longest first so multi-word/compound terms match before substrings.
    candidates = [
        term
        for term in BASE_TECH_TERMS
        if term != term.lower() and term.casefold() not in _SKIP_CANONICAL_CASE
    ]
    candidates.sort(key=len, reverse=True)
    rules: list[tuple[re.Pattern[str], str]] = []
    for term in candidates:
        escaped = re.escape(term)
        # Skip matches inside dotted identifiers like "express.json", while allowing trailing ".".
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_])(?<![A-Za-z0-9_]\.){escaped}(?![A-Za-z0-9_])(?!\.[A-Za-z0-9_])",
            re.IGNORECASE,
        )
        rules.append((pattern, term))
    return rules


_CANONICAL_RULES: list[tuple[re.Pattern[str], str]] = _build_canonical_patterns()


def _replace_dot(match: re.Match[str]) -> str:
    left = match.group(1)
    right = match.group(2)
    root = left.split(".", 1)[0]
    if root.casefold() not in _DOT_ALLOWLIST:
        return match.group(0)
    # Deepgram often emits "JSON" capitalized after "express dot"; JS member names are lowercase.
    if right.isupper() and len(right) > 1:
        right = right.lower()
    return f"{left}.{right}"


def normalize_tech_transcript(text: str) -> str:
    """Apply conservative tech-term normalization for display and LLM input.

    1. Replace " dot " with "." only when the preceding word is in _DOT_ALLOWLIST
       and the following token is identifier-like.
    2. Apply canonical casing for exact case-insensitive matches of BASE_TECH_TERMS.
    3. Perform no other rewriting.
    """
    if not text:
        return text

    result = text
    # Iterate so chained expressions like "req dot body dot user" normalize completely.
    while True:
        updated = _DOT_PATTERN.sub(_replace_dot, result)
        if updated == result:
            break
        result = updated

    for pattern, canonical in _CANONICAL_RULES:
        result = pattern.sub(canonical, result)

    return result
