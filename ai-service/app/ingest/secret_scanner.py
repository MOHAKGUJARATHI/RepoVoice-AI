"""Pure in-memory secret scanner with HIGH-drop / LOW-redact policy.

Never logs, stores, or includes matched secret values in findings, repr, or exceptions.
"""

import math
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel

REDACTED_MARKER = "[REDACTED_SECRET]"
ENTROPY_THRESHOLD = 4.0
ENTROPY_MIN_LENGTH = 24

Severity = Literal["HIGH", "LOW"]

# Compiled once at module load.
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_HIGH_INLINE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws_access_key_id", re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b")),
    (
        "aws_secret_access_key",
        re.compile(
            r"(?i)aws[a-z0-9_.-]{0,20}secret[a-z0-9_.-]{0,20}"
            r"""["']?\s*[:=]\s*["']?([A-Za-z0-9/+=]{40})["']?"""
        ),
    ),
    (
        "github_token",
        re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,})\b"),
    ),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("stripe_live_key", re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "connection_url_credentials",
        re.compile(
            r"\b(?:mongodb(?:\+srv)?|postgres(?:ql)?|mysql|redis|amqps?)://"
            r"[^\s:/?#\"']+:[^\s@/?#\"']+@[^\s\"']+"
        ),
    ),
)

_GENERIC_ASSIGN_RE = re.compile(
    r"""(?i)\b(?:[a-z0-9_]*?(?:api[_-]?key|secret|token|password|passwd|auth(?:[_-]?token)?)[a-z0-9_]*)\b"""
    r"""\s*[:=]\s*(['"])([^'"\r\n]{8,})\1"""
)
_QUOTED_ASSIGN_VALUE_RE = re.compile(r"""[:=]\s*(['"])([^'"\r\n]{24,})\1""")
_HEX_ONLY_RE = re.compile(r"^[0-9a-fA-F]+$")
_URL_NO_CREDS_RE = re.compile(r"^https?://[^@]+$", re.IGNORECASE)
_ENV_REF_RE = re.compile(
    r"^(?:process\.env\.|import\.meta\.env\.|os\.environ|os\.getenv|env\.)",
    re.IGNORECASE,
)
_PLACEHOLDER_SUBSTRINGS: tuple[str, ...] = (
    "your_api_key",
    "your-api-key",
    "your_secret",
    "your_token",
    "changeme",
    "example",
    "placeholder",
    "replace_me",
    "dummy",
    "sample",
    "redacted_secret",
    "test_secret",
    "fake_secret",
)
_REPEATED_CHAR_RE = re.compile(r"^(.)\1+$")
_ANGLE_PLACEHOLDER_RE = re.compile(r"^<[^>]+>$")
_PURE_ALPHA_RE = re.compile(r"^[A-Za-z]+$")


class SecretFinding(BaseModel):
    """Non-sensitive metadata for one detected secret (never contains the matched value)."""

    rule: str
    severity: Severity
    line: int


class ScanResult(BaseModel):
    """Outcome of scanning one file's text in memory."""

    redacted_text: str
    findings: list[SecretFinding]
    drop: bool


def shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not value:
        return 0.0
    length = len(value)
    counts = Counter(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_placeholder(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return True
    if _ANGLE_PLACEHOLDER_RE.match(stripped):
        return True
    if _ENV_REF_RE.match(stripped):
        return True
    lower = stripped.lower()
    if lower in {"xxxxxxxx", "xxxxxxxxx", "xxxxxxxxxx", "********"}:
        return True
    if "xxxxx" in lower or _REPEATED_CHAR_RE.match(lower):
        return True
    return any(marker in lower for marker in _PLACEHOLDER_SUBSTRINGS)


def _line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _looks_like_high_entropy_secret(value: str) -> bool:
    if len(value) < ENTROPY_MIN_LENGTH:
        return False
    if " " in value or "\t" in value:
        return False
    if _is_placeholder(value):
        return False
    if _HEX_ONLY_RE.match(value):
        return False
    if _URL_NO_CREDS_RE.match(value):
        return False
    if _PURE_ALPHA_RE.match(value):
        return False
    return shannon_entropy(value) > ENTROPY_THRESHOLD


def _is_comment_line(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith(("//", "#", "/*", "*"))


def _redact_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(text[cursor:start])
        parts.append(REDACTED_MARKER)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def scan_text(text: str) -> ScanResult:
    """Scan UTF-8 source text for secrets without I/O or value leakage."""
    findings: list[SecretFinding] = []
    high_hit = False

    # 1. Multi-line PEM private key blocks (HIGH -> drop whole file).
    for pem_match in _PEM_BLOCK_RE.finditer(text):
        high_hit = True
        findings.append(
            SecretFinding(
                rule="pem_private_key",
                severity="HIGH",
                line=_line_number_at(text, pem_match.start()),
            )
        )

    # 2. Inline HIGH rules (checked line-by-line for accurate line numbers).
    redact_spans: list[tuple[int, int]] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        line_num = text.count("\n", 0, offset) + 1
        line_body = raw_line.rstrip("\r\n")

        for rule_name, pattern in _HIGH_INLINE_RULES:
            for match in pattern.finditer(line_body):
                candidate = match.group(1) if match.lastindex else match.group(0)
                if rule_name == "aws_secret_access_key" and _is_placeholder(candidate):
                    continue
                if rule_name == "connection_url_credentials" and (
                    "user:pass" in candidate.lower() or "<password>" in candidate.lower()
                ):
                    continue
                high_hit = True
                findings.append(SecretFinding(rule=rule_name, severity="HIGH", line=line_num))

        if not _is_comment_line(line_body):
            # 3. LOW: generic secret assignments.
            covered_ranges: list[tuple[int, int]] = []
            for match in _GENERIC_ASSIGN_RE.finditer(line_body):
                val = match.group(2)
                if _is_placeholder(val):
                    continue
                val_start = offset + match.start(2)
                val_end = offset + match.end(2)
                covered_ranges.append((match.start(2), match.end(2)))
                redact_spans.append((val_start, val_end))
                findings.append(
                    SecretFinding(
                        rule="generic_secret_assignment",
                        severity="LOW",
                        line=line_num,
                    )
                )

            # 4. LOW: high-entropy quoted values in assignment context.
            for match in _QUOTED_ASSIGN_VALUE_RE.finditer(line_body):
                if any(s <= match.start(2) and match.end(2) <= e for s, e in covered_ranges):
                    continue
                val = match.group(2)
                if not _looks_like_high_entropy_secret(val):
                    continue
                redact_spans.append((offset + match.start(2), offset + match.end(2)))
                findings.append(
                    SecretFinding(
                        rule="high_entropy_string",
                        severity="LOW",
                        line=line_num,
                    )
                )

        offset += len(raw_line)

    if high_hit:
        return ScanResult(redacted_text="", findings=findings, drop=True)

    redacted = _redact_spans(text, redact_spans)
    return ScanResult(redacted_text=redacted, findings=findings, drop=False)
