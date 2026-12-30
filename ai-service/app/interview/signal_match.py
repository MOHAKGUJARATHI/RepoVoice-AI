"""Pure deterministic signal matching with stemming, synonyms, and ASR typo tolerance."""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, ConfigDict

from app.ingest.claim_mapping import stem_token
from app.voice.transcript_normalize import normalize_tech_transcript

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "at",
        "by",
        "with",
        "from",
        "into",
        "when",
        "where",
        "what",
        "which",
        "that",
        "this",
        "it",
        "its",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "as",
        "if",
        "then",
        "than",
        "using",
        "uses",
        "use",
        "via",
        "we",
        "i",
        "you",
        "my",
        "our",
        "their",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "should",
        "have",
        "has",
        "had",
        "not",
        "no",
    }
)

# Extendable synonym groups: any token in a group matches its canonical group root.
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "verify",
        "verifies",
        "verification",
        "validate",
        "validates",
        "validation",
        "check",
        "checks",
    ),
    (
        "store",
        "stores",
        "storage",
        "save",
        "saves",
        "persist",
        "persists",
        "persistence",
        "attach",
        "attaches",
        "attached",
        "assign",
        "assigns",
        "assigned",
    ),
    ("token", "tokens", "jwt", "jsonwebtoken"),
    ("error", "errors", "exception", "exceptions", "fail", "fails", "failed", "failure"),
    ("limit", "limits", "quota", "quotas", "cap", "caps", "throttle", "ratelimit"),
    ("user", "users", "account", "accounts"),
    ("cookie", "cookies"),
    ("auth", "authenticate", "authenticated", "authentication", "login", "signin"),
    ("hash", "hashes", "hashed", "hashing", "bcrypt", "bcryptjs"),
    ("cache", "cached", "caching", "redis"),
    ("database", "db", "mongodb", "mongo", "mongoose"),
    ("expire", "expired", "expiry", "expiration", "ttl"),
    ("retry", "retries", "retried", "backoff"),
    ("middleware", "handler", "guard"),
    ("route", "routes", "endpoint", "endpoints"),
    ("request", "requests", "req"),
    ("response", "responses", "res"),
    ("secret", "secrets", "key", "keys", "env", "environment"),
    ("signature", "hmac", "signed", "sign", "signing"),
    ("webhook", "webhooks", "callback", "event"),
    ("duplicate", "duplicates", "idempotent", "idempotency"),
    ("concurrent", "concurrency", "simultaneous", "parallel", "race"),
    ("scale", "scaling", "scalable", "horizontal", "distributed"),
)


def _build_synonym_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for idx, group in enumerate(_SYNONYM_GROUPS):
        canon = f"__syn_{idx}"
        for word in group:
            low = word.lower()
            mapping[low] = canon
            mapping[stem_token(low)] = canon
    return mapping


_SYNONYM_MAP: dict[str, str] = _build_synonym_map()


class SignalMatch(BaseModel):
    """Per-signal match flags and coverage ratio (indexes only, never text)."""

    model_config = ConfigDict(extra="forbid")

    hits: list[bool]
    coverage: float

    @property
    def hit_indexes(self) -> list[int]:
        """Return 0-based indexes of matched expected signals."""
        return [idx for idx, hit in enumerate(self.hits) if hit]


def _tokenize_content(text: str) -> list[str]:
    if not text.strip():
        return []
    nfkc = unicodedata.normalize("NFKC", text)
    normalized = normalize_tech_transcript(nfkc)
    expanded = _CAMEL_RE.sub(" ", normalized).lower()
    tokens: list[str] = []
    for raw in _SPLIT_RE.split(expanded):
        if not raw or len(raw) < 2 or raw in _STOPWORDS:
            continue
        stemmed = stem_token(raw)
        if stemmed in _STOPWORDS:
            continue
        tokens.append(stemmed)
    return tokens


def _canonical(token: str) -> str:
    return _SYNONYM_MAP.get(token, token)


def _edit_distance_le_one(a: str, b: str) -> bool:
    """Return True if Levenshtein edit distance between a and b is <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = sum(1 for ca, cb in zip(a, b, strict=True) if ca != cb)
        return diffs <= 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = 0
    j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif skipped:
            return False
        else:
            skipped = True
            j += 1
    return True


def _token_matches(sig_tok: str, ans_tokens: set[str], ans_canon: set[str]) -> bool:
    if sig_tok in ans_tokens:
        return True
    if _canonical(sig_tok) in ans_canon:
        return True
    if len(sig_tok) >= 6:
        for ans_tok in ans_tokens:
            if len(ans_tok) >= 6 and _edit_distance_le_one(sig_tok, ans_tok):
                return True
    return False


def match_signals(answer_text: str, expected_signals: list[str]) -> SignalMatch:
    """Match normalized answer tokens against each expected signal deterministically."""
    if not expected_signals:
        return SignalMatch(hits=[], coverage=0.0)

    ans_list = _tokenize_content(answer_text)
    ans_tokens = set(ans_list)
    ans_canon = {_canonical(tok) for tok in ans_tokens}

    hits: list[bool] = []
    for signal in expected_signals:
        sig_tokens = list(dict.fromkeys(_tokenize_content(signal)))
        if not sig_tokens:
            hits.append(False)
            continue
        matched = sum(1 for st in sig_tokens if _token_matches(st, ans_tokens, ans_canon))
        ratio = matched / len(sig_tokens)
        min_required = 2 if len(sig_tokens) >= 3 else 1
        hits.append(matched >= min_required and ratio >= 0.60)

    coverage = round(sum(1 for h in hits if h) / len(expected_signals), 4)
    return SignalMatch(hits=hits, coverage=coverage)
