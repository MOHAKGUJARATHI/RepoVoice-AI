"""Pure deterministic signal matching for spoken answers (synonyms, splits, ASR typos)."""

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
        "still",
        "also",
        "just",
        "only",
        "each",
        "before",
        "after",
    }
)

# Low-information filler/generic tokens excluded from signal denominator when others exist.
_LOW_INFO_RAW: frozenset[str] = frozenset(
    {
        "use",
        "uses",
        "using",
        "call",
        "calls",
        "function",
        "code",
        "data",
        "request",
        "requests",
        "response",
        "responses",
        "value",
        "values",
        "object",
        "json",
        "res",
        "req",
        "flag",
        "set",
        "handle",
        "handles",
        "handling",
    }
)
_LOW_INFO_STEMS: frozenset[str] = frozenset(
    {stem_token(w) for w in _LOW_INFO_RAW} | _LOW_INFO_RAW
)

# Multi-word spoken phrases normalized to canonical single tokens before splitting.
_PHRASE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdot\b", re.IGNORECASE), " "),
    (re.compile(r"\bhttp[\s-]+only\b", re.IGNORECASE), "httponly"),
    (re.compile(r"\bone\s+by\s+one\b", re.IGNORECASE), "sequential"),
    (re.compile(r"\bin\s+order\b", re.IGNORECASE), "sequential"),
    (re.compile(r"\bsame\s+time\b", re.IGNORECASE), "concurrent"),
    (re.compile(r"\bat\s+once\b", re.IGNORECASE), "concurrent"),
    (re.compile(r"\bno\s+token\b", re.IGNORECASE), "missing token"),
    (re.compile(r"\btoo\s+many\s+requests\b", re.IGNORECASE), "429"),
    (re.compile(r"\bunauthorized\b", re.IGNORECASE), "401"),
    (re.compile(r"\bforbidden\b", re.IGNORECASE), "403"),
    (re.compile(r"\brate[\s-]+limit(?:ing|er|ed|s)?\b", re.IGNORECASE), "limit"),
    (re.compile(r"\bnot\s+found\b", re.IGNORECASE), "missing"),
    (re.compile(r"\bkey[\s-]+value\b", re.IGNORECASE), "store"),
    (re.compile(r"\bstatus\s+code\b", re.IGNORECASE), "status"),
    (re.compile(r"\benv\s+var(?:s|iables?)?\b", re.IGNORECASE), "environment"),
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
        "decode",
        "decodes",
        "decoded",
        "confirm",
        "confirms",
    ),
    (
        "store",
        "stores",
        "storage",
        "save",
        "saves",
        "saved",
        "persist",
        "persists",
        "persistence",
        "write",
        "writes",
        "update",
        "updates",
        "keep",
        "keeps",
        "record",
        "records",
        "attach",
        "attaches",
        "attached",
        "assign",
        "assigns",
        "assigned",
    ),
    ("token", "tokens", "jwt", "jsonwebtoken"),
    (
        "error",
        "errors",
        "exception",
        "exceptions",
        "fail",
        "fails",
        "failed",
        "failure",
        "throw",
        "throws",
        "thrown",
        "catch",
        "catches",
        "reject",
        "rejects",
        "invalid",
    ),
    (
        "limit",
        "limits",
        "quota",
        "quotas",
        "cap",
        "caps",
        "capped",
        "maximum",
        "max",
        "allowed",
        "throttle",
        "ratelimit",
    ),
    ("plan", "plans", "subscription", "subscriptions", "tier", "tiers"),
    ("user", "users", "account", "accounts", "customer", "customers"),
    ("cookie", "cookies"),
    ("auth", "authenticate", "authenticated", "authentication", "login", "signin"),
    ("hash", "hashes", "hashed", "hashing", "bcrypt", "bcryptjs"),
    ("cache", "cached", "caching", "redis"),
    ("database", "db", "mongodb", "mongo", "mongoose", "document", "documents", "collection"),
    ("expire", "expired", "expiry", "expiration", "ttl"),
    ("fallback", "otherwise", "instead", "retry", "retries", "retried", "backoff", "backup"),
    ("sequential", "sequentially", "loop", "loops", "iterate", "iterates"),
    ("middleware", "handler", "handlers", "guard", "guards", "interceptor", "layer"),
    ("route", "routes", "router", "endpoint", "endpoints"),
    ("return", "returns", "respond", "responds", "send", "sends"),
    ("status", "401", "403", "429"),
    ("secret", "secrets", "key", "keys", "env", "environment"),
    ("signature", "hmac", "signed", "sign", "signing"),
    ("webhook", "webhooks", "callback", "event", "events"),
    ("duplicate", "duplicates", "idempotent", "idempotency"),
    ("concurrent", "concurrency", "simultaneous", "simultaneously", "parallel", "race"),
    ("scale", "scaling", "scalable", "horizontal", "distributed", "instances"),
    ("count", "counts", "counter", "counters", "number", "total"),
    ("exceed", "exceeds", "exceeded", "over", "above", "hit", "hits", "reach", "reached"),
    ("compare", "compares", "against", "than"),
    ("missing", "absent", "empty", "deleted"),
    ("choose", "chooses", "pick", "picks", "select", "selects", "decide", "decides"),
    ("active", "enabled", "running", "valid"),
)


def _build_synonym_map() -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for idx, group in enumerate(_SYNONYM_GROUPS):
        canon = f"__syn_{idx}"
        for word in group:
            low = word.lower()
            for form in (low, stem_token(low)):
                lst = mapping.setdefault(form, [])
                if canon not in lst:
                    lst.append(canon)
    return mapping


_SYNONYM_MAP: dict[str, list[str]] = _build_synonym_map()


class SignalMatch(BaseModel):
    """Per-signal match flags and coverage ratio (indexes only, never text)."""

    model_config = ConfigDict(extra="forbid")

    hits: list[bool]
    coverage: float

    @property
    def hit_indexes(self) -> list[int]:
        """Return 0-based indexes of matched expected signals."""
        return [idx for idx, hit in enumerate(self.hits) if hit]


def _tokenize_raw(text: str) -> list[str]:
    if not text.strip():
        return []
    nfkc = unicodedata.normalize("NFKC", text)
    normalized = normalize_tech_transcript(nfkc)
    # Split camelCase first so "httpOnly" and spoken "http only" hit the same phrase rules.
    expanded = _CAMEL_RE.sub(" ", normalized).lower()
    for pattern, repl in _PHRASE_REPLACEMENTS:
        expanded = pattern.sub(repl, expanded)
    tokens: list[str] = []
    for raw in _SPLIT_RE.split(expanded):
        if not raw or len(raw) < 2 or raw in _STOPWORDS:
            continue
        stemmed = stem_token(raw)
        if stemmed in _STOPWORDS:
            continue
        tokens.append(stemmed)
    return tokens


def _tokenize_signal(text: str) -> list[str]:
    raw_tokens = list(dict.fromkeys(_tokenize_raw(text)))
    if not raw_tokens:
        return []
    informative = [
        tok
        for tok in raw_tokens
        if tok not in _LOW_INFO_STEMS and tok != stem_token("check")
    ]
    if informative:
        return informative
    # Keep "check" if it is the only content word left.
    non_generic = [tok for tok in raw_tokens if tok not in _LOW_INFO_STEMS]
    return non_generic or raw_tokens


def _canonical_set(token: str) -> list[str]:
    syns = _SYNONYM_MAP.get(token)
    if syns:
        return syns
    return [token]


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
    if any(c in ans_canon for c in _canonical_set(sig_tok)):
        return True
    if len(sig_tok) >= 6:
        for ans_tok in ans_tokens:
            if len(ans_tok) >= 6 and _edit_distance_le_one(sig_tok, ans_tok):
                return True
    return False


def match_signals(answer_text: str, expected_signals: list[str]) -> SignalMatch:
    """Match normalized spoken answer tokens against each expected signal deterministically."""
    if not expected_signals:
        return SignalMatch(hits=[], coverage=0.0)

    ans_tokens = set(_tokenize_raw(answer_text))
    ans_canon: set[str] = set()
    for tok in ans_tokens:
        ans_canon.update(_canonical_set(tok))

    hits: list[bool] = []
    for signal in expected_signals:
        sig_tokens = _tokenize_signal(signal)
        if not sig_tokens:
            hits.append(False)
            continue
        matched = sum(1 for st in sig_tokens if _token_matches(st, ans_tokens, ans_canon))
        ratio = matched / len(sig_tokens)
        min_required = 2 if len(sig_tokens) >= 3 else 1
        hits.append(matched >= min_required and ratio >= 0.55)

    coverage = round(sum(1 for h in hits if h) / len(expected_signals), 4)
    return SignalMatch(hits=hits, coverage=coverage)
