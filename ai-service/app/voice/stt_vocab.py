"""Software-interview vocabulary and Deepgram Nova-3 keyterm budget helpers.

Official docs:
- Keyterm Prompting (Nova-3, max 500 tokens combined across all keyterms, no weights):
  https://developers.deepgram.com/docs/keyterm
- Models & languages (Nova-3, en-IN support):
  https://developers.deepgram.com/docs/models-languages-overview
"""

import math
import re
from collections.abc import Sequence

from app.voice.sample_node import QuestionNode

# Documented Deepgram Nova-3 Keyterm Prompting limits:
# https://developers.deepgram.com/docs/keyterm
MAX_KEYTERM_TOKENS = 500
MAX_KEYTERM_COUNT = 100

BASE_TECH_TERMS: tuple[str, ...] = (
    # Frameworks, runtimes & libraries
    "express",
    "Express.js",
    "Node.js",
    "React",
    "useEffect",
    "useState",
    "Next.js",
    "Vue",
    "FastAPI",
    "Pydantic",
    "Mongoose",
    "Vite",
    "Tailwind",
    "Tailwind CSS",
    "pytest",
    "Vitest",
    "ESLint",
    "Prettier",
    # Languages & core concepts
    "TypeScript",
    "JavaScript",
    "Python",
    "SQL",
    "async",
    "await",
    "dependency injection",
    "middleware",
    "ORM",
    "REST",
    "GraphQL",
    "gRPC",
    "API",
    "JSON",
    "HTML",
    "CSS",
    "DOM",
    "SSR",
    # Databases, caching & infra
    "MongoDB",
    "aggregation",
    "PostgreSQL",
    "MySQL",
    "SQLite",
    "Redis",
    "TTL",
    "Docker",
    "Docker Compose",
    "Kubernetes",
    "Nginx",
    "CDN",
    "AWS",
    "S3",
    "Kafka",
    "RabbitMQ",
    "Elasticsearch",
    "WebSocket",
    # Security, auth & webhooks
    "HMAC",
    "SHA-256",
    "webhook",
    "signature",
    "raw body",
    "timingSafeEqual",
    "replay attack",
    "timing attack",
    "idempotency",
    "idempotent",
    "rate limiting",
    "JWT",
    "refresh token",
    "access token",
    "OAuth",
    "bcrypt",
    "CORS",
    "CSRF",
    "XSS",
    "HTTP",
    "HTTPS",
    "TLS",
    "SSL",
    # Tooling & engineering verbs
    "Git",
    "GitHub",
    "CI/CD",
    "pnpm",
    "npm",
    "uv",
    "Ruff",
    "pyright",
    "parse",
    "parsing",
    "verify",
    "UUID",
    "Linux",
)

_TOKEN_PART_RE = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9\s]+")
_IDENTIFIER_RE = re.compile(
    r"\b(?:"
    r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*"
    r"|[a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Z]{2,}(?:-[A-Z0-9]+)*"
    r"|[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+"
    r")\b"
)


def estimate_keyterm_tokens(term: str) -> int:
    """Conservatively estimate token count for a keyterm against Deepgram's 500-token limit.

    Official docs: https://developers.deepgram.com/docs/keyterm
    """
    parts = _TOKEN_PART_RE.findall(term)
    if not parts:
        return 0
    total = 0
    for part in parts:
        total += max(1, math.ceil(len(part) / 4))
    return total


def build_keyterms(
    session_terms: Sequence[str],
    *,
    base_terms: Sequence[str] = BASE_TECH_TERMS,
    max_count: int = MAX_KEYTERM_COUNT,
    max_tokens: int = MAX_KEYTERM_TOKENS,
) -> list[str]:
    """Merge session and base tech terms with session priority, dedupe, and limit enforcement.

    Deduplicates case-insensitively keeping the first occurrence (so session terms take
    precedence and occupy budget before base terms). Caps both total term count and
    estimated token count per Deepgram's Keyterm Prompting limits:
    https://developers.deepgram.com/docs/keyterm
    """
    result: list[str] = []
    seen_lower: set[str] = set()
    used_tokens = 0

    for source in (session_terms, base_terms):
        for raw in source:
            term = raw.strip()
            if not term:
                continue
            key = term.casefold()
            if key in seen_lower:
                continue
            cost = estimate_keyterm_tokens(term)
            if cost <= 0:
                continue
            if len(result) >= max_count or used_tokens + cost > max_tokens:
                continue
            seen_lower.add(key)
            result.append(term)
            used_tokens += cost

    return result


def extract_node_keyterms(node: QuestionNode) -> list[str]:
    """Extract concise technical identifiers from a QuestionNode for STT keyterm prompting."""
    extracted: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = term.strip()
        if not cleaned or len(cleaned) < 2:
            return
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            extracted.append(cleaned)

    if node.file_ref:
        ref_parts = node.file_ref.split(":")
        file_part = ref_parts[0].rsplit("/", 1)[-1]
        _add(file_part)
        for symbol in ref_parts[1:]:
            _add(symbol)

    texts = [node.concept, *node.expected_signals, *node.common_wrong_answers]
    for text in texts:
        for match in _IDENTIFIER_RE.findall(text):
            _add(match)

    return extracted
