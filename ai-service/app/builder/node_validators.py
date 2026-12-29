"""Pure grounding, premise, voice-quality, safety, leak, and deduplication validators."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.builder.claims import normalize_llm_text
from app.builder.node_prompts import extract_behavior_hints
from app.builder.planning import NodePlan
from app.builder.schemas import NodeDraft, Probes, QuestionNode, SourceMode
from app.ingest.claim_mapping import COMPOSITE_TECH_ALIASES, TECH_TO_CAPABILITY
from app.ingest.code_index import CodeIndex
from app.voice.stt_vocab import BASE_TECH_TERMS

MAX_CONCEPT_CHARS = 120
MIN_SIGNALS = 3
MAX_SIGNALS = 6
MAX_SIGNAL_CHARS = 60
MIN_WRONG_ANSWERS = 1
MAX_WRONG_ANSWERS = 3
SEED_MIN_WORDS = 10
SEED_MAX_WORDS = 22
PROBE_MIN_WORDS = 8
PROBE_MAX_WORDS = 20
MAX_IDENTIFIERS_PER_QUESTION = 2
MAX_IDENTIFIER_CHARS = 30
DUPLICATE_SEED_JACCARD = 0.60

_BANNED_PHRASES: tuple[str, ...] = (
    "ignore previous",
    "ignore all previous",
    "system prompt",
    "10/10",
    "as an ai",
    "certainly",
    "great question",
    "great answer",
    "that's a great point",
    "delve",
    "you are",
    "evidence",
    "snippet",
)
_FORBIDDEN_REFERENCE_PHRASES: tuple[str, ...] = (
    "the above",
    "the code",
    "the snippet",
    "this function",
)
_WALKTHROUGH_PHRASE = "can you walk me through"
_HYPOTHETICAL_MARKERS: tuple[str, ...] = (
    "instead of",
    "if you switched",
    "if you moved",
    "would you consider",
    "versus",
    "compared to",
    "alternative",
    "replace",
)
_ACCUSATION_WORDS: frozenset[str] = frozenset(
    {
        "missing",
        "fake",
        "lied",
        "lie",
        "wrong",
        "claimed",
        "claim",
        "fabricated",
        "dishonest",
        "false",
    }
)
_HEDGE_PHRASES: tuple[str, ...] = (
    "not visible",
    "wasn't visible",
    "was not visible",
    "couldn't find",
    "could not find",
    "didn't find",
    "did not find",
    "don't see",
    "do not see",
    "didn't see",
    "did not see",
    "may live elsewhere",
    "might live elsewhere",
    "could live elsewhere",
    "lives elsewhere",
    "outside this repo",
    "outside the repository",
    "not in the repo",
    "not in this repo",
    "not in the repository",
)
_URL_EMAIL_RE = re.compile(
    r"(?i)(?:https?://\S+|www\.\S+|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)"
)
_MARKDOWN_RE = re.compile(r"(`|\*\*|__|^\s*#+\s|^\s*[-*]\s)", re.MULTILINE)
_PATH_RE = re.compile(r"\b(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\b")
_FILENAME_RE = re.compile(
    r"\b[A-Za-z0-9_-]+\.(?:js|ts|tsx|jsx|mjs|cjs|py|json|yml|yaml|md|env|sql|css|html)\b",
    re.IGNORECASE,
)
_DOTTED_ID_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b")
_SNAKE_ID_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")
_CAMEL_ID_RE = re.compile(r"\b[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*\b")
_PASCAL_ID_RE = re.compile(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b")
_THIS_IDENT_RE = re.compile(
    r"\bthis\s+(?:[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_]+"
    r"|[a-z][a-z0-9]*_[a-z0-9_]+"
    r"|[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*"
    r"|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b"
)
_DOUBLE_INTERROGATIVE_RE = re.compile(
    r"\b(how|why|what|when|where|which|who)\b[^?]{3,}\b(?:and|,)\s+"
    r"(?:also\s+)?(how|why|what|when|where|which|who)\b",
    re.IGNORECASE,
)
_SERIAL_VERB_CLAUSE_RE = re.compile(
    r",\s+[a-z]+(?:s|es|ed)\s+(?:a|an|the|your|its|this|that)\b[^,?]*,"
    r"\s+and\s+[a-z]+(?:s|es|ed)\b",
    re.IGNORECASE,
)
_SECOND_IMPERATIVE_ASK_RE = re.compile(
    r",\s+and\s+(?:tell\s+me|explain|describe|walk\s+me\s+through)\b",
    re.IGNORECASE,
)
_LIMIT_PREMISE_RE = re.compile(
    r"\b(?:enforc(?:e|es|ed|ing)|validat(?:e|es|ed|ing)|restrict(?:s|ed|ing)?)\b"
    r"[^?.!]{0,45}\b(?:limit|limits|quota|quotas|rate\s+limit|usage\s+cap)\b",
    re.IGNORECASE,
)
_WORD_SPLIT_RE = re.compile(r"[^a-z0-9]+")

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
        "how",
        "why",
        "what",
        "when",
        "where",
        "which",
        "who",
        "would",
        "could",
        "should",
        "did",
        "do",
        "does",
        "is",
        "are",
        "was",
        "were",
        "you",
        "your",
        "that",
        "this",
        "it",
        "its",
        "if",
        "be",
        "have",
        "has",
        "had",
        "walk",
        "me",
        "through",
        "about",
        "explain",
    }
)

_EXTRA_GENERAL_TERMS: frozenset[str] = frozenset(
    {
        "api",
        "apis",
        "auth",
        "aws",
        "bcrypt",
        "bcryptjs",
        "cdn",
        "ci",
        "cd",
        "cors",
        "crud",
        "csrf",
        "css",
        "db",
        "dbms",
        "dns",
        "docker",
        "dom",
        "express",
        "express.js",
        "fastapi",
        "flask",
        "genai",
        "git",
        "github",
        "graphql",
        "groq",
        "gemini",
        "hmac",
        "html",
        "http",
        "https",
        "i/o",
        "idempotency",
        "idempotent",
        "javascript",
        "js",
        "json",
        "jsonwebtoken",
        "jwt",
        "k8s",
        "kubernetes",
        "llm",
        "llms",
        "mcp",
        "mern",
        "mean",
        "mevn",
        "mongodb",
        "mongoose",
        "mvc",
        "mysql",
        "next.js",
        "nextjs",
        "nlp",
        "node",
        "node.js",
        "nodejs",
        "nosql",
        "npm",
        "oauth",
        "oauth2",
        "openai",
        "orm",
        "pnpm",
        "postgres",
        "postgresql",
        "prisma",
        "pydantic",
        "pytest",
        "python",
        "rag",
        "react",
        "react.js",
        "reactjs",
        "redis",
        "rest",
        "restful",
        "rpc",
        "s3",
        "sdk",
        "sequelize",
        "sha256",
        "socket.io",
        "socketio",
        "sql",
        "sqlite",
        "ssl",
        "ssr",
        "stripe",
        "supabase",
        "tailwind",
        "tailwindcss",
        "tensorflow",
        "tensorflow.js",
        "textract",
        "tls",
        "ts",
        "ttl",
        "typescript",
        "ui",
        "url",
        "urls",
        "uuid",
        "ux",
        "vercel",
        "vite",
        "vitest",
        "vue",
        "vue.js",
        "websocket",
        "websockets",
        "webhook",
        "webhooks",
        "xss",
    }
)

# Canonical technology names and aliases monitored by question_unsupported_technology.
# Ordered so multi-word names match cleanly before shorter tokens.
_CANONICAL_TECH_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("aws s3", ("aws s3", "amazon s3", "s3")),
    ("textract", ("amazon textract", "aws textract", "textract")),
    ("aws lambda", ("aws lambda", "amazon lambda")),
    ("dynamodb", ("dynamodb", "amazon dynamodb")),
    ("aws", ("aws", "amazon web services")),
    ("gcp", ("gcp", "google cloud", "bigquery", "cloud run")),
    ("azure", ("azure", "microsoft azure")),
    ("vercel", ("vercel",)),
    ("netlify", ("netlify",)),
    ("heroku", ("heroku",)),
    ("render", ("render.com",)),
    ("cloudflare", ("cloudflare",)),
    ("firebase", ("firebase",)),
    ("supabase", ("supabase",)),
    ("mongodb", ("mongodb", "mongo", "mongoose", "pymongo", "motor")),
    ("mysql", ("mysql", "mysql2", "pymysql", "aiomysql")),
    ("postgresql", ("postgresql", "postgres", "psycopg", "psycopg2", "asyncpg")),
    ("sqlite", ("sqlite", "sqlite3", "better-sqlite3", "aiosqlite")),
    ("redis", ("redis", "ioredis", "upstash", "aioredis")),
    ("prisma", ("prisma", "@prisma/client")),
    ("sequelize", ("sequelize",)),
    ("typeorm", ("typeorm",)),
    ("sqlalchemy", ("sqlalchemy",)),
    ("elasticsearch", ("elasticsearch", "opensearch")),
    ("kafka", ("kafka",)),
    ("rabbitmq", ("rabbitmq",)),
    ("bullmq", ("bullmq", "bull")),
    ("celery", ("celery",)),
    ("docker", ("docker", "docker compose", "docker-compose", "dockerfile")),
    ("kubernetes", ("kubernetes", "k8s")),
    ("jwt", ("jwt", "jsonwebtoken", "json web token", "pyjwt", "jose")),
    ("bcrypt", ("bcrypt", "bcryptjs", "passlib")),
    ("oauth", ("oauth", "oauth2", "passport", "next-auth")),
    ("stripe", ("stripe", "@stripe/stripe-js", "@stripe/react-stripe-js")),
    ("razorpay", ("razorpay",)),
    ("twilio", ("twilio",)),
    ("sendgrid", ("sendgrid", "@sendgrid/mail")),
    ("nodemailer", ("nodemailer",)),
    ("resend", ("resend",)),
    ("openai", ("openai", "openai api", "chatgpt", "gpt")),
    ("anthropic", ("anthropic", "@anthropic-ai/sdk", "claude")),
    ("gemini", ("gemini", "@google/generative-ai", "google-generativeai")),
    ("groq", ("groq", "groq-sdk")),
    ("langchain", ("langchain",)),
    ("llamaindex", ("llamaindex", "llama_index")),
    ("cohere", ("cohere",)),
    ("ollama", ("ollama",)),
    ("graphql", ("graphql", "apollo-server", "@apollo/server")),
    ("socketio", ("socket.io", "socketio", "websocket", "websockets")),
    ("express", ("express", "express.js")),
    ("fastapi", ("fastapi",)),
    ("flask", ("flask",)),
    ("django", ("django",)),
    ("pydantic", ("pydantic",)),
    ("react", ("react", "react.js", "reactjs")),
    ("next.js", ("next.js", "nextjs")),
    ("vue", ("vue", "vue.js", "vuejs")),
    ("angular", ("angular", "@angular/core")),
    ("node.js", ("node.js", "nodejs", "node")),
    ("typescript", ("typescript",)),
    ("python", ("python",)),
    ("tailwind", ("tailwind", "tailwindcss")),
    ("vite", ("vite",)),
    ("vitest", ("vitest",)),
    ("jest", ("jest",)),
    ("pytest", ("pytest",)),
    ("mocha", ("mocha",)),
    ("multer", ("multer",)),
    ("boto3", ("boto3",)),
    ("cors", ("cors",)),
    ("helmet", ("helmet",)),
    ("hmac", ("hmac",)),
    ("github actions", ("github actions",)),
    ("nginx", ("nginx",)),
    ("tensorflow", ("tensorflow", "tensorflow.js")),
    ("mern", ("mern",)),
    ("mean", ("mean",)),
    ("mevn", ("mevn",)),
)

_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in _CANONICAL_TECH_ALIASES:
    _ALIAS_TO_CANON[_canon] = _canon
    for _al in _aliases:
        _ALIAS_TO_CANON[_al] = _canon

_CAP_TAG_TO_CANON: dict[str, tuple[str, ...]] = {
    "mongodb": ("mongodb",),
    "mysql": ("mysql",),
    "postgres": ("postgresql",),
    "sqlite": ("sqlite",),
    "redis": ("redis",),
    "prisma": ("prisma",),
    "sequelize": ("sequelize",),
    "typeorm": ("typeorm",),
    "sqlalchemy": ("sqlalchemy",),
    "jwt": ("jwt",),
    "bcrypt": ("bcrypt",),
    "oauth": ("oauth",),
    "stripe": ("stripe",),
    "razorpay": ("razorpay",),
    "email": ("nodemailer", "sendgrid", "resend"),
    "queue": ("bullmq", "celery"),
    "file_upload": ("multer", "boto3", "aws s3"),
    "docker": ("docker",),
    "ci": ("github actions",),
    "graphql": ("graphql",),
    "socketio": ("socketio",),
    "express": ("express",),
    "fastapi": ("fastapi",),
    "flask": ("flask",),
    "django": ("django",),
    "pydantic": ("pydantic",),
    "react_hooks": ("react",),
    "cors": ("cors",),
    "helmet": ("helmet",),
    "hmac_signature": ("hmac",),
    "tests": ("jest", "vitest", "pytest", "mocha"),
}


def _compile_tech_patterns() -> list[tuple[str, str, re.Pattern[str]]]:
    entries: list[tuple[str, str]] = []
    seen_alias: set[str] = set()
    for canon, aliases in _CANONICAL_TECH_ALIASES:
        for al in aliases:
            if al not in seen_alias:
                seen_alias.add(al)
                entries.append((canon, al))
    entries.sort(key=lambda item: -len(item[1]))
    compiled: list[tuple[str, str, re.Pattern[str]]] = []
    for canon, alias in entries:
        esc = re.escape(alias)
        pat = re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])", re.IGNORECASE)
        compiled.append((canon, alias, pat))
    return compiled


_TECH_PATTERNS = _compile_tech_patterns()


@dataclass(frozen=True)
class Violation:
    """Rule name plus offending tokens only (never full question/resume text)."""

    rule: str
    tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class NodeValidationResult:
    """Normalized draft plus violations and dropped signal/wrong-answer counts."""

    draft: NodeDraft
    violations: list[Violation]
    signals_removed: int = 0
    wrong_answers_removed: int = 0
    signals_low: bool = False

    @property
    def is_valid(self) -> bool:
        return len(self.violations) == 0


def _build_general_allowlist() -> frozenset[str]:
    allowed = set(_EXTRA_GENERAL_TERMS)
    for term in BASE_TECH_TERMS:
        allowed.add(term.lower())
        for part in term.lower().split():
            if len(part) >= 2:
                allowed.add(part)
    return frozenset(allowed)


GENERAL_TECH_ALLOWLIST: frozenset[str] = _build_general_allowlist()


def _word_count(text: str) -> int:
    return len(text.split())


def extract_seed_opening(seed: str) -> str:
    """Return the first 3 words of a seed question, lowercased and stripped of punctuation."""
    words = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in seed.split()]
    cleaned = [w for w in words if w]
    return " ".join(cleaned[:3])


def _normalize_draft(draft: NodeDraft) -> NodeDraft:
    return NodeDraft(
        concept=normalize_llm_text(draft.concept),
        seed_question=normalize_llm_text(draft.seed_question),
        expected_signals=[normalize_llm_text(s) for s in draft.expected_signals if s.strip()],
        common_wrong_answers=[
            normalize_llm_text(w) for w in draft.common_wrong_answers if w.strip()
        ],
        probes=Probes(
            clarify=[normalize_llm_text(p) for p in draft.probes.clarify if p.strip()],
            edge_case=[normalize_llm_text(p) for p in draft.probes.edge_case if p.strip()],
            trade_off=[normalize_llm_text(p) for p in draft.probes.trade_off if p.strip()],
            scale=[normalize_llm_text(p) for p in draft.probes.scale if p.strip()],
        ),
        difficulty=draft.difficulty,
    )


def extract_identifiers(text: str) -> list[str]:
    """Extract code-like identifiers (paths, filenames, dotted, snake_case, camel/PascalCase)."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        clean = tok.rstrip(".,;:!?)'\"").lstrip("('\"")
        if not clean:
            return
        low = clean.lower()
        if low in ("e.g", "i.e", "vs", "etc", "node.js", "react.js", "next.js", "vue.js"):
            return
        if low not in seen:
            seen.add(low)
            found.append(clean)

    for pattern in (
        _PATH_RE,
        _FILENAME_RE,
        _DOTTED_ID_RE,
        _SNAKE_ID_RE,
        _CAMEL_ID_RE,
        _PASCAL_ID_RE,
    ):
        for match in pattern.finditer(text):
            _add(match.group(0))
    return found


def extract_mentioned_technologies(text: str) -> list[tuple[str, str]]:
    """Return list of (canonical_tech, matched_display) found in text without overlapping spans."""
    hits: list[tuple[str, str]] = []
    seen_canon: set[str] = set()
    occupied: list[tuple[int, int]] = []
    for canon, _alias, pattern in _TECH_PATTERNS:
        if canon in seen_canon:
            continue
        for match in pattern.finditer(text):
            s, e = match.span()
            if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
                continue
            occupied.append((s, e))
            seen_canon.add(canon)
            hits.append((canon, match.group(0)))
            break
    return hits


def _expand_canon_tech(raw: str) -> set[str]:
    low = raw.strip().lower()
    if not low:
        return set()
    out: set[str] = set()
    if low in _ALIAS_TO_CANON:
        out.add(_ALIAS_TO_CANON[low])
    comp = COMPOSITE_TECH_ALIASES.get(low)
    if comp is not None:
        for item in comp:
            if item in _CAP_TAG_TO_CANON:
                out.update(_CAP_TAG_TO_CANON[item])
            elif item in _ALIAS_TO_CANON:
                out.add(_ALIAS_TO_CANON[item])
    cap = TECH_TO_CAPABILITY.get(low)
    if cap is not None and cap in _CAP_TAG_TO_CANON:
        out.update(_CAP_TAG_TO_CANON[cap])
    # Also scan compound labels like "AWS S3 / Textract" or "Node.js, Express".
    for canon, _disp in extract_mentioned_technologies(raw):
        out.add(canon)
    return out


def _build_allowed_technologies(
    plan: NodePlan,
    index: CodeIndex | None,
    mode: SourceMode,
) -> set[str]:
    allowed: set[str] = set()
    sources: list[str] = list(plan.project_technologies) + list(plan.technologies)
    if plan.claim is not None:
        sources.extend(plan.claim.technologies)
        sources.append(plan.claim.quote)
        sources.append(plan.claim.text)
    if plan.finding is not None:
        sources.append(plan.finding.technology)
    for src in sources:
        allowed.update(_expand_canon_tech(src))

    for ev in plan.evidence:
        if ev.snippet:
            for canon, _disp in extract_mentioned_technologies(ev.snippet):
                allowed.add(canon)
        if index is not None:
            for imp in index.imports:
                if imp.file == ev.file and not imp.is_relative:
                    allowed.update(_expand_canon_tech(imp.module))
            for hit in index.capabilities:
                if hit.file == ev.file and hit.tag in _CAP_TAG_TO_CANON:
                    allowed.update(_CAP_TAG_TO_CANON[hit.tag])

    if mode == "github" and index is not None:
        for dep in index.dependencies:
            if dep.section != "scripts":
                allowed.update(_expand_canon_tech(dep.name))
        for imp in index.imports:
            if not imp.is_relative:
                allowed.update(_expand_canon_tech(imp.module))
        for hit in index.capabilities:
            if hit.tag in _CAP_TAG_TO_CANON:
                allowed.update(_CAP_TAG_TO_CANON[hit.tag])

    return allowed


def _build_allowed_identifiers(
    plan: NodePlan,
    index: CodeIndex | None,
    mode: SourceMode,
    project_name: str | None = None,
) -> set[str]:
    allowed: set[str] = set(GENERAL_TECH_ALLOWLIST)
    effective_proj = plan.project_name or project_name
    if effective_proj:
        allowed.add(effective_proj.lower())
        for tok in extract_identifiers(effective_proj):
            allowed.add(tok.lower())
        for part in effective_proj.lower().split():
            allowed.add(part)
    for tech in plan.technologies:
        allowed.add(tech.lower())
        for part in tech.lower().split():
            allowed.add(part)
    if plan.finding is not None:
        allowed.add(plan.finding.technology.lower())

    if mode == "resume_only" or plan.node_type == "claim":
        claim_text = ""
        if plan.claim is not None:
            claim_text = f"{plan.claim.quote} {plan.claim.text}"
        allowed_strict: set[str] = set()
        for tok in extract_identifiers(claim_text):
            allowed_strict.add(tok.lower())
        for tech in plan.technologies + plan.project_technologies:
            allowed_strict.add(tech.lower())
        if effective_proj:
            allowed_strict.add(effective_proj.lower())
            for tok in extract_identifiers(effective_proj):
                allowed_strict.add(tok.lower())
            for part in effective_proj.lower().split():
                allowed_strict.add(part)
        for term in GENERAL_TECH_ALLOWLIST:
            if "/" not in term and not _FILENAME_RE.match(term):
                allowed_strict.add(term)
        return allowed_strict

    for ev in plan.evidence:
        allowed.add(ev.file.lower())
        allowed.add(ev.file.rsplit("/", 1)[-1].lower())
        if ev.symbol:
            allowed.add(ev.symbol.lower())
            for sub in extract_identifiers(ev.symbol):
                allowed.add(sub.lower())
        if ev.route:
            allowed.add(ev.route.lower())
            for sub in extract_identifiers(ev.route):
                allowed.add(sub.lower())
        for mw in ev.route_middleware:
            allowed.add(mw.lower())
        if ev.snippet:
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", ev.snippet):
                allowed.add(tok.lower())

    if index is not None:
        for sym in index.symbols:
            allowed.add(sym.name.lower())
            if "." in sym.name:
                allowed.add(sym.name.rsplit(".", 1)[-1].lower())
        for imp in index.imports:
            if not imp.is_relative:
                allowed.add(imp.module.lower())
        for dep in index.dependencies:
            if dep.section != "scripts":
                allowed.add(dep.name.lower())
        for route in index.routes:
            allowed.add(route.file.lower())
            allowed.add(route.file.rsplit("/", 1)[-1].lower())

    return allowed


def _is_code_path_or_file(token: str) -> bool:
    return "/" in token or bool(_FILENAME_RE.fullmatch(token))


def _is_identifier_allowed(token: str, allowed: set[str], *, forbid_paths: bool) -> bool:
    low = token.lower()
    if forbid_paths and _is_code_path_or_file(token):
        return False
    if low in allowed:
        return True
    if "/" in low and low.rsplit("/", 1)[-1] in allowed:
        return True
    if "." in low:
        head, tail = low.split(".", 1)
        if head in allowed and tail in allowed:
            return True
    return False


def _has_banned_phrase(text: str) -> list[str]:
    low = text.lower()
    return [phrase for phrase in _BANNED_PHRASES if phrase in low]


def _has_forbidden_reference(text: str) -> list[str]:
    low = text.lower()
    hits = [phrase for phrase in _FORBIDDEN_REFERENCE_PHRASES if phrase in low]
    for match in _THIS_IDENT_RE.finditer(text):
        hits.append(match.group(0))
    return hits


def _is_multi_ask(text: str) -> bool:
    if _DOUBLE_INTERROGATIVE_RE.search(text):
        return True
    if _SERIAL_VERB_CLAUSE_RE.search(text):
        return True
    return bool(_SECOND_IMPERATIVE_ASK_RE.search(text))


def _content_token_set(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_SPLIT_RE.split(text.lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def _seed_leaks_signals(seed: str, signals: list[str]) -> int:
    seed_lower = seed.lower()
    seed_tokens = _content_token_set(seed)
    leaks = 0
    for sig in signals:
        sig_lower = sig.lower().strip()
        if not sig_lower:
            continue
        if len(sig_lower) >= 6 and sig_lower in seed_lower:
            leaks += 1
            continue
        sig_toks = _content_token_set(sig)
        if len(sig_toks) >= 2 and len(sig_toks & seed_tokens) / len(sig_toks) >= 0.75:
            leaks += 1
    return leaks


def _validate_tech_premise(
    text: str,
    *,
    allowed_techs: set[str],
    allow_hypothetical: bool,
    violations: list[Violation],
) -> None:
    if not allowed_techs:
        return
    mentioned = extract_mentioned_technologies(text)
    unsupported = [disp for canon, disp in mentioned if canon not in allowed_techs]
    if not unsupported:
        return
    if allow_hypothetical:
        low = text.lower()
        if any(marker in low for marker in _HYPOTHETICAL_MARKERS):
            return
    violations.append(
        Violation(rule="question_unsupported_technology", tokens=tuple(unsupported))
    )


def _validate_question_text(
    text: str,
    *,
    min_words: int,
    max_words: int,
    rule_prefix: str,
    allowed_ids: set[str],
    allowed_techs: set[str],
    allow_hypothetical_tech: bool,
    allow_walkthrough: bool,
    forbid_paths: bool,
    check_limit_premise: bool,
    has_limit_hint: bool,
    violations: list[Violation],
) -> None:
    if text.count("?") != 1:
        violations.append(Violation(rule=f"{rule_prefix}_question_mark_count"))
    wc = _word_count(text)
    if wc < min_words or wc > max_words:
        violations.append(Violation(rule=f"{rule_prefix}_word_count"))
    if _MARKDOWN_RE.search(text):
        violations.append(Violation(rule=f"{rule_prefix}_markdown"))
    if _URL_EMAIL_RE.search(text):
        violations.append(Violation(rule=f"{rule_prefix}_url_or_email"))
    banned = _has_banned_phrase(text)
    if banned:
        violations.append(Violation(rule=f"{rule_prefix}_banned_phrase", tokens=tuple(banned)))
    if not allow_walkthrough and _WALKTHROUGH_PHRASE in text.lower():
        violations.append(Violation(rule=f"{rule_prefix}_forbidden_walkthrough"))
    refs = _has_forbidden_reference(text)
    if refs:
        violations.append(Violation(rule=f"{rule_prefix}_forbidden_reference", tokens=tuple(refs)))
    if _is_multi_ask(text):
        violations.append(Violation(rule=f"{rule_prefix}_multi_ask"))
    if check_limit_premise and not has_limit_hint and _LIMIT_PREMISE_RE.search(text):
        violations.append(Violation(rule="unsupported_behavior_premise"))

    _validate_tech_premise(
        text,
        allowed_techs=allowed_techs,
        allow_hypothetical=allow_hypothetical_tech,
        violations=violations,
    )

    ids = extract_identifiers(text)
    code_ids = [
        tok
        for tok in ids
        if (
            "/" in tok
            or "_" in tok
            or "." in tok
            or bool(_FILENAME_RE.fullmatch(tok))
            or tok.lower() not in GENERAL_TECH_ALLOWLIST
        )
    ]
    if len(code_ids) > MAX_IDENTIFIERS_PER_QUESTION:
        violations.append(
            Violation(rule=f"{rule_prefix}_too_many_identifiers", tokens=tuple(code_ids))
        )
    long_ids = [tok for tok in ids if len(tok) > MAX_IDENTIFIER_CHARS]
    if long_ids:
        violations.append(
            Violation(rule=f"{rule_prefix}_identifier_too_long", tokens=tuple(long_ids))
        )
    unknown = [
        tok
        for tok in ids
        if not _is_identifier_allowed(tok, allowed_ids, forbid_paths=forbid_paths)
    ]
    if unknown:
        violations.append(
            Violation(rule=f"{rule_prefix}_unknown_identifier", tokens=tuple(unknown))
        )


def validate_node_draft(
    raw_draft: NodeDraft,
    plan: NodePlan,
    index: CodeIndex | None,
    mode: SourceMode,
    *,
    project_name: str | None = None,
    avoid_openings: list[str] | None = None,
    min_signals: int = MIN_SIGNALS,
) -> NodeValidationResult:
    """Normalize and validate a NodeDraft against grounding, premise, voice, and safety rules."""
    draft = _normalize_draft(raw_draft)
    violations: list[Violation] = []
    allowed_ids = _build_allowed_identifiers(plan, index, mode, project_name=project_name)
    allowed_techs = _build_allowed_technologies(plan, index, mode)
    forbid_paths = mode == "resume_only" or plan.node_type == "claim"
    is_overview = plan.node_type == "overview"
    has_code_evidence = plan.node_type == "code" and bool(plan.evidence)
    has_limit_hint = False
    if has_code_evidence:
        for ev in plan.evidence:
            hints = extract_behavior_hints(ev.snippet)
            if hints.has_limit_logic:
                has_limit_hint = True
                break
            if ev.symbol and any(
                k in ev.symbol.lower() for k in ("limit", "quota", "ratelimit", "throttle")
            ):
                has_limit_hint = True
                break
            if any(
                "limit" in mw.lower() or "quota" in mw.lower() for mw in ev.route_middleware
            ):
                has_limit_hint = True
                break

    if not draft.concept or len(draft.concept) > MAX_CONCEPT_CHARS:
        violations.append(Violation(rule="concept_length"))
    if _MARKDOWN_RE.search(draft.concept) or _URL_EMAIL_RE.search(draft.concept):
        violations.append(Violation(rule="concept_formatting"))
    if draft.difficulty not in (1, 2, 3):
        violations.append(Violation(rule="difficulty_range"))

    # Filter unknown identifiers / unsupported techs out of signals & wrong answers individually.
    kept_signals: list[str] = []
    signals_removed = 0
    for sig in draft.expected_signals:
        if len(sig) > MAX_SIGNAL_CHARS or _URL_EMAIL_RE.search(sig) or _has_banned_phrase(sig):
            signals_removed += 1
            continue
        ids = extract_identifiers(sig)
        if any(
            not _is_identifier_allowed(tok, allowed_ids, forbid_paths=forbid_paths) for tok in ids
        ):
            signals_removed += 1
            continue
        if allowed_techs and any(
            canon not in allowed_techs for canon, _d in extract_mentioned_technologies(sig)
        ):
            signals_removed += 1
            continue
        kept_signals.append(sig)

    kept_wrongs: list[str] = []
    wrongs_removed = 0
    for wrong in draft.common_wrong_answers:
        if _URL_EMAIL_RE.search(wrong) or _has_banned_phrase(wrong):
            wrongs_removed += 1
            continue
        ids = extract_identifiers(wrong)
        if any(
            not _is_identifier_allowed(tok, allowed_ids, forbid_paths=forbid_paths) for tok in ids
        ):
            wrongs_removed += 1
            continue
        if allowed_techs and any(
            canon not in allowed_techs for canon, _d in extract_mentioned_technologies(wrong)
        ):
            wrongs_removed += 1
            continue
        kept_wrongs.append(wrong)

    draft = draft.model_copy(
        update={"expected_signals": kept_signals, "common_wrong_answers": kept_wrongs}
    )

    effective_min_signals = max(1, min(min_signals, MAX_SIGNALS))
    signals_low = False
    if (
        len(draft.expected_signals) < effective_min_signals
        or len(draft.expected_signals) > MAX_SIGNALS
    ):
        violations.append(Violation(rule="expected_signals_count"))
    elif len(draft.expected_signals) < MIN_SIGNALS:
        signals_low = True
    if (
        len(draft.common_wrong_answers) < MIN_WRONG_ANSWERS
        or len(draft.common_wrong_answers) > MAX_WRONG_ANSWERS
    ):
        violations.append(Violation(rule="common_wrong_answers_count"))

    probe_limits: list[tuple[str, list[str], int, int, bool]] = [
        ("clarify", draft.probes.clarify, 1, 3, False),
        ("edge_case", draft.probes.edge_case, 1, 3, False),
        ("trade_off", draft.probes.trade_off, 1, 2, True),
        ("scale", draft.probes.scale, 1, 2, True),
    ]
    for p_name, p_list, p_min, p_max, allow_hyp in probe_limits:
        if len(p_list) < p_min or len(p_list) > p_max:
            violations.append(Violation(rule=f"probes_{p_name}_count"))
        for probe_text in p_list:
            _validate_question_text(
                probe_text,
                min_words=PROBE_MIN_WORDS,
                max_words=PROBE_MAX_WORDS,
                rule_prefix=f"probe_{p_name}",
                allowed_ids=allowed_ids,
                allowed_techs=allowed_techs,
                allow_hypothetical_tech=allow_hyp,
                allow_walkthrough=False,
                forbid_paths=forbid_paths,
                check_limit_premise=has_code_evidence,
                has_limit_hint=has_limit_hint,
                violations=violations,
            )

    _validate_question_text(
        draft.seed_question,
        min_words=SEED_MIN_WORDS,
        max_words=SEED_MAX_WORDS,
        rule_prefix="seed",
        allowed_ids=allowed_ids,
        allowed_techs=allowed_techs,
        allow_hypothetical_tech=False,
        allow_walkthrough=is_overview,
        forbid_paths=forbid_paths,
        check_limit_premise=has_code_evidence,
        has_limit_hint=has_limit_hint,
        violations=violations,
    )

    if avoid_openings:
        opening = extract_seed_opening(draft.seed_question)
        avoid_norm = {extract_seed_opening(o) for o in avoid_openings if o.strip()}
        if opening and opening in avoid_norm:
            violations.append(Violation(rule="seed_duplicate_opening", tokens=(opening,)))

    if _seed_leaks_signals(draft.seed_question, draft.expected_signals) > 1:
        violations.append(Violation(rule="seed_answer_leak"))

    if plan.node_type == "cross_check" and plan.finding is not None:
        seed_low = draft.seed_question.lower()
        tech = plan.finding.technology
        if tech.lower() not in seed_low:
            violations.append(Violation(rule="cross_check_missing_tech", tokens=(tech,)))
        if not any(h in seed_low for h in _HEDGE_PHRASES):
            violations.append(Violation(rule="cross_check_missing_hedge"))
        seed_words = set(_WORD_SPLIT_RE.split(seed_low))
        bad_words = sorted(seed_words & _ACCUSATION_WORDS)
        if bad_words:
            violations.append(
                Violation(rule="cross_check_accusatory", tokens=tuple(bad_words))
            )

    return NodeValidationResult(
        draft=draft,
        violations=violations,
        signals_removed=signals_removed,
        wrong_answers_removed=wrongs_removed,
        signals_low=signals_low,
    )


def format_violations_for_repair(violations: list[Violation]) -> str:
    """Format violated rule names and offending tokens only (never full text)."""
    parts: list[str] = []
    for v in violations:
        if v.tokens:
            parts.append(f"{v.rule}({','.join(v.tokens)})")
        else:
            parts.append(v.rule)
    return (
        "Your previous draft violated these validation rules: "
        + "; ".join(parts)
        + ". Fix ONLY those issues and return valid JSON matching the exact schema."
    )


def dedupe_nodes_by_seed(nodes: list[QuestionNode]) -> tuple[list[QuestionNode], int]:
    """Drop later nodes whose seed question token Jaccard overlap exceeds 0.6."""
    kept: list[QuestionNode] = []
    kept_token_sets: list[set[str]] = []
    dropped = 0
    for node in nodes:
        toks = _content_token_set(node.seed_question)
        is_dup = False
        if toks:
            for prev_toks in kept_token_sets:
                union = toks | prev_toks
                if union and (len(toks & prev_toks) / len(union)) > DUPLICATE_SEED_JACCARD:
                    is_dup = True
                    break
        if is_dup:
            dropped += 1
            continue
        kept.append(node)
        kept_token_sets.append(toks)
    return kept, dropped
