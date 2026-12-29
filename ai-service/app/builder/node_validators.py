"""Pure grounding, structure, safety, leak, wording, and deduplication validators for nodes."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.builder.claims import normalize_llm_text
from app.builder.planning import NodePlan
from app.builder.schemas import NodeDraft, Probes, QuestionNode, SourceMode
from app.ingest.code_index import CodeIndex
from app.voice.stt_vocab import BASE_TECH_TERMS

MAX_CONCEPT_CHARS = 120
MIN_SIGNALS = 3
MAX_SIGNALS = 6
MAX_SIGNAL_CHARS = 60
MIN_WRONG_ANSWERS = 1
MAX_WRONG_ANSWERS = 3
SEED_MIN_WORDS = 12
SEED_MAX_WORDS = 28
PROBE_MIN_WORDS = 8
PROBE_MAX_WORDS = 24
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


@dataclass(frozen=True)
class Violation:
    """Rule name plus offending identifier tokens only (never full question/resume text)."""

    rule: str
    tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class NodeValidationResult:
    """Normalized draft plus violations and dropped signal/wrong-answer counts."""

    draft: NodeDraft
    violations: list[Violation]
    signals_removed: int = 0
    wrong_answers_removed: int = 0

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
        # Skip sentence-punctuation decimals or abbreviations like e.g. / i.e.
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


def _build_allowed_identifiers(
    plan: NodePlan,
    index: CodeIndex | None,
    mode: SourceMode,
    project_name: str | None = None,
) -> set[str]:
    allowed: set[str] = set(GENERAL_TECH_ALLOWLIST)
    if project_name:
        allowed.add(project_name.lower())
        for tok in extract_identifiers(project_name):
            allowed.add(tok.lower())
        for part in project_name.lower().split():
            allowed.add(part)
    for tech in plan.technologies:
        allowed.add(tech.lower())
        for part in tech.lower().split():
            allowed.add(part)
    if plan.finding is not None:
        allowed.add(plan.finding.technology.lower())

    if mode == "resume_only" or plan.node_type == "claim":
        # Strict: claim/resume-only nodes only permit tokens present in claim quote/text.
        claim_text = ""
        if plan.claim is not None:
            claim_text = f"{plan.claim.quote} {plan.claim.text}"
        allowed_strict: set[str] = set()
        for tok in extract_identifiers(claim_text):
            allowed_strict.add(tok.lower())
        for tech in plan.technologies:
            allowed_strict.add(tech.lower())
        if project_name:
            allowed_strict.add(project_name.lower())
            for tok in extract_identifiers(project_name):
                allowed_strict.add(tok.lower())
            for part in project_name.lower().split():
                allowed_strict.add(part)
        # Keep non-code general acronyms/names like MongoDB/JWT/Redis from failing.
        for term in GENERAL_TECH_ALLOWLIST:
            if "/" not in term and not _FILENAME_RE.match(term):
                allowed_strict.add(term)
        return allowed_strict

    # GitHub mode code/overview/discovery nodes: evidence + index + general terms.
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
    # Check basename for paths like backend/routes/users.js -> users.js
    if "/" in low and low.rsplit("/", 1)[-1] in allowed:
        return True
    # Check object prefix for dotted identifiers like express.json -> express + json
    if "." in low:
        head, tail = low.split(".", 1)
        if head in allowed and tail in allowed:
            return True
    return False


def _has_banned_phrase(text: str) -> list[str]:
    low = text.lower()
    hits: list[str] = []
    for phrase in _BANNED_PHRASES:
        if phrase in low:
            hits.append(phrase)
    return hits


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


def _validate_question_text(
    text: str,
    *,
    min_words: int,
    max_words: int,
    rule_prefix: str,
    allowed_ids: set[str],
    forbid_paths: bool,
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

    ids = extract_identifiers(text)
    # Count only code-like identifiers (not plain general tech words like "MongoDB" or "JWT").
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
) -> NodeValidationResult:
    """Normalize and validate a NodeDraft against grounding, wording, safety, and limits."""
    draft = _normalize_draft(raw_draft)
    violations: list[Violation] = []
    allowed_ids = _build_allowed_identifiers(plan, index, mode, project_name=project_name)
    forbid_paths = mode == "resume_only" or plan.node_type == "claim"

    if not draft.concept or len(draft.concept) > MAX_CONCEPT_CHARS:
        violations.append(Violation(rule="concept_length"))
    if _MARKDOWN_RE.search(draft.concept) or _URL_EMAIL_RE.search(draft.concept):
        violations.append(Violation(rule="concept_formatting"))
    if draft.difficulty not in (1, 2, 3):
        violations.append(Violation(rule="difficulty_range"))

    # Filter unknown identifiers out of expected_signals / common_wrong_answers individually.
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
        kept_wrongs.append(wrong)

    draft = draft.model_copy(
        update={"expected_signals": kept_signals, "common_wrong_answers": kept_wrongs}
    )

    if len(draft.expected_signals) < MIN_SIGNALS or len(draft.expected_signals) > MAX_SIGNALS:
        violations.append(Violation(rule="expected_signals_count"))
    if (
        len(draft.common_wrong_answers) < MIN_WRONG_ANSWERS
        or len(draft.common_wrong_answers) > MAX_WRONG_ANSWERS
    ):
        violations.append(Violation(rule="common_wrong_answers_count"))

    probe_limits: list[tuple[str, list[str], int, int]] = [
        ("clarify", draft.probes.clarify, 1, 3),
        ("edge_case", draft.probes.edge_case, 1, 3),
        ("trade_off", draft.probes.trade_off, 1, 2),
        ("scale", draft.probes.scale, 1, 2),
    ]
    for p_name, p_list, p_min, p_max in probe_limits:
        if len(p_list) < p_min or len(p_list) > p_max:
            violations.append(Violation(rule=f"probes_{p_name}_count"))
        for probe_text in p_list:
            _validate_question_text(
                probe_text,
                min_words=PROBE_MIN_WORDS,
                max_words=PROBE_MAX_WORDS,
                rule_prefix=f"probe_{p_name}",
                allowed_ids=allowed_ids,
                forbid_paths=forbid_paths,
                violations=violations,
            )

    _validate_question_text(
        draft.seed_question,
        min_words=SEED_MIN_WORDS,
        max_words=SEED_MAX_WORDS,
        rule_prefix="seed",
        allowed_ids=allowed_ids,
        forbid_paths=forbid_paths,
        violations=violations,
    )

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
    )


def format_violations_for_repair(violations: list[Violation]) -> str:
    """Format violated rule names and offending identifiers only (never full text)."""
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
