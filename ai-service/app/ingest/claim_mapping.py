"""Deterministic claim-to-code mapping, technology cross-check, and inventory helpers."""

import math
import re
from collections import Counter, defaultdict
from typing import Literal

from pydantic import BaseModel

from app.ingest.capabilities import CapabilityHit
from app.ingest.code_index import CodeIndex, SymbolEntry

STOPWORDS: frozenset[str] = frozenset(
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
        "using",
        "via",
        "built",
        "build",
        "implemented",
        "implement",
        "created",
        "create",
        "added",
        "add",
        "designed",
        "design",
        "developed",
        "develop",
        "system",
        "feature",
        "service",
        "app",
        "application",
        "is",
        "are",
        "was",
        "were",
        "as",
        "that",
        "this",
        "it",
        "be",
    }
)

SYNONYMS: dict[str, tuple[str, ...]] = {
    "auth": (
        "jwt",
        "login",
        "signin",
        "register",
        "signup",
        "token",
        "session",
        "passport",
        "oauth",
        "bcrypt",
        "authenticate",
        "authenticated",
    ),
    "authentication": (
        "auth",
        "jwt",
        "login",
        "signin",
        "register",
        "signup",
        "token",
        "session",
        "passport",
        "oauth",
        "bcrypt",
        "authenticate",
        "authenticated",
    ),
    "authorization": ("auth", "jwt", "token", "role", "middleware", "passport"),
    "payment": ("stripe", "razorpay", "webhook", "checkout", "hmac"),
    "payments": ("stripe", "razorpay", "webhook", "checkout", "hmac"),
    "billing": ("stripe", "razorpay", "webhook", "checkout"),
    "cache": ("redis", "memo", "ttl"),
    "caching": ("redis", "memo", "ttl"),
    "realtime": ("socket", "socketio", "websocket", "ws"),
    "database": ("mongoose", "mongodb", "sql", "postgres", "mysql", "prisma", "sequelize"),
    "db": ("mongoose", "mongodb", "sql", "postgres", "mysql", "prisma", "sequelize"),
    "upload": ("multer", "s3", "boto3", "formidable"),
    "uploads": ("multer", "s3", "boto3", "formidable"),
    "email": ("nodemailer", "smtp", "smtplib", "sendgrid", "resend"),
    "mail": ("nodemailer", "smtp", "smtplib", "sendgrid", "resend"),
    "queue": ("bull", "bullmq", "celery", "worker"),
    "job": ("bull", "bullmq", "celery", "worker"),
    "jobs": ("bull", "bullmq", "celery", "worker"),
    "api": ("route", "router", "endpoint", "express", "fastapi", "flask"),
    "test": ("jest", "vitest", "pytest", "mocha"),
    "testing": ("jest", "vitest", "pytest", "mocha"),
    "security": ("hmac", "jwt", "bcrypt", "cors", "helmet", "rate_limit"),
    "ai": ("openai", "gemini", "groq", "anthropic", "llm", "gpt", "generate", "content"),
    "trial": ("limit", "quota", "plan", "subscription", "payment", "stripe"),
    "subscription": ("limit", "quota", "plan", "subscription", "payment", "stripe"),
    "plan": ("limit", "quota", "plan", "subscription", "payment", "stripe"),
    "quota": ("limit", "quota", "plan", "subscription"),
    "limit": ("limit", "quota", "plan", "subscription"),
    "usage": ("limit", "quota", "plan", "subscription"),
    "credit": ("limit", "quota", "plan", "subscription"),
    "generation": ("generate", "generation", "generated"),
    "generate": ("generate", "generation", "generated"),
    "generated": ("generate", "generation", "generated"),
}

COMPOSITE_TECH_ALIASES: dict[str, tuple[str, ...]] = {
    "mern": ("mongodb", "express", "react_hooks", "node"),
    "mean": ("mongodb", "express", "angular", "node"),
    "mevn": ("mongodb", "express", "vue", "node"),
}

WEIGHT_PATH = 3
WEIGHT_SYMBOL = 3
WEIGHT_ROUTE = 3
WEIGHT_METHOD = 1
WEIGHT_CAPABILITY = 4
WEIGHT_FILE_CAPABILITY = 1
WEIGHT_IMPORT = 2
WEIGHT_COMMENT = 1
SYNONYM_MULTIPLIER = 0.4
LITERAL_DISTINCT_BONUS = 2.0
ROUTE_HANDLER_BONUS = 3.0
IDF_MIN = 0.5
IDF_MAX = 3.0

_VERB_TO_METHODS: dict[str, tuple[str, ...]] = {
    "post": ("POST",),
    "create": ("POST",),
    "submit": ("POST",),
    "login": ("POST",),
    "signin": ("POST",),
    "register": ("POST",),
    "signup": ("POST",),
    "send": ("POST",),
    "charge": ("POST",),
    "checkout": ("POST",),
    "webhook": ("POST",),
    "pay": ("POST",),
    "payment": ("POST",),
    "payments": ("POST",),
    "get": ("GET",),
    "fetch": ("GET",),
    "list": ("GET",),
    "read": ("GET",),
    "view": ("GET",),
    "retrieve": ("GET",),
    "show": ("GET",),
    "check": ("GET",),
    "put": ("PUT",),
    "update": ("PUT", "PATCH"),
    "edit": ("PUT", "PATCH"),
    "replace": ("PUT",),
    "patch": ("PATCH",),
    "modify": ("PATCH",),
    "delete": ("DELETE",),
    "remove": ("DELETE",),
    "destroy": ("DELETE",),
    "cancel": ("DELETE",),
}

TECH_TO_CAPABILITY: dict[str, str] = {
    "redis": "redis",
    "ioredis": "redis",
    "mongodb": "mongodb",
    "mongo": "mongodb",
    "mongoose": "mongodb",
    "pymongo": "mongodb",
    "postgres": "postgres",
    "postgresql": "postgres",
    "mysql": "mysql",
    "sqlite": "sqlite",
    "sqlite3": "sqlite",
    "prisma": "prisma",
    "sequelize": "sequelize",
    "typeorm": "typeorm",
    "sqlalchemy": "sqlalchemy",
    "jwt": "jwt",
    "json web token": "jwt",
    "jsonwebtoken": "jwt",
    "bcrypt": "bcrypt",
    "bcryptjs": "bcrypt",
    "oauth": "oauth",
    "oauth2": "oauth",
    "passport": "oauth",
    "hmac": "hmac_signature",
    "webhook": "webhook",
    "webhooks": "webhook",
    "stripe": "stripe",
    "razorpay": "razorpay",
    "rate limit": "rate_limit",
    "rate limiting": "rate_limit",
    "cors": "cors",
    "helmet": "helmet",
    "socket.io": "socketio",
    "socketio": "socketio",
    "websocket": "socketio",
    "websockets": "socketio",
    "graphql": "graphql",
    "apollo": "graphql",
    "bull": "queue",
    "bullmq": "queue",
    "celery": "queue",
    "multer": "file_upload",
    "s3": "file_upload",
    "nodemailer": "email",
    "smtp": "email",
    "jest": "tests",
    "vitest": "tests",
    "pytest": "tests",
    "mocha": "tests",
    "docker": "docker",
    "docker compose": "docker",
    "github actions": "ci",
    "ci": "ci",
    "react": "react_hooks",
    "react hooks": "react_hooks",
    "fastapi": "fastapi",
    "flask": "flask",
    "express": "express",
    "express.js": "express",
    "django": "django",
    "pydantic": "pydantic",
    "openai": "llm_api",
    "openai api": "llm_api",
    "gpt": "llm_api",
    "chatgpt": "llm_api",
    "llm": "llm_api",
    "llms": "llm_api",
    "gemini": "llm_api",
    "claude": "llm_api",
    "anthropic": "llm_api",
    "groq": "llm_api",
    "langchain": "llm_api",
    "llamaindex": "llm_api",
    "cohere": "llm_api",
    "together": "llm_api",
    "ollama": "llm_api",
}

GENERIC_PATH_TOKENS: frozenset[str] = frozenset(
    {
        "backend",
        "frontend",
        "server",
        "client",
        "src",
        "app",
        "api",
        "lib",
        "utils",
        "util",
        "helpers",
        "helper",
        "common",
        "shared",
        "index",
        "main",
        "config",
        "routes",
        "route",
        "controllers",
        "controller",
        "models",
        "model",
        "middlewares",
        "middleware",
        "services",
    }
)
GENERIC_FRAMEWORK_TOKENS: frozenset[str] = frozenset(
    {"express", "flask", "fastapi", "django", "react", "node", "cors", "helmet"}
)

NOT_DETECTABLE_KEYWORDS: tuple[str, ...] = (
    "kubernetes",
    "k8s",
    "aws",
    "gcp",
    "azure",
    "kafka",
    "scalable",
    "scalability",
    "microservices",
    "leadership",
    "agile",
    "scrum",
    "team",
    "communication",
    "mentor",
    "performance",
    "latency",
    "%",
)

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")


class Claim(BaseModel):
    """Structured resume claim mapped against the CodeIndex."""

    id: str
    text: str
    technologies: list[str] = []


class CodeMatch(BaseModel):
    """Weighted claim-to-code hit with deterministic tie-breaking."""

    file: str
    symbol: str | None
    route: str | None = None
    start_line: int
    end_line: int
    score: float
    reasons: list[str]


class EvidenceRef(BaseModel):
    """Location reference supporting a cross-check finding."""

    file: str
    line: int
    kind: str


class CrossCheckFinding(BaseModel):
    """Result of cross-checking a claimed technology against code evidence."""

    technology: str
    status: Literal["found", "missing", "not_detectable"]
    evidence: list[EvidenceRef]
    confidence: Literal["high", "medium"]
    note: str


class TechInventory(BaseModel):
    """Sorted dependency names and capability counts extracted from a repo."""

    dependencies: list[str]
    capability_counts: dict[str, int]


def stem_token(token: str) -> str:
    """Apply light deterministic English stemming (plural, -ing, -ed, -tion/-ation)."""
    word = token.lower()
    if len(word) <= 3:
        return word
    if word.endswith("ation") and len(word) > 6:
        return word[:-3]
    if word.endswith("tion") and len(word) > 5:
        return word[:-4]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        return stem
    if word.endswith(("ses", "xes", "zes", "ches", "shes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    if word.endswith(("ate", "ize")) and len(word) > 5:
        return word[:-1]
    return word


_PROTECTED_COMPOUND_RE = re.compile(
    r"\b(mongodb|dynamodb|indexeddb|mariadb|cockroachdb|influxdb|mysql|postgresql|sqlite)\b",
    re.IGNORECASE,
)


def tokenize(text: str) -> set[str]:
    """Split camelCase, snake_case, kebab-case, lowercase, stem, and drop stopwords."""
    protected: dict[str, str] = {}

    def _stash(match: re.Match[str]) -> str:
        key = f"prot{len(protected)}"
        protected[key] = match.group(0).lower()
        return f" {key} "

    safe_text = _PROTECTED_COMPOUND_RE.sub(_stash, text)
    expanded = _CAMEL_BOUNDARY_RE.sub(" ", safe_text)
    tokens: set[str] = set()
    for part in _TOKEN_SPLIT_RE.split(expanded):
        lower = part.lower()
        if lower in protected:
            tokens.add(protected[lower])
            continue
        if lower and len(lower) >= 2 and lower not in STOPWORDS:
            tokens.add(stem_token(lower))
    return tokens


def expand_tokens(tokens: set[str]) -> set[str]:
    """Expand base claim tokens using SYNONYMS (both raw and stemmed keys)."""
    expanded = set(tokens)
    stemmed_synonyms: dict[str, tuple[str, ...]] = {
        stem_token(k): v for k, v in SYNONYMS.items()
    }
    for tok in tokens:
        for syn in SYNONYMS.get(tok, ()):
            expanded.add(stem_token(syn))
            expanded.update(tokenize(syn))
        for syn in stemmed_synonyms.get(stem_token(tok), ()):
            expanded.add(stem_token(syn))
            expanded.update(tokenize(syn))
    return expanded


def _tag_matches_claim(
    tag: str,
    claimed_caps: set[str],
    query_tokens: set[str],
) -> bool:
    return tag in claimed_caps or bool(tokenize(tag) & query_tokens) or tag in query_tokens


def _claim_methods(claim: Claim) -> set[str]:
    methods: set[str] = set()
    raw_words = _TOKEN_SPLIT_RE.split(claim.text.lower())
    for word in raw_words:
        if word in _VERB_TO_METHODS:
            methods.update(_VERB_TO_METHODS[word])
    return methods


def _strip_ext(file_path: str) -> str:
    base, dot, ext = file_path.rpartition(".")
    if dot and "/" not in ext and len(ext) <= 4:
        return base
    return file_path


def _symbol_match_name(symbol_name: str) -> str:
    """Strip synthetic '@file:line' suffix from <callback:CALLEE@file:line> names."""
    if symbol_name.startswith("<callback:") and "@" in symbol_name:
        return symbol_name.split("@", 1)[0].removeprefix("<callback:")
    return symbol_name


def _compute_idf_weights(index: CodeIndex) -> dict[str, float]:
    """Compute capped IDF weights over symbols + routes (rare tokens higher, common lower)."""
    doc_freq: Counter[str] = Counter()
    total_docs = 0
    for sym in index.symbols:
        total_docs += 1
        doc_tokens = tokenize(_strip_ext(sym.file)) | tokenize(_symbol_match_name(sym.name))
        for tok in doc_tokens:
            doc_freq[tok] += 1
    for route in index.routes:
        if route.method.upper() == "USE" and route.resolved:
            continue
        total_docs += 1
        doc_tokens = tokenize(_strip_ext(route.file)) | tokenize(route.full_path or route.path)
        for tok in doc_tokens:
            doc_freq[tok] += 1
    denom = max(1, total_docs)
    return {
        tok: min(IDF_MAX, max(IDF_MIN, math.log((denom + 1) / (df + 1)) + 1.0))
        for tok, df in doc_freq.items()
    }


def _weighted_token_score(
    matched_tokens: set[str],
    literal_tokens: set[str],
    idf_map: dict[str, float],
    field_weight: float,
) -> float:
    total = 0.0
    for tok in matched_tokens:
        mult = 1.0 if tok in literal_tokens else SYNONYM_MULTIPLIER
        total += mult * idf_map.get(tok, IDF_MAX) * field_weight
    return total


def map_claim_to_code(
    claim: Claim,
    index: CodeIndex,
    top_k: int = 5,
) -> list[CodeMatch]:
    """Deterministically rank symbols, routes, and files using literal/synonym + IDF scoring."""
    literal_tokens = tokenize(claim.text)
    for tech in claim.technologies:
        literal_tokens.update(tokenize(tech))
    query_tokens = expand_tokens(literal_tokens)
    if not query_tokens:
        return []

    idf_map = _compute_idf_weights(index)
    implied_methods = _claim_methods(claim)
    claimed_caps = {
        TECH_TO_CAPABILITY[t.strip().lower()]
        for t in claim.technologies
        if t.strip().lower() in TECH_TO_CAPABILITY
    }

    # Entry-point bonus for symbols registered as resolved route handlers.
    route_handler_keys: set[tuple[str, str]] = set()
    for route in index.routes:
        for rh in route.resolved_handlers:
            if rh.role == "handler" and rh.resolved and rh.file and rh.symbol:
                route_handler_keys.add((rh.file, rh.symbol))

    symbols_by_file: dict[str, list[SymbolEntry]] = defaultdict(list)
    for sym in index.symbols:
        symbols_by_file[sym.file].append(sym)

    # Attribute each code-level capability hit (call/import) to the narrowest enclosing symbol.
    body_hits_by_symbol: dict[tuple[str, str, int, int], list[CapabilityHit]] = defaultdict(list)
    file_tags_with_body_hit: dict[str, set[str]] = defaultdict(set)
    file_cap_hits: dict[str, list[CapabilityHit]] = defaultdict(list)

    for hit in index.capabilities:
        tag = hit.tag.lower()
        if not _tag_matches_claim(tag, claimed_caps, query_tokens):
            continue
        file_cap_hits[hit.file].append(hit)
        if hit.evidence_kind in ("call", "import"):
            enclosing = [
                sym
                for sym in symbols_by_file.get(hit.file, ())
                if sym.start_line <= hit.line <= sym.end_line
            ]
            if enclosing:
                min_span = min(s.end_line - s.start_line for s in enclosing)
                for sym in enclosing:
                    if sym.end_line - sym.start_line == min_span:
                        key = (sym.file, sym.name, sym.start_line, sym.end_line)
                        body_hits_by_symbol[key].append(hit)
                        file_tags_with_body_hit[hit.file].add(tag)

    imports_by_file: dict[str, set[str]] = defaultdict(set)
    for imp in index.imports:
        if not imp.is_relative:
            imports_by_file[imp.file].update(tokenize(imp.module))

    matches: list[CodeMatch] = []
    seen_files_with_match: set[str] = set()

    for sym in index.symbols:
        score = 0.0
        reasons: list[str] = []
        distinct_literal_hits: set[str] = set()

        path_hits = tokenize(_strip_ext(sym.file)) & query_tokens
        if path_hits:
            score += _weighted_token_score(path_hits, literal_tokens, idf_map, WEIGHT_PATH)
            distinct_literal_hits.update(path_hits & literal_tokens)
            reasons.append(f"path:{','.join(sorted(path_hits))}")

        sym_hits = tokenize(_symbol_match_name(sym.name)) & query_tokens
        if sym_hits:
            score += _weighted_token_score(sym_hits, literal_tokens, idf_map, WEIGHT_SYMBOL)
            distinct_literal_hits.update(sym_hits & literal_tokens)
            reasons.append(f"symbol:{','.join(sorted(sym_hits))}")

        sym_key = (sym.file, sym.name, sym.start_line, sym.end_line)
        sym_body_hits = body_hits_by_symbol.get(sym_key, [])
        body_tags = sorted({h.tag.lower() for h in sym_body_hits})
        if body_tags:
            score += len(body_tags) * WEIGHT_CAPABILITY
            for btag in body_tags:
                distinct_literal_hits.update(tokenize(btag) & literal_tokens)
            reasons.append(f"capability:{','.join(body_tags)}")
            ev_lines = sorted({f"{h.file}:{h.line}" for h in sym_body_hits})
            reasons.append(f"evidence_lines:{','.join(ev_lines)}")

        # File-level capability hits that are NOT already owned by another symbol's body.
        unowned_file_tags = sorted(
            {
                h.tag.lower()
                for h in file_cap_hits.get(sym.file, ())
                if h.tag.lower() not in body_tags
                and h.tag.lower() not in file_tags_with_body_hit.get(sym.file, set())
            }
        )
        if unowned_file_tags:
            score += WEIGHT_FILE_CAPABILITY
            reasons.append(f"file_capability:{','.join(unowned_file_tags)}")

        imp_hits = imports_by_file.get(sym.file, set()) & query_tokens
        if imp_hits and not (not body_tags and file_tags_with_body_hit.get(sym.file)):
            score += _weighted_token_score(imp_hits, literal_tokens, idf_map, WEIGHT_IMPORT)
            reasons.append(f"import:{','.join(sorted(imp_hits))}")

        if sym.comment:
            cmt_hits = tokenize(sym.comment) & query_tokens
            if cmt_hits:
                score += _weighted_token_score(cmt_hits, literal_tokens, idf_map, WEIGHT_COMMENT)
                distinct_literal_hits.update(cmt_hits & literal_tokens)
                reasons.append(f"comment:{','.join(sorted(cmt_hits))}")

        if distinct_literal_hits:
            score += len(distinct_literal_hits) * LITERAL_DISTINCT_BONUS
            reasons.append(f"literal:{','.join(sorted(distinct_literal_hits))}")

        if score > 0 and (sym.file, sym.name) in route_handler_keys:
            score += ROUTE_HANDLER_BONUS
            reasons.append("route_handler")

        # Prevent unrelated symbols/callbacks (e.g. cron.schedule in backend/server.js) from
        # matching solely via generic directory tokens ("backend/") or ubiquitous framework
        # imports/capabilities ("express").
        non_generic_imp = imp_hits - GENERIC_FRAMEWORK_TOKENS
        non_generic_unowned_cap = [
            t for t in unowned_file_tags if t not in GENERIC_FRAMEWORK_TOKENS
        ]
        only_generic_file_signal = (
            not sym_hits
            and not body_tags
            and not non_generic_unowned_cap
            and not non_generic_imp
            and not (sym.comment and (tokenize(sym.comment) & query_tokens))
            and (not path_hits or path_hits.issubset(GENERIC_PATH_TOKENS))
        )
        if only_generic_file_signal:
            continue

        if score > 0:
            seen_files_with_match.add(sym.file)
            matches.append(
                CodeMatch(
                    file=sym.file,
                    symbol=sym.name,
                    start_line=sym.start_line,
                    end_line=sym.end_line,
                    score=round(score, 2),
                    reasons=reasons,
                )
            )

    # Score routes as first-class claim-match targets.
    for route in index.routes:
        if route.method.upper() == "USE" and route.resolved:
            continue
        full_path = route.full_path or route.path
        route_hits = tokenize(full_path) & query_tokens
        if not route_hits:
            continue
        score = _weighted_token_score(route_hits, literal_tokens, idf_map, WEIGHT_ROUTE)
        lit_hits = sorted(route_hits & literal_tokens)
        reasons = [f"route:{','.join(sorted(route_hits))}"]
        if lit_hits:
            score += len(lit_hits) * LITERAL_DISTINCT_BONUS
            reasons.append(f"literal:{','.join(lit_hits)}")
        if route.method.upper() in implied_methods:
            score += WEIGHT_METHOD
            reasons.append(f"method:{route.method.upper()}")
        handler: str | None = None
        if route.handlers and route.handlers[-1] != "<inline>":
            handler = route.handlers[-1]
        seen_files_with_match.add(route.file)
        matches.append(
            CodeMatch(
                file=route.file,
                symbol=handler,
                route=f"{route.method.upper()} {full_path}",
                start_line=route.line,
                end_line=route.line,
                score=round(score, 2),
                reasons=reasons,
            )
        )

    # Emit file-level matches for files with hits that produced neither symbol nor route matches.
    candidate_files = set(file_cap_hits) | set(imports_by_file)
    for file_path in sorted(candidate_files):
        if file_path in seen_files_with_match:
            continue
        score = 0.0
        reasons = []
        path_hits = tokenize(_strip_ext(file_path)) & query_tokens
        if path_hits:
            score += _weighted_token_score(path_hits, literal_tokens, idf_map, WEIGHT_PATH)
            reasons.append(f"path:{','.join(sorted(path_hits))}")
        cap_hits_for_file = file_cap_hits.get(file_path, [])
        if cap_hits_for_file:
            tags = sorted({h.tag.lower() for h in cap_hits_for_file})
            score += len(tags) * WEIGHT_FILE_CAPABILITY
            reasons.append(f"file_capability:{','.join(tags)}")
            ev_lines = sorted({f"{h.file}:{h.line}" for h in cap_hits_for_file})
            reasons.append(f"evidence_lines:{','.join(ev_lines)}")
        imp_hits = imports_by_file.get(file_path, set()) & query_tokens
        if imp_hits:
            score += _weighted_token_score(imp_hits, literal_tokens, idf_map, WEIGHT_IMPORT)
            reasons.append(f"import:{','.join(sorted(imp_hits))}")
        if score > 0:
            matches.append(
                CodeMatch(
                    file=file_path,
                    symbol=None,
                    start_line=1,
                    end_line=1,
                    score=round(score, 2),
                    reasons=reasons,
                )
            )

    matches.sort(
        key=lambda m: (
            -m.score,
            m.file,
            m.start_line,
            m.symbol or "",
            m.route or "",
        )
    )
    return matches[:top_k]


def crosscheck(
    technologies: list[str],
    index: CodeIndex,
) -> list[CrossCheckFinding]:
    """Cross-check claimed technologies against detected capabilities and manifests."""
    hits_by_tag: dict[str, list[EvidenceRef]] = defaultdict(list)
    for hit in index.capabilities:
        hits_by_tag[hit.tag].append(
            EvidenceRef(file=hit.file, line=hit.line, kind=hit.evidence_kind)
        )

    has_manifest = index.stats.manifest_count > 0
    is_tiny = index.stats.files_indexed < 3
    dep_by_name: dict[str, list[EvidenceRef]] = defaultdict(list)
    for dep in index.dependencies:
        if dep.section != "scripts":
            dep_by_name[dep.name.lower()].append(
                EvidenceRef(file=dep.manifest_file, line=1, kind="package")
            )

    findings: list[CrossCheckFinding] = []
    for tech in technologies:
        norm = tech.strip().lower()
        if not norm:
            continue

        composite = COMPOSITE_TECH_ALIASES.get(norm)
        if composite is not None:
            found_comps: list[str] = []
            comp_evidence: list[EvidenceRef] = []
            seen_ev: set[tuple[str, int, str]] = set()
            for comp in composite:
                c_ev = list(hits_by_tag.get(comp, ()))
                if not c_ev:
                    if comp == "node" and (
                        "express" in hits_by_tag or "mongodb" in hits_by_tag
                    ):
                        c_ev = list(hits_by_tag.get("express", ()))[:1] or list(
                            dep_by_name.get("node", ())
                        )
                    elif comp == "angular":
                        c_ev = list(dep_by_name.get("@angular/core", ())) + list(
                            dep_by_name.get("angular", ())
                        )
                    elif comp == "vue":
                        c_ev = list(dep_by_name.get("vue", ()))
                if c_ev:
                    found_comps.append(comp)
                    for ref in c_ev:
                        key = (ref.file, ref.line, ref.kind)
                        if key not in seen_ev:
                            seen_ev.add(key)
                            comp_evidence.append(ref)
            if len(found_comps) >= 2:
                findings.append(
                    CrossCheckFinding(
                        technology=tech,
                        status="found",
                        evidence=comp_evidence,
                        confidence="high",
                        note=f"Composite '{norm}' matched components: {', '.join(found_comps)}.",
                    )
                )
            else:
                findings.append(
                    CrossCheckFinding(
                        technology=tech,
                        status="missing",
                        evidence=[],
                        confidence="medium",
                        note=(
                            f"Composite '{norm}' found fewer than 2 components "
                            f"({', '.join(found_comps) or 'none'})."
                        ),
                    )
                )
            continue

        cap_tag = TECH_TO_CAPABILITY.get(norm)
        if cap_tag is None or any(kw in norm for kw in NOT_DETECTABLE_KEYWORDS):
            findings.append(
                CrossCheckFinding(
                    technology=tech,
                    status="not_detectable",
                    evidence=[],
                    confidence="medium",
                    note="Not statically detectable by v1 code index; never flagged as missing.",
                )
            )
            continue

        evidence = hits_by_tag.get(cap_tag, [])
        if evidence:
            findings.append(
                CrossCheckFinding(
                    technology=tech,
                    status="found",
                    evidence=evidence,
                    confidence="high",
                    note=f"Matched capability tag '{cap_tag}'.",
                )
            )
        else:
            confidence: Literal["high", "medium"] = (
                "high" if has_manifest and not is_tiny else "medium"
            )
            note = (
                f"No '{cap_tag}' evidence found in manifests, imports, calls, or infra files."
                if confidence == "high"
                else (
                    f"No '{cap_tag}' evidence found, but repo lacks a dependency manifest "
                    "or is very small."
                )
            )
            findings.append(
                CrossCheckFinding(
                    technology=tech,
                    status="missing",
                    evidence=[],
                    confidence=confidence,
                    note=note,
                )
            )
    return findings


def tech_inventory(index: CodeIndex) -> TechInventory:
    """Return sorted dependency names (excluding scripts) and capability tag counts."""
    deps = sorted(
        {dep.name for dep in index.dependencies if dep.section != "scripts"},
        key=str.lower,
    )
    cap_counts = Counter(hit.tag for hit in index.capabilities)
    return TechInventory(
        dependencies=deps,
        capability_counts=dict(sorted(cap_counts.items())),
    )
