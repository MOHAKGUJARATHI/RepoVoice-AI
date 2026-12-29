"""Table-driven capability detection over parsed dependencies, imports, calls, and files."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

EvidenceKind = Literal["package", "import", "call", "file"]


class CapabilityHit(BaseModel):
    """Single detected capability with its exact source location and evidence kind."""

    tag: str
    file: str
    line: int
    evidence_kind: EvidenceKind


@dataclass(frozen=True)
class CallSite:
    """Identifier called in source code (name + file + 1-indexed line only)."""

    name: str
    file: str
    line: int


@dataclass(frozen=True)
class ManifestDep:
    """Dependency name parsed from a manifest file."""

    name: str
    file: str
    line: int = 1


@dataclass(frozen=True)
class ImportRef:
    """External import reference extracted from AST."""

    module: str
    file: str
    line: int
    is_relative: bool = False


@dataclass(frozen=True)
class CapabilityRule:
    """Declarative rule mapping packages, imports, calls, or file types to a tag."""

    tag: str
    packages: frozenset[str] = frozenset()
    imports: frozenset[str] = frozenset()
    calls: frozenset[str] = frozenset()
    file_languages: frozenset[str] = frozenset()


CAPABILITY_RULES: tuple[CapabilityRule, ...] = (
    CapabilityRule(
        tag="redis",
        packages=frozenset({"redis", "ioredis", "@upstash/redis", "aioredis", "redis-py"}),
        imports=frozenset({"redis", "ioredis", "@upstash/redis", "aioredis"}),
        calls=frozenset({"createclient", "redis"}),
    ),
    CapabilityRule(
        tag="mongodb",
        packages=frozenset({"mongodb", "mongoose", "pymongo", "motor"}),
        imports=frozenset({"mongodb", "mongoose", "pymongo", "motor"}),
        calls=frozenset({"mongoclient", "mongoose.connect"}),
    ),
    CapabilityRule(
        tag="postgres",
        packages=frozenset({"pg", "postgres", "psycopg", "psycopg2", "psycopg2-binary", "asyncpg"}),
        imports=frozenset({"pg", "postgres", "psycopg", "psycopg2", "asyncpg"}),
    ),
    CapabilityRule(
        tag="mysql",
        packages=frozenset({"mysql", "mysql2", "pymysql", "aiomysql"}),
        imports=frozenset({"mysql", "mysql2", "pymysql", "aiomysql"}),
    ),
    CapabilityRule(
        tag="sqlite",
        packages=frozenset({"sqlite3", "better-sqlite3", "aiosqlite"}),
        imports=frozenset({"sqlite3", "better-sqlite3", "aiosqlite"}),
    ),
    CapabilityRule(
        tag="prisma",
        packages=frozenset({"@prisma/client", "prisma"}),
        imports=frozenset({"@prisma/client", "prisma"}),
        calls=frozenset({"prismaclient"}),
    ),
    CapabilityRule(
        tag="sequelize",
        packages=frozenset({"sequelize"}),
        imports=frozenset({"sequelize"}),
        calls=frozenset({"sequelize"}),
    ),
    CapabilityRule(
        tag="typeorm",
        packages=frozenset({"typeorm"}),
        imports=frozenset({"typeorm"}),
        calls=frozenset({"getrepository", "datasource"}),
    ),
    CapabilityRule(
        tag="sqlalchemy",
        packages=frozenset({"sqlalchemy"}),
        imports=frozenset({"sqlalchemy"}),
        calls=frozenset({"create_engine"}),
    ),
    CapabilityRule(
        tag="jwt",
        packages=frozenset({"jsonwebtoken", "jose", "pyjwt", "python-jose", "jwt"}),
        imports=frozenset({"jsonwebtoken", "jose", "jwt"}),
        calls=frozenset(
            {
                "jwt.sign",
                "jwt.verify",
                "jwt.encode",
                "jwt.decode",
                "jsonwebtoken.sign",
                "jsonwebtoken.verify",
                "jsonwebtoken.decode",
            }
        ),
    ),
    CapabilityRule(
        tag="bcrypt",
        packages=frozenset({"bcrypt", "bcryptjs", "passlib"}),
        imports=frozenset({"bcrypt", "bcryptjs", "passlib"}),
        calls=frozenset(
            {
                "bcrypt.hash",
                "bcrypt.compare",
                "bcrypt.gensalt",
                "bcryptjs.hash",
                "bcryptjs.compare",
                "bcryptjs.gensalt",
                "hashpw",
                "checkpw",
            }
        ),
    ),
    CapabilityRule(
        tag="oauth",
        packages=frozenset(
            {
                "passport",
                "passport-google-oauth20",
                "passport-github2",
                "passport-jwt",
                "passport-local",
                "next-auth",
                "authlib",
                "oauthlib",
            }
        ),
        imports=frozenset({"passport", "next-auth", "authlib", "oauthlib"}),
    ),
    CapabilityRule(
        tag="hmac_signature",
        imports=frozenset({"hmac"}),
        calls=frozenset(
            {
                "createhmac",
                "crypto.createhmac",
                "timingsafeequal",
                "crypto.timingsafeequal",
                "hmac.new",
                "hmac.compare_digest",
                "compare_digest",
            }
        ),
    ),
    CapabilityRule(
        tag="webhook",
        packages=frozenset({"svix"}),
        imports=frozenset({"svix"}),
        calls=frozenset({"constructevent", "stripe.webhooks.constructevent"}),
    ),
    CapabilityRule(
        tag="stripe",
        packages=frozenset({"stripe", "@stripe/stripe-js", "@stripe/react-stripe-js"}),
        imports=frozenset({"stripe", "@stripe/stripe-js", "@stripe/react-stripe-js"}),
        calls=frozenset({"stripe", "stripe.webhooks.constructevent"}),
    ),
    CapabilityRule(
        tag="razorpay",
        packages=frozenset({"razorpay"}),
        imports=frozenset({"razorpay"}),
        calls=frozenset({"razorpay"}),
    ),
    CapabilityRule(
        tag="rate_limit",
        packages=frozenset(
            {
                "express-rate-limit",
                "rate-limiter-flexible",
                "slowapi",
                "flask-limiter",
                "ratelimit",
            }
        ),
        imports=frozenset(
            {"express-rate-limit", "rate-limiter-flexible", "slowapi", "flask_limiter"}
        ),
        calls=frozenset({"ratelimit", "limiter"}),
    ),
    CapabilityRule(
        tag="cors",
        packages=frozenset({"cors", "flask-cors"}),
        imports=frozenset({"cors", "flask_cors", "fastapi.middleware.cors"}),
        calls=frozenset({"cors", "corsmiddleware"}),
    ),
    CapabilityRule(
        tag="helmet",
        packages=frozenset({"helmet"}),
        imports=frozenset({"helmet"}),
        calls=frozenset({"helmet"}),
    ),
    CapabilityRule(
        tag="socketio",
        packages=frozenset(
            {"socket.io", "socket.io-client", "ws", "websockets", "python-socketio"}
        ),
        imports=frozenset(
            {"socket.io", "socket.io-client", "ws", "websockets", "socketio"}
        ),
    ),
    CapabilityRule(
        tag="graphql",
        packages=frozenset(
            {"graphql", "apollo-server", "@apollo/server", "graphene", "strawberry-graphql"}
        ),
        imports=frozenset(
            {"graphql", "apollo-server", "@apollo/server", "graphene", "strawberry"}
        ),
    ),
    CapabilityRule(
        tag="queue",
        packages=frozenset({"bull", "bullmq", "celery", "node-cron", "cron"}),
        imports=frozenset({"bull", "bullmq", "celery", "node-cron", "cron"}),
        calls=frozenset({"cron.schedule"}),
    ),
    CapabilityRule(
        tag="file_upload",
        packages=frozenset({"multer", "formidable", "boto3"}),
        imports=frozenset({"multer", "formidable", "boto3"}),
        calls=frozenset({"multer", "upload_file", "put_object"}),
    ),
    CapabilityRule(
        tag="email",
        packages=frozenset({"nodemailer", "@sendgrid/mail", "sendgrid", "resend"}),
        imports=frozenset({"nodemailer", "@sendgrid/mail", "sendgrid", "resend", "smtplib"}),
    ),
    CapabilityRule(
        tag="tests",
        packages=frozenset({"jest", "vitest", "pytest", "mocha"}),
        imports=frozenset({"jest", "vitest", "pytest", "mocha"}),
    ),
    CapabilityRule(
        tag="docker",
        file_languages=frozenset({"docker"}),
    ),
    CapabilityRule(
        tag="ci",
        file_languages=frozenset({"ci"}),
    ),
    CapabilityRule(
        tag="react_hooks",
        calls=frozenset({"useeffect", "usestate"}),
    ),
    CapabilityRule(
        tag="fastapi",
        packages=frozenset({"fastapi"}),
        imports=frozenset({"fastapi"}),
        calls=frozenset({"fastapi"}),
    ),
    CapabilityRule(
        tag="flask",
        packages=frozenset({"flask"}),
        imports=frozenset({"flask"}),
        calls=frozenset({"flask"}),
    ),
    CapabilityRule(
        tag="express",
        packages=frozenset({"express"}),
        imports=frozenset({"express"}),
        calls=frozenset(
            {
                "express",
                "express.json",
                "express.urlencoded",
                "express.raw",
                "express.router",
            }
        ),
    ),
    CapabilityRule(
        tag="django",
        packages=frozenset({"django"}),
        imports=frozenset({"django"}),
    ),
    CapabilityRule(
        tag="pydantic",
        packages=frozenset({"pydantic"}),
        imports=frozenset({"pydantic"}),
    ),
    CapabilityRule(
        tag="llm_api",
        packages=frozenset(
            {
                "openai",
                "@anthropic-ai/sdk",
                "anthropic",
                "groq-sdk",
                "@google/generative-ai",
                "google-generativeai",
                "langchain",
                "llamaindex",
                "cohere",
                "together",
                "ollama",
            }
        ),
        imports=frozenset(
            {
                "openai",
                "@anthropic-ai/sdk",
                "anthropic",
                "groq-sdk",
                "groq",
                "@google/generative-ai",
                "google.generativeai",
                "google-generativeai",
                "langchain",
                "llamaindex",
                "llama_index",
                "cohere",
                "together",
                "ollama",
            }
        ),
        calls=frozenset(
            {
                "openai",
                "anthropic",
                "groq",
                "googlegenerativeai",
                "cohereclient",
                "openai.chat.completions.create",
                "chat.completions.create",
                "responses.create",
                "messages.create",
                "generatetext",
                "generatecontent",
            }
        ),
    ),
)


def _base_import_matches(module_name: str, targets: frozenset[str]) -> bool:
    norm = module_name.lower()
    if norm in targets:
        return True
    if norm.startswith("@"):
        parts = norm.split("/")
        scoped = "/".join(parts[:2])
        return scoped in targets
    # Preserve two-part dotted Python packages such as google.generativeai before root fallback.
    dotted_two = ".".join(norm.split(".")[:2])
    if dotted_two in targets:
        return True
    root = norm.split("/", 1)[0].split(".", 1)[0]
    return root in targets


def detect_capabilities(
    *,
    dependencies: Sequence[ManifestDep],
    imports: Sequence[ImportRef],
    calls: Sequence[CallSite],
    file_languages: Sequence[tuple[str, str]],
    rules: Sequence[CapabilityRule] = CAPABILITY_RULES,
) -> list[CapabilityHit]:
    """Detect repository capabilities deterministically using declarative rules."""
    hits: list[CapabilityHit] = []
    seen: set[tuple[str, str, int, EvidenceKind]] = set()

    def _add(tag: str, file: str, line: int, kind: EvidenceKind) -> None:
        key = (tag, file, line, kind)
        if key not in seen:
            seen.add(key)
            hits.append(CapabilityHit(tag=tag, file=file, line=line, evidence_kind=kind))

    for rule in rules:
        if rule.file_languages:
            for file_path, lang in file_languages:
                if lang in rule.file_languages:
                    _add(rule.tag, file_path, 1, "file")

        if rule.packages:
            for dep in dependencies:
                if dep.name.lower() in rule.packages:
                    _add(rule.tag, dep.file, dep.line, "package")

        if rule.imports:
            for imp in imports:
                if not imp.is_relative and _base_import_matches(imp.module, rule.imports):
                    _add(rule.tag, imp.file, imp.line, "import")

        if rule.calls:
            for call in calls:
                lower_call = call.name.lower()
                short_name = lower_call.rsplit(".", 1)[-1]
                if lower_call in rule.calls or short_name in rule.calls:
                    # Only match redis createClient when file actually imports redis.
                    if (
                        lower_call == "createclient"
                        and rule.tag == "redis"
                        and not any(
                            not i.is_relative
                            and i.file == call.file
                            and _base_import_matches(i.module, rule.imports)
                            for i in imports
                        )
                    ):
                        continue
                    _add(rule.tag, call.file, call.line, "call")

    # Also detect "webhook" from route-like file paths containing "webhook".
    for file_path, _lang in file_languages:
        if "webhook" in file_path.lower():
            _add("webhook", file_path, 1, "file")

    hits.sort(key=lambda h: (h.tag, h.file, h.line, h.evidence_kind))
    return hits
