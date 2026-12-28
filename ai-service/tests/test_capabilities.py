import pytest

from app.ingest.capabilities import CallSite, ImportRef, ManifestDep, detect_capabilities


@pytest.mark.parametrize(
    ("expected_tag", "deps", "imports", "calls", "file_langs"),
    [
        ("redis", [ManifestDep("redis", "package.json")], [], [], []),
        ("mongodb", [ManifestDep("mongoose", "package.json")], [], [], []),
        ("postgres", [ManifestDep("pg", "package.json")], [], [], []),
        ("mysql", [ManifestDep("mysql2", "package.json")], [], [], []),
        ("sqlite", [], [ImportRef("sqlite3", "db.py", 1)], [], []),
        ("prisma", [ManifestDep("@prisma/client", "package.json")], [], [], []),
        ("sequelize", [ManifestDep("sequelize", "package.json")], [], [], []),
        ("typeorm", [ManifestDep("typeorm", "package.json")], [], [], []),
        ("sqlalchemy", [ManifestDep("sqlalchemy", "requirements.txt")], [], [], []),
        ("jwt", [ManifestDep("jsonwebtoken", "package.json")], [], [], []),
        ("bcrypt", [ManifestDep("bcrypt", "package.json")], [], [], []),
        ("oauth", [ManifestDep("passport", "package.json")], [], [], []),
        ("hmac_signature", [], [], [CallSite("crypto.createHmac", "w.ts", 4)], []),
        ("webhook", [], [], [CallSite("stripe.webhooks.constructEvent", "w.ts", 9)], []),
        ("stripe", [ManifestDep("stripe", "package.json")], [], [], []),
        ("razorpay", [ManifestDep("razorpay", "package.json")], [], [], []),
        ("rate_limit", [ManifestDep("express-rate-limit", "package.json")], [], [], []),
        ("cors", [], [ImportRef("cors", "app.js", 1)], [], []),
        ("helmet", [ManifestDep("helmet", "package.json")], [], [], []),
        ("socketio", [ManifestDep("socket.io", "package.json")], [], [], []),
        ("graphql", [ManifestDep("graphql", "package.json")], [], [], []),
        ("queue", [ManifestDep("bullmq", "package.json")], [], [], []),
        ("file_upload", [ManifestDep("multer", "package.json")], [], [], []),
        ("email", [ManifestDep("nodemailer", "package.json")], [], [], []),
        ("tests", [ManifestDep("pytest", "pyproject.toml")], [], [], []),
        ("docker", [], [], [], [("Dockerfile", "docker")]),
        ("ci", [], [], [], [(".github/workflows/ci.yml", "ci")]),
        ("react_hooks", [], [], [CallSite("useEffect", "App.tsx", 5)], []),
        ("fastapi", [ManifestDep("fastapi", "requirements.txt")], [], [], []),
        ("flask", [ManifestDep("flask", "requirements.txt")], [], [], []),
        ("express", [ManifestDep("express", "package.json")], [], [], []),
        ("django", [ManifestDep("django", "requirements.txt")], [], [], []),
        ("pydantic", [ManifestDep("pydantic", "pyproject.toml")], [], [], []),
    ],
)
def test_capability_positive_and_negative(
    expected_tag: str,
    deps: list[ManifestDep],
    imports: list[ImportRef],
    calls: list[CallSite],
    file_langs: list[tuple[str, str]],
) -> None:
    """Every capability rule fires on its positive signal and stays silent on empty/unrelated."""
    pos_tags = {
        h.tag
        for h in detect_capabilities(
            dependencies=deps,
            imports=imports,
            calls=calls,
            file_languages=file_langs,
        )
    }
    assert expected_tag in pos_tags

    neg_tags = {
        h.tag
        for h in detect_capabilities(
            dependencies=[ManifestDep("lodash", "package.json")],
            imports=[ImportRef("lodash", "index.js", 1)],
            calls=[CallSite("console.log", "index.js", 2)],
            file_languages=[("index.js", "javascript")],
        )
    }
    assert expected_tag not in neg_tags
