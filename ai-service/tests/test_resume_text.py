from app.builder.resume_text import redact_resume_pii, redact_resume_pii_with_stats


def test_redact_resume_pii_removes_emails_phones_and_urls() -> None:
    """Removes emails, Indian/US phone formats, and scheme/bare URLs."""
    raw = (
        "Jane Doe | jane.doe+dev@example.co.in | +91 98765 43210 | (020) 1234-5678\n"
        "GitHub: https://github.com/jane-doe/my-app and github.com/jane-doe/other\n"
        "LinkedIn: linkedin.com/in/jane-doe www.portfolio.dev/work example.com\n"
        "Alt phone: +1 (555) 123-4567 and 555-234-5678"
    )
    res = redact_resume_pii_with_stats(raw)
    assert "jane.doe" not in res.text
    assert "98765" not in res.text
    assert "1234-5678" not in res.text
    assert "555" not in res.text
    assert "github.com" not in res.text
    assert "linkedin.com" not in res.text
    assert "portfolio.dev" not in res.text
    assert "example.com" not in res.text
    assert res.emails_removed == 1
    assert res.phones_removed >= 4
    assert res.urls_removed >= 5


def test_redact_resume_pii_preserves_technical_tokens() -> None:
    """Keeps Node.js, express.json, v1.2, React 18, 3.5, CI/CD, C++, socket.io intact."""
    raw = (
        "Stack: Node.js, express.json, v1.2, React 18, Python 3.5, CI/CD, C++, "
        "Next.js, orders.ts, package.json, socket.io (2022 - 2026)."
    )
    out = redact_resume_pii(raw)
    for token in (
        "Node.js",
        "express.json",
        "v1.2",
        "React 18",
        "3.5",
        "CI/CD",
        "C++",
        "Next.js",
        "orders.ts",
        "package.json",
        "socket.io",
        "2022 - 2026",
    ):
        assert token in out
