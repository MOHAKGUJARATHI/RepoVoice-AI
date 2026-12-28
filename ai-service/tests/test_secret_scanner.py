import pytest

from app.ingest.secret_scanner import REDACTED_MARKER, scan_text
from tests.fakes import (
    fake_aws_access_key,
    fake_aws_secret_key,
    fake_generic_secret,
    fake_github_token,
    fake_google_api_key,
    fake_high_entropy_value,
    fake_jwt,
    fake_mongo_url,
    fake_pem_block,
    fake_slack_token,
    fake_stripe_live_key,
)


@pytest.mark.parametrize(
    ("rule_name", "value_fn", "template"),
    [
        ("aws_access_key_id", fake_aws_access_key, 'const k = "{v}";'),
        ("aws_secret_access_key", fake_aws_secret_key, 'AWS_SECRET_ACCESS_KEY="{v}"'),
        ("github_token", fake_github_token, 'const gh = "{v}";'),
        ("slack_token", fake_slack_token, 'const sl = "{v}";'),
        ("stripe_live_key", fake_stripe_live_key, 'const st = "{v}";'),
        ("google_api_key", fake_google_api_key, 'const g = "{v}";'),
        ("jwt_token", fake_jwt, 'const j = "{v}";'),
        ("connection_url_credentials", fake_mongo_url, 'const db = "{v}";'),
        ("pem_private_key", fake_pem_block, "{v}"),
    ],
)
def test_scan_text_high_rules_drop_file_without_leaking_value(
    rule_name: str,
    value_fn: object,
    template: str,
) -> None:
    """Every HIGH rule sets drop=True and findings never expose the matched secret."""
    assert callable(value_fn)
    secret = str(value_fn())
    result = scan_text(f"// header\n{template.format(v=secret)}\n")
    assert result.drop is True
    assert result.redacted_text == ""
    assert any(f.rule == rule_name and f.severity == "HIGH" for f in result.findings)
    assert secret not in str(result.findings)
    assert secret not in repr(result.findings)


def test_scan_text_low_rules_redact_in_place_and_preserve_lines() -> None:
    """LOW findings replace only matched values with REDACTED_MARKER and keep line count."""
    gen_val = fake_generic_secret()
    ent_val = fake_high_entropy_value()
    source = (
        "line 1\n"
        f'const api_key = "{gen_val}";\n'
        f'const payloadConfig = "{ent_val}";\n'
        "line 4\n"
    )
    result = scan_text(source)
    assert result.drop is False
    assert gen_val not in result.redacted_text
    assert ent_val not in result.redacted_text
    assert result.redacted_text.count(REDACTED_MARKER) == 2
    assert len(result.redacted_text.splitlines()) == len(source.splitlines())
    rules = {f.rule for f in result.findings}
    assert "generic_secret_assignment" in rules
    assert "high_entropy_string" in rules
    assert gen_val not in str(result.findings)
    assert ent_val not in repr(result.findings)


def test_scan_text_ignores_placeholders_env_refs_and_benign_strings() -> None:
    """Env references, placeholders, hex hashes, camelCase ids, and bare base64 do not trigger."""
    source = "\n".join(
        [
            "const stripeKey = process.env.STRIPE_SECRET_KEY;",
            'const api_key = "your_api_key_here";',
            'const token = "<token>";',
            'const password = "changeme";',
            'const secret = "example_doc_value";',
            'const placeholder = "xxxxxxxx";',
            'const integrity = "a3f9c0d1e2b3a4f5968778695a4b3c2d1e0f9a8b7c6d5e4f3a2b1c0d";',
            'const handlerName = "getUserAuthenticationMiddlewareHandler";',
            "// normal comment explaining tokens with spaces and words",
            "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVoxMjM0NTY3ODkw",
        ]
    )
    result = scan_text(source)
    assert result.drop is False
    assert result.findings == []
    assert result.redacted_text == source
