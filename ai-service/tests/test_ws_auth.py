import pytest

from app.voice.ws_auth import mint_ws_token, verify_ws_token


def test_mint_and_verify_valid_token() -> None:
    """Valid freshly minted token verifies for matching session and secret."""
    token = mint_ws_token(session_id="sess-123", secret="super-secret", ttl_seconds=60, now=1000.0)
    assert verify_ws_token(token, session_id="sess-123", secret="super-secret", now=1059.0)


def test_verify_rejects_expired_token() -> None:
    """Token is rejected at or after its expiry timestamp."""
    token = mint_ws_token(session_id="sess-123", secret="super-secret", ttl_seconds=60, now=1000.0)
    assert not verify_ws_token(token, session_id="sess-123", secret="super-secret", now=1060.0)
    assert not verify_ws_token(token, session_id="sess-123", secret="super-secret", now=1061.0)


def test_verify_rejects_wrong_session_and_tampered_token() -> None:
    """Token bound to one session or with altered expiry/signature is rejected."""
    token = mint_ws_token(session_id="sess-123", secret="super-secret", ttl_seconds=60, now=1000.0)
    assert not verify_ws_token(token, session_id="sess-999", secret="super-secret", now=1010.0)
    assert not verify_ws_token(token, session_id="sess-123", secret="other-secret", now=1010.0)

    expiry, sig = token.split(".")
    tampered_sig = ("0" if sig[0] != "0" else "1") + sig[1:]
    assert not verify_ws_token(
        f"{expiry}.{tampered_sig}", session_id="sess-123", secret="super-secret", now=1010.0
    )
    assert not verify_ws_token(
        f"{int(expiry) + 100}.{sig}", session_id="sess-123", secret="super-secret", now=1010.0
    )


@pytest.mark.parametrize(
    "bad_token",
    [
        "",
        "not-a-token",
        "1060",
        "1060.",
        ".abcdef",
        "1060.abc.def",
        "+1060.abcdef",
        "abc.def",
    ],
)
def test_verify_rejects_malformed_tokens(bad_token: str) -> None:
    """Malformed tokens always return False without raising."""
    assert not verify_ws_token(
        bad_token, session_id="sess-123", secret="super-secret", now=1000.0
    )


def test_mint_validates_inputs() -> None:
    """mint_ws_token rejects empty secret or invalid session_id."""
    with pytest.raises(ValueError):
        mint_ws_token("", "secret", 60)
    with pytest.raises(ValueError):
        mint_ws_token("bad.session", "secret", 60)
    with pytest.raises(ValueError):
        mint_ws_token("sess-1", "", 60)
