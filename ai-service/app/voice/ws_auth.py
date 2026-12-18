import hashlib
import hmac
import time


def _sign_payload(session_id: str, expiry: int, secret: str) -> str:
    payload = f"{session_id}.{expiry}".encode()
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def mint_ws_token(
    session_id: str,
    secret: str,
    ttl_seconds: int = 300,
    now: float | None = None,
) -> str:
    """Mint an HMAC-SHA256 WebSocket auth token '<expiry_unix>.<hex_sig>'."""
    if not session_id or "." in session_id:
        raise ValueError("session_id must be non-empty and must not contain '.'")
    if not secret:
        raise ValueError("secret must be non-empty")

    current_time = time.time() if now is None else now
    expiry = int(current_time) + ttl_seconds
    signature = _sign_payload(session_id, expiry, secret)
    return f"{expiry}.{signature}"


def verify_ws_token(
    token: str,
    session_id: str,
    secret: str,
    now: float | None = None,
) -> bool:
    """Verify a WebSocket token against session_id, secret, and expiry in constant time."""
    if not token or not session_id or not secret:
        return False

    parts = token.split(".")
    if len(parts) != 2:
        return False

    expiry_str, provided_sig = parts
    if not expiry_str or not provided_sig or not expiry_str.isdigit():
        return False

    expiry = int(expiry_str)
    current_time = time.time() if now is None else now
    if current_time >= expiry:
        return False

    expected_sig = _sign_payload(session_id, expiry, secret)
    return hmac.compare_digest(provided_sig, expected_sig)
