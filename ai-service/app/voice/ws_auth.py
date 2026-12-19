import hashlib
import hmac
import time


def _sign_payload(session_id: str, expiry: int, secret: str) -> str:
    payload = f"{session_id}.{expiry}".encode()
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class UsedTokenStore:
    """In-memory single-use WebSocket token store retaining digests until expiry."""

    def __init__(self) -> None:
        self._used: dict[str, int] = {}

    def prune(self, now: float | None = None) -> int:
        """Drop expired token digests and return the number removed."""
        current_time = time.time() if now is None else now
        expired = [digest for digest, expiry in self._used.items() if expiry <= current_time]
        for digest in expired:
            del self._used[digest]
        return len(expired)

    def consume(self, token: str, expiry: int, now: float | None = None) -> bool:
        """Mark token used until expiry; return False if it was already consumed."""
        self.prune(now=now)
        digest = _token_digest(token)
        if digest in self._used:
            return False
        self._used[digest] = expiry
        return True

    def clear(self) -> None:
        """Remove all tracked tokens (intended for test isolation)."""
        self._used.clear()

    def __len__(self) -> int:
        return len(self._used)


default_used_tokens = UsedTokenStore()


def mint_ws_token(
    session_id: str,
    secret: str,
    ttl_seconds: int = 60,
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
    used_tokens: UsedTokenStore | None = None,
) -> bool:
    """Verify a WebSocket token (and optionally enforce single-use) in constant time."""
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
    if not hmac.compare_digest(provided_sig, expected_sig):
        return False

    if used_tokens is not None:
        return used_tokens.consume(token=token, expiry=expiry, now=current_time)
    return True
