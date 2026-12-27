"""Runtime-assembled fake secret builders so no literal secret-like string is committed."""


def fake_aws_access_key() -> str:
    """Return a fake AWS access key ID assembled from fragments at runtime."""
    return "".join(["AK", "IA", "IOSF", "ODNN7", "EXMPLE9"])


def fake_aws_secret_key() -> str:
    """Return a fake 40-char AWS secret key assembled from fragments at runtime."""
    return "".join(["wJal", "rXUtn", "FEMI/", "K7MD", "ENG/b", "PxRfi", "CYz9x", "8vWqKEY"])


def fake_github_token() -> str:
    """Return a fake GitHub classic PAT assembled at runtime."""
    return "".join(["gh", "p_", "A1b2C3d4", "E5f6G7h8", "I9j0K1l2", "M3n4O5p6", "Q7r8"])


def fake_slack_token() -> str:
    """Return a fake Slack bot token assembled at runtime."""
    return "".join(["xo", "xb-", "1234567890", "-1234567890", "-abcdef1234567890"])


def fake_stripe_live_key() -> str:
    """Return a fake Stripe live key assembled at runtime."""
    return "".join(["sk_", "live_", "51AbCdEf", "GhIjKlMn", "OpQrStUv", "WxYz1234"])


def fake_google_api_key() -> str:
    """Return a fake Google API key assembled at runtime (exact 39 chars)."""
    return "".join(["AI", "za", "SyA1B2C3", "D4E5F6G7", "H8I9J0K1", "L2M3N4O5", "P6Q"])


def fake_pem_block() -> str:
    """Return a fake multi-line RSA private key PEM block assembled at runtime."""
    header = "-----" + "BEGIN " + "RSA PRIVATE KEY" + "-----"
    footer = "-----" + "END " + "RSA PRIVATE KEY" + "-----"
    body1 = "".join(["MIIE", "owIB", "AAKC", "AQEA", "0123", "4567", "89ab", "cdef"])
    body2 = "".join(["fedc", "ba98", "7654", "3210", "ABCD", "EFGH", "IJKL", "MNOP"])
    return "\n".join([header, body1, body2, footer])


def fake_jwt() -> str:
    """Return a fake three-part JWT assembled at runtime."""
    part1 = "".join(["eyJ", "hbGciOi", "JIUzI1Ni", "IsInR5cCI6", "IkpXVCJ9"])
    part2 = "".join(["eyJ", "zdWIiOi", "IxMjM0NT", "Y3ODkwIi", "wibmFtZSI6", "IlRlc3QifQ"])
    part3 = "".join(["SflKxw", "RJSMeK", "KF2QT4", "fwpMeJ", "f36POk", "6yJV_adQssw5c"])
    return ".".join([part1, part2, part3])


def fake_mongo_url() -> str:
    """Return a fake MongoDB URL containing embedded credentials assembled at runtime."""
    return "".join(["mongodb+srv", "://", "appuser", ":", "S3cr3tP4ss99", "@cluster.invalid/db"])


def fake_generic_secret() -> str:
    """Return a fake generic secret value."""
    return "".join(["sup3r", "_s3cr", "3t_v4l", "u3_99"])


def fake_high_entropy_value() -> str:
    """Return a deterministic high-entropy non-hex string (>=24 chars, entropy > 4.0)."""
    return "".join(["k9#Q", "2mZ!", "7pL$", "4wX@", "8vR%", "1tN&", "6yB*", "3cF+"])
