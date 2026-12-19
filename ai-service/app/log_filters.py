import logging
import re

_TOKEN_QUERY_RE = re.compile(r"token=[^&\s\"']+", re.IGNORECASE)
_REDACTED = "token=[REDACTED]"


def redact_token_query(value: str) -> str:
    """Replace any token=<value> query parameter with token=[REDACTED]."""
    return _TOKEN_QUERY_RE.sub(_REDACTED, value)


class TokenRedactionFilter(logging.Filter):
    """Logging filter that redacts token=<value> in record msg and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_token_query(record.msg)

        if isinstance(record.args, tuple):
            record.args = tuple(
                redact_token_query(arg) if isinstance(arg, str) else arg for arg in record.args
            )
        elif isinstance(record.args, dict):
            record.args = {
                key: redact_token_query(val) if isinstance(val, str) else val
                for key, val in record.args.items()
            }
        return True


DEFAULT_REDACTED_LOGGERS: tuple[str, ...] = ("uvicorn.access", "uvicorn.error")


def install_access_log_redaction(logger_name: str | None = None) -> TokenRedactionFilter:
    """Attach TokenRedactionFilter idempotently to uvicorn access/error loggers (or named one)."""
    targets = (logger_name,) if logger_name is not None else DEFAULT_REDACTED_LOGGERS
    log_filter = TokenRedactionFilter()
    for name in targets:
        target_logger = logging.getLogger(name)
        existing = next(
            (f for f in target_logger.filters if isinstance(f, TokenRedactionFilter)),
            None,
        )
        if existing is not None:
            log_filter = existing
            continue
        target_logger.addFilter(log_filter)
    return log_filter
