import logging

from app.log_filters import TokenRedactionFilter, install_access_log_redaction


def test_filter_redacts_token_in_msg_and_tuple_args() -> None:
    """WebSocket URL query token is redacted in both record.msg and tuple record.args."""
    raw_token = "1700000000.fake-test-token-value"
    flt = TokenRedactionFilter()

    record_args = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='%s - "WebSocket %s" [accepted]',
        args=(
            "127.0.0.1:60930",
            f"/ws/interview/smoke-session?token={raw_token}&extra=1",
        ),
        exc_info=None,
    )
    assert flt.filter(record_args) is True
    formatted = record_args.getMessage()
    assert raw_token not in formatted
    assert "token=[REDACTED]&extra=1" in formatted

    record_msg = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg=f'WebSocket /ws/interview/abc?token={raw_token}',
        args=(),
        exc_info=None,
    )
    assert flt.filter(record_msg) is True
    assert raw_token not in record_msg.getMessage()
    assert "token=[REDACTED]" in record_msg.getMessage()


def test_filter_redacts_token_in_dict_args() -> None:
    """Token inside mapping args is redacted cleanly."""
    raw_token = "1797595447.deadbeef"
    flt = TokenRedactionFilter()
    record = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="WS %(path)s",
        args=({"path": f"/ws/interview/s1?token={raw_token}"},),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert raw_token not in record.getMessage()
    assert "token=[REDACTED]" in record.getMessage()


def test_install_access_log_redaction_is_idempotent() -> None:
    """Calling install_access_log_redaction repeatedly adds only one filter."""
    logger_name = "test.uvicorn.access.idempotent"
    test_logger = logging.getLogger(logger_name)
    test_logger.filters.clear()

    first = install_access_log_redaction(logger_name)
    second = install_access_log_redaction(logger_name)
    assert first is second
    assert len([f for f in test_logger.filters if isinstance(f, TokenRedactionFilter)]) == 1


def test_default_install_attaches_to_uvicorn_access_and_error() -> None:
    """Default installation covers both uvicorn.access and uvicorn.error loggers."""
    install_access_log_redaction()
    for name in ("uvicorn.access", "uvicorn.error"):
        target = logging.getLogger(name)
        assert any(isinstance(f, TokenRedactionFilter) for f in target.filters)
