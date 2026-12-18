from pathlib import Path

import pytest
from pydantic import SecretStr
from pytest import MonkeyPatch

from app.config import Settings
from scripts.latency_probe import (
    ProbeResult,
    collect_secrets,
    compute_percentile,
    format_markdown_table,
    gemini_thinking_config,
    redact_secrets,
    run_all_probes,
    skipped_result,
    summarize_runs,
    write_probe_results,
)


def test_compute_percentile_and_summarize_runs() -> None:
    """Cold run is isolated and warm runs yield exact median and linear P90."""
    # Run 0 = 500.0 (cold), warm runs = [100, 110, 120, 130, 140, 150, 160, 170, 200]
    runs = [500.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 200.0]
    result = summarize_runs(
        provider="groq",
        stage="live_llm_ttft",
        timings_ms=runs,
        connect_ms=42.34,
        setting="reasoning_effort=low",
    )

    assert result.status == "ok"
    assert result.cold_ms == 500.0
    assert result.median_ms == 140.0
    # 9 warm items -> index 0.9 * 8 = 7.2 -> 170 + 0.2 * (200 - 170) = 176.0
    assert result.p90_ms == 176.0
    assert result.connect_ms == 42.3


def test_compute_percentile_validates_inputs() -> None:
    """Empty sequences or out-of-range quantiles raise ValueError."""
    with pytest.raises(ValueError):
        compute_percentile([], 0.9)
    with pytest.raises(ValueError):
        compute_percentile([10.0], 1.5)


async def test_missing_keys_or_models_report_skipped(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Providers without keys or model IDs are reported as skipped without network calls."""
    monkeypatch.chdir(tmp_path)
    for env_var in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "DEEPGRAM_API_KEY",
        "LIVE_LLM_MODEL",
        "FALLBACK_LLM_MODEL",
    ):
        monkeypatch.delenv(env_var, raising=False)

    settings = Settings()
    results = await run_all_probes(settings)

    assert len(results) == 4
    assert all(r.status == "skipped" for r in results)
    assert [(r.provider, r.stage) for r in results] == [
        ("groq", "live_llm_ttft"),
        ("gemini", "fallback_llm_ttft"),
        ("deepgram", "tts_ttfb"),
        ("deepgram", "stt_final"),
    ]


def test_keys_never_appear_in_table_or_json_output(tmp_path: Path) -> None:
    """Configured secrets are redacted from markdown table and saved JSON output."""
    secret_groq = "gsk_super_secret_token_value_123"
    secret_dg = "dg_super_secret_token_value_456"
    settings = Settings(
        groq_api_key=SecretStr(secret_groq),
        deepgram_api_key=SecretStr(secret_dg),
    )
    secrets = collect_secrets(settings)

    results = [
        skipped_result("groq", "live_llm_ttft", f"auth failed with {secret_groq}"),
        ProbeResult(
            provider="deepgram",
            stage="tts_ttfb",
            status="ok",
            cold_ms=210.0,
            median_ms=150.0,
            p90_ms=180.0,
            connect_ms=40.0,
            setting=f"leak-test-{secret_dg}",
        ),
    ]

    table = format_markdown_table(results, secrets)
    out_file = write_probe_results(results, tmp_path, secrets=secrets)
    saved_text = out_file.read_text(encoding="utf-8")

    assert secret_groq not in table
    assert secret_dg not in table
    assert secret_groq not in saved_text
    assert secret_dg not in saved_text
    assert "[REDACTED]" in table
    assert "[REDACTED]" in saved_text


def test_redact_secrets_handles_multiple_keys() -> None:
    """redact_secrets strips all provided secret substrings."""
    redacted = redact_secrets("a=k1 b=k2", ["k1", "k2"])
    assert redacted == "a=[REDACTED] b=[REDACTED]"


def test_gemini_thinking_config_strips_models_prefix() -> None:
    """Gemini thinking config matches model family without models/ prefix."""
    cfg_25, label_25 = gemini_thinking_config("models/gemini-2.5-flash-lite")
    assert cfg_25 == {"thinkingBudget": 0}
    assert label_25 == "thinkingBudget=0"

    cfg_3, label_3 = gemini_thinking_config("gemini-3.1-flash-lite-preview")
    assert cfg_3 == {"thinkingLevel": "MINIMAL"}
    assert label_3 == "thinkingLevel=MINIMAL"
