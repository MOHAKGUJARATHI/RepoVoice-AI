from pathlib import Path

import pytest
from pydantic import ValidationError
from pytest import MonkeyPatch

from app.config import Settings


def test_settings_have_no_default_secrets(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Secrets and model IDs have no hardcoded default values."""
    monkeypatch.chdir(tmp_path)
    for var in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "DEEPGRAM_API_KEY",
        "CARTESIA_API_KEY",
        "TTS_SPEED",
        "LIVE_LLM_MODEL",
        "FALLBACK_LLM_MODEL",
        "GRAPH_BUILDER_MODEL",
        "GRADER_MODEL",
        "MONGODB_URI",
        "JWT_SECRET",
        "SERVICE_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings()
    assert settings.groq_api_key is None
    assert settings.gemini_api_key is None
    assert settings.deepgram_api_key is None
    assert settings.cartesia_api_key is None
    assert settings.tts_speed is None
    assert settings.tts_sample_rate == 16000
    assert settings.llm_chunk_mode == "sentence"
    assert settings.live_llm_model is None
    assert settings.fallback_llm_model is None
    assert settings.graph_builder_model is None
    assert settings.grader_model is None
    assert settings.mongodb_uri is None
    assert settings.jwt_secret is None
    assert settings.service_token is None


def test_settings_reads_env_vars(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Settings reads environment variable names matching .env.example."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-value")
    monkeypatch.setenv("AI_SERVICE_PORT", "8080")
    monkeypatch.setenv("TTS_SPEED", "0.95")
    monkeypatch.setenv("TTS_SAMPLE_RATE", "24000")
    monkeypatch.setenv("LLM_CHUNK_MODE", "clause")

    settings = Settings()
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == "test-groq-value"
    assert settings.ai_service_port == 8080
    assert settings.tts_speed == 0.95
    assert settings.tts_sample_rate == 24000
    assert settings.llm_chunk_mode == "clause"


@pytest.mark.parametrize("valid_speed", ["", "0.7", "0.9", "0.95", "1.0", "1.05", "1.5"])
def test_settings_valid_tts_speed(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    valid_speed: str,
) -> None:
    """Valid Aura-2 speeds (and blank -> None) pass validation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TTS_SPEED", valid_speed)
    settings = Settings()
    expected = None if valid_speed == "" else float(valid_speed)
    assert settings.tts_speed == expected


@pytest.mark.parametrize("bad_speed", ["0.65", "1.55", "0.93", "1.02"])
def test_settings_invalid_tts_speed_rejected(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    bad_speed: str,
) -> None:
    """Speeds outside 0.7-1.5 or off 0.05 increments fail validation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TTS_SPEED", bad_speed)
    with pytest.raises(ValidationError):
        Settings()


def test_settings_invalid_tts_sample_rate_rejected(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unsupported linear16 streaming sample rates fail validation."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TTS_SAMPLE_RATE", "22050")
    with pytest.raises(ValidationError):
        Settings()


def test_settings_validates_tts_engine_voice_prefix_and_fallback(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """TTS_VOICE must match TTS_ENGINE prefix and TTS_FALLBACK_VOICE must be Aura."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TTS_ENGINE", "flux")
    monkeypatch.setenv("TTS_VOICE", "aura-2-thalia-en")
    with pytest.raises(ValidationError, match="expected prefix 'flux-'"):
        Settings()

    monkeypatch.setenv("TTS_ENGINE", "aura")
    monkeypatch.setenv("TTS_VOICE", "flux-naveen-en")
    with pytest.raises(ValidationError, match="expected prefix 'aura-'"):
        Settings()

    monkeypatch.setenv("TTS_ENGINE", "flux")
    monkeypatch.setenv("TTS_VOICE", "flux-naveen-en")
    monkeypatch.setenv("TTS_FALLBACK_VOICE", "flux-haley-en")
    with pytest.raises(ValidationError, match="Aura model string"):
        Settings()

    monkeypatch.setenv("TTS_FALLBACK_VOICE", "aura-2-thalia-en")
    monkeypatch.setenv("TTS_SPEED", "0.55")
    ok = Settings()
    assert ok.tts_engine == "flux"
    assert ok.tts_voice == "flux-naveen-en"
    assert ok.tts_fallback_voice == "aura-2-thalia-en"
    assert ok.tts_speed == 0.55

    monkeypatch.setenv("TTS_SPEED", "0.45")
    with pytest.raises(ValidationError, match=r"0\.5 and 1\.5 for Flux"):
        Settings()
