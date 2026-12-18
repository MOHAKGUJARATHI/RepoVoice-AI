from pathlib import Path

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

    settings = Settings()
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == "test-groq-value"
    assert settings.ai_service_port == 8080
