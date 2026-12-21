from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    deepgram_api_key: SecretStr | None = None
    cartesia_api_key: SecretStr | None = None

    tts_provider: str = "deepgram"
    tts_voice: str | None = None

    stt_model: str | None = None
    stt_language: str | None = None
    stt_endpointing_ms: int = 300
    stt_utterance_end_ms: int = 1000

    live_llm_model: str | None = None
    live_llm_model_secondary: str | None = None
    fallback_llm_model: str | None = None
    llm_first_token_timeout_ms: int = 1200
    llm_max_reply_words: int = 35
    graph_builder_model: str | None = None
    grader_model: str | None = None

    mongodb_uri: SecretStr | None = None
    jwt_secret: SecretStr | None = None
    service_token: SecretStr | None = None

    client_port: int = 5173
    client_origin: str = "http://localhost:5173"
    ws_token_ttl_seconds: int = 60
    server_port: int = 4000
    ai_service_port: int = 8000


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
