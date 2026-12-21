from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_TTS_SAMPLE_RATES: frozenset[int] = frozenset({8000, 16000, 24000, 32000, 48000})
AURA2_MIN_SPEED = Decimal("0.7")
AURA2_MAX_SPEED = Decimal("1.5")
AURA2_SPEED_STEP = Decimal("0.05")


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
    tts_speed: float | None = None
    tts_sample_rate: int = 16000

    stt_model: str | None = None
    stt_language: str | None = None
    stt_endpointing_ms: int = 300
    stt_utterance_end_ms: int = 1000

    live_llm_model: str | None = None
    live_llm_model_secondary: str | None = None
    fallback_llm_model: str | None = None
    llm_first_token_timeout_ms: int = 1200
    llm_max_reply_words: int = 35
    llm_chunk_mode: Literal["sentence", "clause"] = "sentence"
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

    @field_validator("tts_speed", mode="before")
    @classmethod
    def _empty_speed_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("tts_speed")
    @classmethod
    def _validate_tts_speed(cls, value: float | None) -> float | None:
        """Validate Aura-2 speed range (0.7-1.5) and 0.05 increment.

        Official docs: https://developers.deepgram.com/docs/tts-voice-controls
        """
        if value is None:
            return None
        dec = Decimal(str(value))
        if dec < AURA2_MIN_SPEED or dec > AURA2_MAX_SPEED:
            raise ValueError("TTS_SPEED must be between 0.7 and 1.5 for Aura-2")
        if (dec - AURA2_MIN_SPEED) % AURA2_SPEED_STEP != 0:
            raise ValueError("TTS_SPEED must be in increments of 0.05 for Aura-2")
        return float(dec)

    @field_validator("tts_sample_rate")
    @classmethod
    def _validate_tts_sample_rate(cls, value: int) -> int:
        """Validate linear16 streaming sample_rate against Deepgram docs.

        Official docs: https://developers.deepgram.com/docs/tts-media-output-settings
        """
        if value not in ALLOWED_TTS_SAMPLE_RATES:
            allowed = ", ".join(str(rate) for rate in sorted(ALLOWED_TTS_SAMPLE_RATES))
            raise ValueError(f"TTS_SAMPLE_RATE must be one of: {allowed}")
        return value


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
