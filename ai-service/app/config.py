from decimal import Decimal
from functools import lru_cache
from typing import Literal, Self

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_TTS_SAMPLE_RATES: frozenset[int] = frozenset({8000, 16000, 24000, 32000, 48000})
AURA2_MIN_SPEED = Decimal("0.7")
AURA2_MAX_SPEED = Decimal("1.5")
FLUX_MIN_SPEED = Decimal("0.5")
FLUX_MAX_SPEED = Decimal("1.5")
TTS_SPEED_STEP = Decimal("0.05")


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
    tts_engine: Literal["aura", "flux"] = "aura"
    tts_voice: str | None = None
    tts_fallback_voice: str | None = None
    tts_speed: float | None = None
    tts_sample_rate: int = 16000
    tts_pipelining: bool = True

    stt_model: str | None = None
    stt_language: str | None = None
    stt_endpointing_ms: int = 300
    stt_utterance_end_ms: int = 1000
    stt_keyterms_enabled: bool = True
    stt_smart_format: bool = False

    live_llm_model: str | None = None
    live_llm_model_secondary: str | None = None
    fallback_llm_model: str | None = None
    llm_first_token_timeout_ms: int = 1200
    llm_max_reply_words: int = 35
    llm_chunk_mode: Literal["sentence", "clause"] = "sentence"
    graph_builder_provider: Literal["gemini", "groq"] = "gemini"
    graph_builder_model: str | None = None
    graph_builder_fallback_provider: Literal["gemini", "groq"] | None = None
    graph_builder_fallback_model: str | None = None
    graph_llm_timeout_s: float = 60.0
    graph_llm_concurrency: int = 1
    graph_max_llm_calls: int = 16
    graph_min_nodes: int = 3
    graph_max_nodes: int = 6
    graph_min_signals: int = 2
    graph_max_claims: int = 8
    graph_groq_tpm: int = 8000
    graph_groq_reasoning_effort: str = "low"
    graph_min_daily_requests: int = 15
    graph_thinking_level: str | None = None
    grader_model: str | None = None

    interview_graph_path: str | None = None
    interview_max_minutes: int = 10
    interview_max_probes_per_node: int = 3
    interview_strong_coverage: float = 0.7
    interview_weak_coverage: float = 0.35
    interview_turn_log: bool = False
    interview_silence_after_answer_ms: int = 2000
    interview_tail_extra_ms: int = 1500
    interview_short_extra_ms: int = 1000
    interview_long_reduce_ms: int = 500
    interview_silence_max_ms: int = 4500
    interview_silence_min_ms: int = 800
    interview_closed_ms: int = 900
    interview_command_ms: int = 800
    interview_no_answer_nudge1_s: float = 8.0
    interview_no_answer_nudge2_s: float = 14.0
    interview_no_answer_move_on_s: float = 20.0
    interview_thinking_move_on_s: float = 20.0
    interview_continuation_window_s: float = 3.5
    interview_max_rollbacks_per_question: int = 2
    interview_adapt_step_ms: int = 600
    interview_adapt_max_ms: int = 4000
    interview_apology_after_ms: int = 1200
    interview_vad_hangover_ms: int = 350

    mongodb_uri: SecretStr | None = None
    jwt_secret: SecretStr | None = None
    service_token: SecretStr | None = None

    client_port: int = 5173
    client_origin: str = "http://localhost:5173"
    ws_token_ttl_seconds: int = 60
    dev_token_endpoint: bool = False
    dev_timing_debug: bool = False
    server_port: int = 4000
    ai_service_port: int = 8000

    repo_max_clone_mb: int = 50
    repo_clone_timeout_s: int = 60
    repo_max_files: int = 3000
    repo_max_file_kb: int = 200
    repo_max_total_read_mb: int = 20
    clone_tmp_dir: str = "tmp_clones"

    build_max_concurrent: int = 1
    build_max_queued: int = 3
    build_job_ttl_s: int = 7200
    session_graph_ttl_s: int = 7200
    dev_build_replay_dir: str | None = None

    @field_validator("tts_speed", mode="before")
    @classmethod
    def _empty_speed_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "tts_voice",
        "tts_fallback_voice",
        "graph_builder_model",
        "graph_builder_fallback_provider",
        "graph_builder_fallback_model",
        "graph_thinking_level",
        "interview_graph_path",
        "dev_build_replay_dir",
        mode="before",
    )
    @classmethod
    def _empty_voice_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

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

    @model_validator(mode="after")
    def _validate_tts_engine_and_voice(self) -> Self:
        """Ensure TTS_VOICE matches TTS_ENGINE, fallback is Aura, and speed fits engine docs.

        Official docs:
        - Aura-2 speed (0.7-1.5, step 0.05): https://developers.deepgram.com/docs/tts-voice-controls
        - Flux speed (0.5-1.5, step 0.05): https://developers.deepgram.com/docs/tts-voice-controls
        """
        if self.tts_voice is not None:
            voice = self.tts_voice.strip()
            expected_prefix = "flux-" if self.tts_engine == "flux" else "aura-"
            if not voice.startswith(expected_prefix):
                raise ValueError(
                    f"TTS_VOICE '{voice}' does not match TTS_ENGINE='{self.tts_engine}' "
                    f"(expected prefix '{expected_prefix}')"
                )
            self.tts_voice = voice

        if self.tts_fallback_voice is not None:
            fb = self.tts_fallback_voice.strip()
            if not fb.startswith("aura-"):
                raise ValueError(
                    f"TTS_FALLBACK_VOICE '{fb}' must be an Aura model string "
                    "(expected prefix 'aura-')"
                )
            self.tts_fallback_voice = fb

        if self.tts_speed is not None:
            dec = Decimal(str(self.tts_speed))
            if self.tts_engine == "flux":
                min_s, max_s, label = FLUX_MIN_SPEED, FLUX_MAX_SPEED, "Flux"
            else:
                min_s, max_s, label = AURA2_MIN_SPEED, AURA2_MAX_SPEED, "Aura-2"
            if dec < min_s or dec > max_s:
                raise ValueError(f"TTS_SPEED must be between {min_s} and {max_s} for {label}")
            if (dec - min_s) % TTS_SPEED_STEP != 0:
                raise ValueError(f"TTS_SPEED must be in increments of 0.05 for {label}")
            self.tts_speed = float(dec)

        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
