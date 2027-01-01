from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Literal, Self

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PatiencePresetName = Literal["relaxed", "balanced", "quick"]


@dataclass(frozen=True)
class PatienceConfig:
    """Resolved turn-taking grace windows and patience-ladder timings."""

    name: PatiencePresetName
    grace_closed_ms: int
    grace_base_ms: int
    grace_short_ms: int
    grace_open_ms: int | None
    nudge1_s: float
    nudge1_no_speech_s: float
    nudge2_s: float
    move_on_s: float
    continuation_window_s: float


PATIENCE_PRESETS: dict[PatiencePresetName, PatienceConfig] = {
    "relaxed": PatienceConfig(
        name="relaxed",
        grace_closed_ms=900,
        grace_base_ms=2500,
        grace_short_ms=3000,
        grace_open_ms=None,
        nudge1_s=6.0,
        nudge1_no_speech_s=8.0,
        nudge2_s=12.0,
        move_on_s=18.0,
        continuation_window_s=3.0,
    ),
    "balanced": PatienceConfig(
        name="balanced",
        grace_closed_ms=700,
        grace_base_ms=1800,
        grace_short_ms=2200,
        grace_open_ms=None,
        nudge1_s=5.0,
        nudge1_no_speech_s=7.0,
        nudge2_s=10.0,
        move_on_s=15.0,
        continuation_window_s=2.5,
    ),
    "quick": PatienceConfig(
        name="quick",
        grace_closed_ms=700,
        grace_base_ms=700,
        grace_short_ms=1500,
        grace_open_ms=3000,
        nudge1_s=12.0,
        nudge1_no_speech_s=12.0,
        nudge2_s=24.0,
        move_on_s=39.0,
        continuation_window_s=1.5,
    ),
}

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
    interview_grace_complete_ms: int = 700
    interview_grace_medium_ms: int = 1500
    interview_grace_incomplete_ms: int = 3000
    interview_grace_command_ms: int = 800
    interview_grace_thinking_ms: int = 20000
    interview_no_response_s: int = 12
    interview_patience: PatiencePresetName = "relaxed"
    interview_grace_closed_ms: int | None = None
    interview_grace_base_ms: int | None = None
    interview_grace_short_ms: int | None = None
    interview_grace_open_ms: int | None = None
    interview_nudge1_s: float | None = None
    interview_nudge1_no_speech_s: float | None = None
    interview_nudge2_s: float | None = None
    interview_move_on_s: float | None = None
    interview_continuation_window_s: float | None = None

    def resolve_patience(self) -> PatienceConfig:
        """Return effective patience settings with individual overrides taking precedence."""
        base = PATIENCE_PRESETS[self.interview_patience]
        return PatienceConfig(
            name=base.name,
            grace_closed_ms=(
                self.interview_grace_closed_ms
                if self.interview_grace_closed_ms is not None
                else base.grace_closed_ms
            ),
            grace_base_ms=(
                self.interview_grace_base_ms
                if self.interview_grace_base_ms is not None
                else base.grace_base_ms
            ),
            grace_short_ms=(
                self.interview_grace_short_ms
                if self.interview_grace_short_ms is not None
                else base.grace_short_ms
            ),
            grace_open_ms=(
                self.interview_grace_open_ms
                if self.interview_grace_open_ms is not None
                else base.grace_open_ms
            ),
            nudge1_s=(
                self.interview_nudge1_s if self.interview_nudge1_s is not None else base.nudge1_s
            ),
            nudge1_no_speech_s=(
                self.interview_nudge1_no_speech_s
                if self.interview_nudge1_no_speech_s is not None
                else base.nudge1_no_speech_s
            ),
            nudge2_s=(
                self.interview_nudge2_s if self.interview_nudge2_s is not None else base.nudge2_s
            ),
            move_on_s=(
                self.interview_move_on_s if self.interview_move_on_s is not None else base.move_on_s
            ),
            continuation_window_s=(
                self.interview_continuation_window_s
                if self.interview_continuation_window_s is not None
                else base.continuation_window_s
            ),
        )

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
        "interview_grace_closed_ms",
        "interview_grace_base_ms",
        "interview_grace_short_ms",
        "interview_grace_open_ms",
        "interview_nudge1_s",
        "interview_nudge1_no_speech_s",
        "interview_nudge2_s",
        "interview_move_on_s",
        "interview_continuation_window_s",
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
