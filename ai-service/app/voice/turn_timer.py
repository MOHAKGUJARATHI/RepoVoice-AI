import time
from dataclasses import dataclass
from typing import Literal

TurnKind = Literal["answer", "nudge", "apology", "move_on", "ack", "repeat", "confirm"]


def _diff_ms(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    return round(max(0.0, (end - start) * 1000.0), 2)


def _signed_diff_ms(start: float | None, end: float | None) -> float | None:
    if start is None or end is None:
        return None
    return round((end - start) * 1000.0, 2)


@dataclass
class ChunkTiming:
    """Monotonic per-chunk timing marks relative to stt_final (in ms)."""

    chunk_ready: float | None = None
    sent_to_tts: float | None = None
    tts_first_byte: float | None = None
    tts_done: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        """Serialize timing marks as JSON-safe dict."""
        return {
            "chunk_ready": self.chunk_ready,
            "sent_to_tts": self.sent_to_tts,
            "tts_first_byte": self.tts_first_byte,
            "tts_done": self.tts_done,
        }


@dataclass
class TurnTimer:
    """Monotonic timestamps and stage durations (in ms) for one interview turn."""

    end_of_speech: float | None = None
    stt_final: float | None = None
    decision_done: float | None = None
    llm_first_token: float | None = None
    llm_first_chunk: float | None = None
    tts_first_chunk_sent: float | None = None
    tts_first_byte: float | None = None
    first_audio_sent: float | None = None
    question_audio_started: float | None = None
    hold_ms: float | None = None
    grace_ms: float | None = None
    total_turn_ms: float | None = None
    fragments_count: int | None = None
    base_ms: int | None = None
    turn_kind: TurnKind | None = None

    def mark_end_of_speech(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when end_of_speech is received."""
        self.end_of_speech = time.monotonic() if ts is None else ts

    def mark_stt_final(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when STT final transcript arrives."""
        self.stt_final = time.monotonic() if ts is None else ts

    def mark_decision_done(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when deterministic Probe Controller decides."""
        self.decision_done = time.monotonic() if ts is None else ts

    def mark_llm_first_token(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when first LLM token arrives."""
        self.llm_first_token = time.monotonic() if ts is None else ts

    def mark_llm_first_chunk(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when first ClauseChunker chunk is emitted."""
        self.llm_first_chunk = time.monotonic() if ts is None else ts

    def mark_tts_first_chunk_sent(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when the first chunk is sent to TTS."""
        self.tts_first_chunk_sent = time.monotonic() if ts is None else ts

    def mark_tts_first_byte(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when the first audio byte arrives from TTS."""
        self.tts_first_byte = time.monotonic() if ts is None else ts

    def mark_first_audio_sent(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when first output audio frame (opener or reply) is sent."""
        self.first_audio_sent = time.monotonic() if ts is None else ts

    def mark_question_audio_started(self, ts: float | None = None) -> None:
        """Record monotonic timestamp when first LLM question audio frame is sent."""
        self.question_audio_started = time.monotonic() if ts is None else ts

    @property
    def stt_ms(self) -> float | None:
        """Return signed, unclamped (stt_final - end_of_speech) in ms, or None."""
        return _signed_diff_ms(self.end_of_speech, self.stt_final)

    @property
    def decision_ms(self) -> float | None:
        """Return stt_final to deterministic controller decision duration in ms, or None."""
        return _diff_ms(self.stt_final, self.decision_done)

    @property
    def llm_ms(self) -> float | None:
        """Return LLM TTFT stage duration in ms, or None if marks are missing."""
        return _diff_ms(self.stt_final, self.llm_first_token)

    @property
    def llm_first_chunk_ms(self) -> float | None:
        """Return stt_final to first emitted ClauseChunker chunk in ms, or None."""
        return _diff_ms(self.stt_final, self.llm_first_chunk)

    @property
    def tts_ms(self) -> float | None:
        """Return TTS TTFB from first chunk sent to first audio byte received, or None."""
        if self.tts_first_chunk_sent is not None and self.tts_first_byte is not None:
            return _diff_ms(self.tts_first_chunk_sent, self.tts_first_byte)
        return _diff_ms(self.llm_first_token, self.first_audio_sent)

    @property
    def opener_ms(self) -> float | None:
        """Return signed (first_audio_sent - stt_final) in ms, or None."""
        return _signed_diff_ms(self.stt_final, self.first_audio_sent)

    @property
    def first_question_audio_ms(self) -> float | None:
        """Return signed (question_audio_started - end_of_speech) in ms, or None."""
        return _signed_diff_ms(self.end_of_speech, self.question_audio_started)

    @property
    def total_ms(self) -> float | None:
        """Return signed end-of-speech to first-audio-sent latency in ms, or None."""
        return _signed_diff_ms(self.end_of_speech, self.first_audio_sent)

    @property
    def processing_ms(self) -> float | None:
        """Return decision made to first audio frame sent duration in ms, or None."""
        return _diff_ms(self.decision_done, self.first_audio_sent)

    @property
    def turn_gap_ms(self) -> float | None:
        """Return last speech end to first audio sent duration in ms, or None."""
        return _signed_diff_ms(self.end_of_speech, self.first_audio_sent)

    def to_latency_payload(self) -> dict[str, str | float | None]:
        """Build the JSON-serializable server latency message."""
        return {
            "type": "latency",
            "stt_ms": self.stt_ms,
            "decision_ms": self.decision_ms,
            "processing_ms": self.processing_ms,
            "llm_ms": self.llm_ms,
            "llm_first_chunk_ms": self.llm_first_chunk_ms,
            "tts_ms": self.tts_ms,
            "opener_ms": self.opener_ms,
            "first_question_audio_ms": self.first_question_audio_ms,
            "total_ms": self.total_ms,
            "hold_ms": self.hold_ms,
            "grace_ms": self.grace_ms,
            "total_turn_ms": self.total_turn_ms,
            "fragments_count": self.fragments_count,
            "base_ms": self.base_ms,
            "turn_gap_ms": self.turn_gap_ms,
            "turn_kind": self.turn_kind,
        }

    def ms_since_stt_final(self, ts: float | None = None) -> float | None:
        """Return monotonic ms elapsed since stt_final, or None if unset."""
        target = time.monotonic() if ts is None else ts
        return _signed_diff_ms(self.stt_final, target)

    def to_question_latency_payload(
        self,
        debug: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Build the follow-up latency message emitted when question audio starts."""
        payload: dict[str, object] = {
            "type": "latency_question",
            "first_question_audio_ms": self.first_question_audio_ms,
        }
        if debug is not None:
            payload["debug"] = debug
        return payload
