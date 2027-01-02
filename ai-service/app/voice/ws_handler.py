import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, cast

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from app.builder.schemas import QuestionGraph
from app.config import Settings
from app.interview.controller import (
    ControllerSnapshot,
    Decision,
    InterviewController,
    load_interview_graph,
)
from app.interview.intents import count_informative_tokens
from app.interview.turn_taking import (
    APOLOGY_MAX_INFO_WORDS,
    BARE_REPEAT_WINDOW_S,
    PatienceStage,
    Regime,
    TurnAggregator,
    TurnPoll,
)
from app.providers import ChatMessage
from app.voice.answer_kind import is_non_answer
from app.voice.llm_client import LlmUnavailableError
from app.voice.openers import choose_opener
from app.voice.pcm_align import PcmSampleAligner
from app.voice.prompts import MAX_HISTORY_TURNS, build_messages
from app.voice.reply_parser import ChunkMode, ClauseChunker, ReplyParser, ReplyState
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE
from app.voice.speakable import polish_question_caption, to_caption_text, to_speakable
from app.voice.stt_stream import (
    InterimTranscript,
    SttSessionFactory,
    SttSessionProtocol,
    UtteranceComplete,
)
from app.voice.transcript_normalize import normalize_tech_transcript
from app.voice.tts_base import (
    TTS_CHANNELS,
    TTS_ENCODING,
    TTS_FIRST_AUDIO_TIMEOUT_SECONDS,
    TtsSession,
    TtsSessionFactory,
)
from app.voice.turn_timer import ChunkTiming, TurnKind, TurnTimer
from app.voice.ws_auth import UsedTokenStore, default_used_tokens, verify_ws_token

logger = logging.getLogger(__name__)

MAX_BINARY_FRAME_BYTES = 64 * 1024
MAX_TEXT_FRAME_BYTES = 4 * 1024
MAX_TURN_BUFFER_BYTES = 10 * 1024 * 1024
IDLE_TIMEOUT_SECONDS = 60.0
MAX_SESSION_SECONDS = 30.0 * 60.0
LLM_UNAVAILABLE_SPEECH = "Sorry, give me a second."
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Placeholder suggested_state until Probe Controller is added in T4.x.
_PLACEHOLDER_SUGGESTED_STATE: ReplyState = "CLARIFY"

_TtsKind = Literal["opener", "question", "fallback"]
_TtsItem = tuple[str, _TtsKind, ChunkTiming]
_PendingMetaItem = tuple[str, _TtsKind, ChunkTiming, int, bool]


class LlmStreamProtocol(Protocol):
    """Protocol for an active LLM stream after the first token arrives."""

    @property
    def model(self) -> str: ...
    def chunks(self) -> AsyncIterator[str]: ...
    async def aclose(self) -> None: ...


class LlmChainProtocol(Protocol):
    """Protocol for LLM failover chain injected into ws_handler."""

    async def start_stream(self, messages: list[ChatMessage]) -> LlmStreamProtocol: ...


class TimerSchedulerProtocol(Protocol):
    """Protocol for async delay scheduling (default: real asyncio.sleep)."""

    async def sleep(self, delay: float) -> None: ...


class _AsyncioTimerScheduler:
    async def sleep(self, delay: float) -> None:
        if delay > 0:
            await asyncio.sleep(delay)


default_timer_scheduler = _AsyncioTimerScheduler()


@dataclass(frozen=True)
class WsLimits:
    """Runtime limits for interview WebSocket sessions."""

    max_binary_frame_bytes: int = MAX_BINARY_FRAME_BYTES
    max_text_frame_bytes: int = MAX_TEXT_FRAME_BYTES
    max_turn_buffer_bytes: int = MAX_TURN_BUFFER_BYTES
    idle_timeout_seconds: float = IDLE_TIMEOUT_SECONDS
    max_session_seconds: float = MAX_SESSION_SECONDS


class ClientMessage(BaseModel):
    """Supported client JSON control frame."""

    type: Literal["start", "end_of_speech", "end", "barge_in", "speech_start", "playback_ended"]


class SessionRegistry:
    """Tracks active WebSocket sessions so each session_id has at most one connection."""

    def __init__(self) -> None:
        self._active: set[str] = set()
        self._lock = asyncio.Lock()

    async def acquire(self, session_id: str) -> bool:
        """Register session_id if inactive; return False if already active."""
        async with self._lock:
            if session_id in self._active:
                return False
            self._active.add(session_id)
            return True

    async def release(self, session_id: str) -> None:
        """Unregister session_id when its WebSocket closes."""
        async with self._lock:
            self._active.discard(session_id)

    def clear(self) -> None:
        """Clear all active sessions (intended for test isolation)."""
        self._active.clear()


default_session_registry = SessionRegistry()
default_ws_limits = WsLimits()


def _origin_matches(origin: str | None, expected_origin: str) -> bool:
    if origin is None:
        return False
    return origin.strip().rstrip("/") == expected_origin.strip().rstrip("/")


class _TurnMarks:
    """Mutable per-turn timing marks shared between receive loop and STT reader task."""

    def __init__(self) -> None:
        self.end_of_speech: float | None = None
        self.last_audio_ts: float | None = None

    def reset(self) -> None:
        self.end_of_speech = None
        self.last_audio_ts = None


@dataclass
class _ActiveTurn:
    """Tracks the currently running LLM+TTS turn so barge_in can cancel it cleanly."""

    task: asyncio.Task[None] | None = None
    llm_stream: LlmStreamProtocol | None = None
    barge_in_event: asyncio.Event = field(default_factory=asyncio.Event)
    audio_started: bool = False
    audio_bytes_sent: int = 0
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def reset_for_new_turn(self) -> None:
        self.llm_stream = None
        self.barge_in_event = asyncio.Event()
        self.audio_started = False
        self.audio_bytes_sent = 0


async def _send_json_locked(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    payload: dict[str, object],
) -> None:
    async with send_lock:
        await websocket.send_json(payload)


async def _send_bytes_locked(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    data: bytes,
) -> None:
    async with send_lock:
        await websocket.send_bytes(data)


async def _fail_stt_and_close(websocket: WebSocket, session_id: str) -> None:
    logger.info("ws_stt_unavailable session_id=%s", session_id)
    with suppress(Exception):
        await websocket.send_json({"type": "error", "code": "stt_unavailable"})
    with suppress(Exception):
        await websocket.close(code=1011)


async def _emit_reply_chunk(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    timer: TurnTimer,
    state: ReplyState,
    raw_chunk: str,
    reply_parts: list[str],
    chosen_opener: str,
) -> tuple[str | None, bool]:
    caption = to_caption_text(raw_chunk)
    if not caption:
        return None, False
    is_first_question = not reply_parts
    if is_first_question:
        timer.mark_llm_first_chunk()
        caption = polish_question_caption(chosen_opener, caption)
    reply_parts.append(caption)
    await _send_json_locked(
        websocket,
        send_lock,
        {"type": "reply_chunk", "text": caption, "state": state},
    )
    return (to_speakable(raw_chunk) or None), is_first_question


async def _cancel_active_turn(active_turn: _ActiveTurn) -> None:
    active_turn.barge_in_event.set()
    task = active_turn.task
    active_turn.task = None
    if task is not None and not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    llm_stream = active_turn.llm_stream
    active_turn.llm_stream = None
    if llm_stream is not None:
        with suppress(Exception):
            await llm_stream.aclose()


@dataclass
class _TtsRuntime:
    """Mutable TTS session state allowing Flux -> Aura fallback between chunks."""

    session: TtsSession | None = None
    fallback_factory: TtsSessionFactory | None = None
    fallback_used: bool = False
    first_audio_timeout_s: float = TTS_FIRST_AUDIO_TIMEOUT_SECONDS
    generation: int = 0


async def _switch_to_fallback_tts(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    session_id: str,
    tts_state: _TtsRuntime,
    reason: str,
) -> TtsSession | None:
    """Switch session TTS to the Aura fallback engine once; return new session or None."""
    if tts_state.fallback_used or tts_state.fallback_factory is None:
        return None
    tts_state.fallback_used = True
    old_session = tts_state.session
    tts_state.session = None
    if old_session is not None:
        with suppress(Exception):
            await old_session.close()
    logger.info("ws_tts_fallback_attempt session_id=%s reason=%s", session_id, reason)
    try:
        fb_session = tts_state.fallback_factory()
        await fb_session.connect()
    except Exception:
        logger.info("ws_tts_fallback_failed session_id=%s", session_id)
        return None
    tts_state.session = fb_session
    tts_state.generation += 1
    await _send_json_locked(
        websocket,
        send_lock,
        {"type": "warning", "code": "tts_fallback"},
    )
    logger.info("ws_tts_fallback_active session_id=%s reason=%s", session_id, reason)
    return fb_session


async def _tts_consumer(
    websocket: WebSocket,
    session_id: str,
    tts_state: _TtsRuntime,
    tts_queue: asyncio.Queue[_TtsItem | None],
    timer: TurnTimer,
    active_turn: _ActiveTurn,
    dev_timing_debug: bool,
    tts_pipelining: bool,
    clock: Callable[[], float] | None = None,
    on_first_audio: Callable[[float], None] | None = None,
) -> tuple[bool, bool]:
    """Send Speak+Flush (pipelined or sequential) and stream aligned PCM frames in FIFO order."""
    now_fn = clock if clock is not None else time.monotonic
    barge_in_event = active_turn.barge_in_event
    send_lock = active_turn.send_lock
    tts_send_lock = asyncio.Lock()
    pending_meta: asyncio.Queue[_PendingMetaItem | None] = asyncio.Queue()
    chunk_done_event = asyncio.Event()
    chunk_done_event.set()
    aligner = PcmSampleAligner()
    tts_failed = False
    sent_first_chunk = False
    question_audio_emitted = False
    audio_frames_sent = 0
    audio_bytes_sent = 0
    last_frame_ts: float | None = None
    max_frame_gap_ms = 0.0
    fallback_switches = 0
    initial_reconnects = tts_state.session.reconnect_count if tts_state.session is not None else 0
    opener_timing: ChunkTiming | None = None
    question_timing: ChunkTiming | None = None

    def _build_counters() -> dict[str, int | float]:
        current_reconnects = (
            tts_state.session.reconnect_count if tts_state.session is not None else 0
        )
        return {
            "frames_forwarded": audio_frames_sent,
            "bytes_forwarded": audio_bytes_sent,
            "odd_frames_from_provider": aligner.odd_input_frames,
            "dropped_odd_bytes": aligner.dropped_bytes,
            "max_frame_gap_ms": round(max_frame_gap_ms, 2),
            "tts_reconnects": max(0, current_reconnects - initial_reconnects),
            "fallback_switches": fallback_switches,
        }

    def _build_debug(current_q_timing: ChunkTiming) -> dict[str, object]:
        return {
            "opener": opener_timing.to_dict() if opener_timing is not None else {},
            "question": current_q_timing.to_dict(),
            "counters": _build_counters(),
        }

    async def _sender() -> None:
        nonlocal sent_first_chunk
        try:
            while True:
                item = await tts_queue.get()
                if item is None:
                    pending_meta.put_nowait(None)
                    break
                chunk, kind, timing = item
                if not tts_pipelining:
                    await chunk_done_event.wait()
                    chunk_done_event.clear()
                if tts_failed or barge_in_event.is_set():
                    pending_meta.put_nowait((chunk, kind, timing, -1, False))
                    if not tts_pipelining:
                        chunk_done_event.set()
                    continue

                async with tts_send_lock:
                    session = tts_state.session
                    gen = tts_state.generation
                    if session is None or tts_failed or barge_in_event.is_set():
                        pending_meta.put_nowait((chunk, kind, timing, gen, False))
                        continue

                    if not sent_first_chunk:
                        sent_first_chunk = True
                        timer.mark_tts_first_chunk_sent()

                    try:
                        timing.sent_to_tts = timer.ms_since_stt_final()
                        await session.send_speak(chunk)
                        pending_meta.put_nowait((chunk, kind, timing, gen, True))
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.info("ws_tts_send_failed session_id=%s kind=%s", session_id, kind)
                        pending_meta.put_nowait((chunk, kind, timing, gen, False))
        except asyncio.CancelledError:
            raise

    sender_task = asyncio.create_task(_sender())
    try:
        while True:
            meta_item = await pending_meta.get()
            if meta_item is None:
                break
            chunk, kind, timing, sent_gen, was_sent = meta_item
            if kind == "opener":
                opener_timing = timing
            elif kind == "question" and question_timing is None:
                question_timing = timing

            if tts_failed or barge_in_event.is_set() or tts_state.session is None:
                chunk_done_event.set()
                continue

            for attempt in range(2):
                session = tts_state.session
                if barge_in_event.is_set():
                    break
                need_send = (not was_sent) or (sent_gen != tts_state.generation)
                chunk_yielded_audio = False
                try:
                    if need_send:
                        async with tts_send_lock:
                            current = tts_state.session
                            if barge_in_event.is_set():
                                break
                            timing.sent_to_tts = timer.ms_since_stt_final()
                            await current.send_speak(chunk)
                            session = current
                            sent_gen = tts_state.generation
                            was_sent = True

                    stream_iter = session.recv_chunk().__aiter__()
                    while True:
                        if not chunk_yielded_audio:
                            try:
                                raw_frame = await asyncio.wait_for(
                                    stream_iter.__anext__(),
                                    timeout=tts_state.first_audio_timeout_s,
                                )
                            except StopAsyncIteration:
                                break
                        else:
                            try:
                                raw_frame = await stream_iter.__anext__()
                            except StopAsyncIteration:
                                break

                        if barge_in_event.is_set():
                            break
                        if not raw_frame:
                            continue

                        now_ts = time.monotonic()
                        if last_frame_ts is not None:
                            gap_ms = (now_ts - last_frame_ts) * 1000.0
                            if gap_ms > max_frame_gap_ms:
                                max_frame_gap_ms = gap_ms
                        last_frame_ts = now_ts

                        pcm_frame = aligner.push(raw_frame)
                        if not pcm_frame:
                            continue

                        chunk_yielded_audio = True
                        if timing.tts_first_byte is None:
                            timing.tts_first_byte = timer.ms_since_stt_final()
                        is_first_turn_frame = not active_turn.audio_started
                        is_first_question_frame = kind == "question" and not question_audio_emitted

                        if is_first_turn_frame:
                            active_turn.audio_started = True
                            timer.mark_tts_first_byte(now_fn())
                            if is_first_question_frame:
                                question_audio_emitted = True
                                timer.mark_question_audio_started(now_fn())
                            await _send_json_locked(
                                websocket,
                                send_lock,
                                {
                                    "type": "audio_start",
                                    "encoding": TTS_ENCODING,
                                    "sample_rate": session.sample_rate,
                                    "channels": TTS_CHANNELS,
                                },
                            )
                            await _send_json_locked(
                                websocket,
                                send_lock,
                                {"type": "status", "state": "speaking"},
                            )
                            first_ts = now_fn()
                            timer.mark_first_audio_sent(first_ts)
                            if on_first_audio is not None:
                                on_first_audio(first_ts)
                            await _send_bytes_locked(websocket, send_lock, pcm_frame)
                            audio_frames_sent += 1
                            audio_bytes_sent += len(pcm_frame)
                            active_turn.audio_bytes_sent = audio_bytes_sent
                            await _send_json_locked(
                                websocket,
                                send_lock,
                                cast(dict[str, object], timer.to_latency_payload()),
                            )
                            if is_first_question_frame:
                                debug_payload = _build_debug(timing) if dev_timing_debug else None
                                await _send_json_locked(
                                    websocket,
                                    send_lock,
                                    timer.to_question_latency_payload(debug=debug_payload),
                                )
                        elif is_first_question_frame:
                            question_audio_emitted = True
                            timer.mark_question_audio_started()
                            await _send_bytes_locked(websocket, send_lock, pcm_frame)
                            audio_frames_sent += 1
                            audio_bytes_sent += len(pcm_frame)
                            active_turn.audio_bytes_sent = audio_bytes_sent
                            debug_payload = _build_debug(timing) if dev_timing_debug else None
                            await _send_json_locked(
                                websocket,
                                send_lock,
                                timer.to_question_latency_payload(debug=debug_payload),
                            )
                        else:
                            await _send_bytes_locked(websocket, send_lock, pcm_frame)
                            audio_frames_sent += 1
                            audio_bytes_sent += len(pcm_frame)
                            active_turn.audio_bytes_sent = audio_bytes_sent
                    aligner.flush()
                    if not barge_in_event.is_set():
                        timing.tts_done = timer.ms_since_stt_final()
                    break
                except asyncio.CancelledError:
                    raise
                except TimeoutError:
                    reason = "first_audio_timeout"
                    if attempt == 0 and not chunk_yielded_audio:
                        async with tts_send_lock:
                            fb = await _switch_to_fallback_tts(
                                websocket, send_lock, session_id, tts_state, reason
                            )
                            if fb is not None:
                                fallback_switches += 1
                                timing.sent_to_tts = timer.ms_since_stt_final()
                                await fb.send_speak(chunk)
                                sent_gen = tts_state.generation
                                was_sent = True
                                continue
                    tts_failed = True
                    logger.info("ws_tts_unavailable session_id=%s reason=%s", session_id, reason)
                    with suppress(Exception):
                        await _send_json_locked(
                            websocket,
                            send_lock,
                            {"type": "error", "code": "tts_unavailable"},
                        )
                    break
                except Exception:
                    reason = "stream_error"
                    if not chunk_yielded_audio and attempt == 0:
                        async with tts_send_lock:
                            fb = await _switch_to_fallback_tts(
                                websocket, send_lock, session_id, tts_state, reason
                            )
                            if fb is not None:
                                fallback_switches += 1
                                timing.sent_to_tts = timer.ms_since_stt_final()
                                await fb.send_speak(chunk)
                                sent_gen = tts_state.generation
                                was_sent = True
                                continue
                    if chunk_yielded_audio:
                        # Never switch mid-chunk; swap to Aura for subsequent chunks only.
                        async with tts_send_lock:
                            fb = await _switch_to_fallback_tts(
                                websocket, send_lock, session_id, tts_state, "mid_chunk_error"
                            )
                            if fb is not None:
                                fallback_switches += 1
                        if fb is not None:
                            break
                    tts_failed = True
                    logger.info("ws_tts_unavailable session_id=%s reason=%s", session_id, reason)
                    with suppress(Exception):
                        await _send_json_locked(
                            websocket,
                            send_lock,
                            {"type": "error", "code": "tts_unavailable"},
                        )
                    break
            chunk_done_event.set()
    finally:
        chunk_done_event.set()
        if not sender_task.done():
            sender_task.cancel()
        with suppress(asyncio.CancelledError):
            await sender_task

    aligner.flush()
    counters = _build_counters()
    if dev_timing_debug:
        logger.info(
            "ws_tts_timing_debug session_id=%s opener=%s question=%s",
            session_id,
            opener_timing.to_dict() if opener_timing is not None else None,
            question_timing.to_dict() if question_timing is not None else None,
        )
    logger.info(
        "ws_tts_turn_done session_id=%s frames=%d bytes=%d odd_frames=%d "
        "dropped_bytes=%d max_gap_ms=%.2f reconnects=%d fallbacks=%d "
        "failed=%s fallback=%s pipelining=%s",
        session_id,
        counters["frames_forwarded"],
        counters["bytes_forwarded"],
        counters["odd_frames_from_provider"],
        counters["dropped_odd_bytes"],
        counters["max_frame_gap_ms"],
        counters["tts_reconnects"],
        counters["fallback_switches"],
        tts_failed,
        tts_state.fallback_used,
        tts_pipelining,
    )
    return active_turn.audio_started, tts_failed


async def _run_llm_turn(
    websocket: WebSocket,
    session_id: str,
    candidate_text: str,
    timer: TurnTimer,
    llm_chain: LlmChainProtocol,
    tts_state: _TtsRuntime,
    active_turn: _ActiveTurn,
    history: list[ChatMessage],
    opener_history: list[str],
    max_reply_words: int,
    chunk_mode: ChunkMode = "sentence",
    dev_timing_debug: bool = False,
    tts_pipelining: bool = True,
) -> None:
    """Run opener-first pipelined TTS in parallel with the streaming LLM reply turn."""
    send_lock = active_turn.send_lock
    barge_in_event = active_turn.barge_in_event
    chosen_opener = ""

    tts_queue: asyncio.Queue[_TtsItem | None] | None = None
    tts_task: asyncio.Task[tuple[bool, bool]] | None = None
    buffering_tts = False
    buffered_tts_parts: list[str] = []

    if tts_state.session is not None:
        chosen_opener = choose_opener(_PLACEHOLDER_SUGGESTED_STATE, opener_history)
        opener_history.append(chosen_opener)
        if len(opener_history) > MAX_HISTORY_TURNS:
            del opener_history[: len(opener_history) - MAX_HISTORY_TURNS]

        tts_queue = asyncio.Queue()
        buffering_tts = not tts_state.session.flush_budget.can_flush()
        tts_task = asyncio.create_task(
            _tts_consumer(
                websocket=websocket,
                session_id=session_id,
                tts_state=tts_state,
                tts_queue=tts_queue,
                timer=timer,
                active_turn=active_turn,
                dev_timing_debug=dev_timing_debug,
                tts_pipelining=tts_pipelining,
            )
        )
        if chosen_opener:
            opener_timing = ChunkTiming(chunk_ready=timer.ms_since_stt_final())
            await _send_json_locked(
                websocket,
                send_lock,
                {
                    "type": "reply_chunk",
                    "text": chosen_opener,
                    "state": _PLACEHOLDER_SUGGESTED_STATE,
                    "kind": "opener",
                },
            )
            tts_queue.put_nowait((chosen_opener, "opener", opener_timing))

    messages = build_messages(
        node=SAMPLE_WEBHOOK_NODE,
        suggested_state=_PLACEHOLDER_SUGGESTED_STATE,
        history=history,
        candidate_answer=candidate_text,
        non_answer=is_non_answer(candidate_text),
    )
    try:
        stream = await llm_chain.start_stream(messages)
    except asyncio.CancelledError:
        if tts_task is not None and not tts_task.done():
            tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task
        raise
    except (LlmUnavailableError, Exception):
        logger.info("ws_llm_unavailable session_id=%s", session_id)
        if tts_queue is not None and tts_task is not None and not barge_in_event.is_set():
            fallback_timing = ChunkTiming(chunk_ready=timer.ms_since_stt_final())
            tts_queue.put_nowait((LLM_UNAVAILABLE_SPEECH, "fallback", fallback_timing))
            tts_queue.put_nowait(None)
            with suppress(Exception):
                await tts_task
        if barge_in_event.is_set():
            return
        await _send_json_locked(
            websocket,
            send_lock,
            {"type": "error", "code": "llm_unavailable"},
        )
        if active_turn.audio_started:
            await _send_json_locked(websocket, send_lock, {"type": "audio_end"})
        await _send_json_locked(
            websocket,
            send_lock,
            {"type": "status", "state": "listening"},
        )
        return

    active_turn.llm_stream = stream
    timer.mark_llm_first_token()
    parser = ReplyParser(suggested_state=_PLACEHOLDER_SUGGESTED_STATE)
    chunker = ClauseChunker(max_words=max_reply_words, mode=chunk_mode)
    reply_parts: list[str] = []
    chunk_count = 0

    async def _dispatch_chunk(state: ReplyState, raw_chunk: str) -> None:
        nonlocal chunk_count, buffering_tts
        ready_ms = timer.ms_since_stt_final()
        speakable, _ = await _emit_reply_chunk(
            websocket,
            send_lock,
            timer,
            state,
            raw_chunk,
            reply_parts,
            chosen_opener,
        )
        if speakable is None:
            return
        chunk_count += 1
        if tts_queue is None or tts_state.session is None:
            return
        if not buffering_tts and not tts_state.session.flush_budget.can_flush():
            buffering_tts = True
            logger.info("ws_tts_flush_budget_buffering session_id=%s", session_id)
        if buffering_tts:
            buffered_tts_parts.append(speakable)
        else:
            tts_queue.put_nowait((speakable, "question", ChunkTiming(chunk_ready=ready_ms)))

    try:
        async for delta in stream.chunks():
            if barge_in_event.is_set():
                break
            parsed_text = parser.feed(delta)
            if parsed_text:
                state = parser.state or _PLACEHOLDER_SUGGESTED_STATE
                for chunk in chunker.feed(parsed_text):
                    await _dispatch_chunk(state, chunk)
            if chunker.reached_limit:
                await stream.aclose()
                break

        if not barge_in_event.is_set() and not chunker.reached_limit:
            tail = parser.flush()
            state = parser.state or _PLACEHOLDER_SUGGESTED_STATE
            if tail:
                for chunk in chunker.feed(tail):
                    await _dispatch_chunk(state, chunk)
            for chunk in chunker.flush():
                await _dispatch_chunk(state, chunk)

        if tts_queue is not None and not barge_in_event.is_set():
            if buffered_tts_parts:
                tts_queue.put_nowait(
                    (
                        " ".join(buffered_tts_parts),
                        "question",
                        ChunkTiming(chunk_ready=timer.ms_since_stt_final()),
                    )
                )
                buffered_tts_parts.clear()
            tts_queue.put_nowait(None)

        if tts_task is not None:
            await tts_task
    except asyncio.CancelledError:
        if tts_task is not None and not tts_task.done():
            tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task
        raise
    except Exception:
        logger.info("ws_llm_stream_interrupted session_id=%s model=%s", session_id, stream.model)
        if tts_task is not None and not tts_task.done():
            if tts_queue is not None:
                if buffered_tts_parts:
                    tts_queue.put_nowait(
                        (
                            " ".join(buffered_tts_parts),
                            "question",
                            ChunkTiming(chunk_ready=timer.ms_since_stt_final()),
                        )
                    )
                    buffered_tts_parts.clear()
                tts_queue.put_nowait(None)
            with suppress(Exception):
                await tts_task
    finally:
        active_turn.llm_stream = None
        await stream.aclose()

    if barge_in_event.is_set():
        return

    final_state = parser.state or _PLACEHOLDER_SUGGESTED_STATE
    logger.info(
        "ws_reply_done session_id=%s model=%s state=%s chunks=%d llm_ms=%s "
        "llm_first_chunk_ms=%s tts_ms=%s opener_ms=%s first_question_audio_ms=%s total_ms=%s",
        session_id,
        stream.model,
        final_state,
        chunk_count,
        timer.llm_ms,
        timer.llm_first_chunk_ms,
        timer.tts_ms,
        timer.opener_ms,
        timer.first_question_audio_ms,
        timer.total_ms,
    )
    await _send_json_locked(
        websocket,
        send_lock,
        {"type": "reply_done", "model": stream.model},
    )
    if active_turn.audio_started:
        await _send_json_locked(websocket, send_lock, {"type": "audio_end"})
    else:
        await _send_json_locked(
            websocket,
            send_lock,
            cast(dict[str, object], timer.to_latency_payload()),
        )
    await _send_json_locked(
        websocket,
        send_lock,
        {"type": "status", "state": "listening"},
    )

    reply_text = " ".join(reply_parts).strip()
    if reply_text:
        combined = f"{chosen_opener} {reply_text}".strip() if chosen_opener else reply_text
        history.append(ChatMessage(role="user", content=candidate_text))
        history.append(ChatMessage(role="assistant", content=f"{final_state}|{combined}"))
        if len(history) > MAX_HISTORY_TURNS:
            del history[: len(history) - MAX_HISTORY_TURNS]


def _decision_turn_kind(decision: Decision) -> TurnKind:
    if decision.reason in ("patience_nudge1", "patience_nudge2", "silence_nudge"):
        return "nudge"
    if decision.kind == "apology":
        return "apology"
    if decision.reason.startswith(("patience_move_on", "silence_give_up")):
        return "move_on"
    if decision.kind == "ack_thinking":
        return "ack"
    if decision.kind == "repeat":
        return "repeat"
    if decision.kind == "confirm_end":
        return "confirm"
    return "answer"


def _decision_state_payload(
    decision: Decision,
    *,
    waiting_for: Literal["continuation", "answer"] | None = None,
    hold_ms: float | None = None,
    total_turn_ms: float | None = None,
    fragments_count: int | None = None,
    completeness: str | None = None,
    patience_stage: PatienceStage = "none",
    regime: Regime = "no_answer",
    silence_ms: int | None = None,
    next_action_in_ms: int | None = None,
    rollbacks: int = 0,
    base_ms: int | None = None,
) -> dict[str, object]:
    return {
        "type": "interview_state",
        "node_index": decision.node_index,
        "node_total": decision.node_total,
        "node_id": decision.node_id,
        "phase": decision.phase,
        "probe_state": decision.probe_type,
        "probes_used": decision.probes_used,
        "coverage": decision.coverage,
        "signals_hit": decision.signals_hit,
        "signals_total": decision.signals_total,
        "time_left_s": decision.time_left_s,
        "reason": decision.reason,
        "tone": decision.tone,
        "waiting_for": waiting_for,
        "hold_ms": hold_ms,
        "total_turn_ms": total_turn_ms,
        "fragments_count": fragments_count,
        "completeness": completeness,
        "patience_stage": patience_stage,
        "regime": regime,
        "silence_ms": silence_ms,
        "next_action_in_ms": next_action_in_ms,
        "rollbacks": rollbacks,
        "base_ms": base_ms,
    }


PLAYBACK_END_FALLBACK_GRACE_S = 2.0


class _EngineTurnCoordinator:
    """Coordinates two-regime TurnAggregator, adaptive base_ms, and rollback/apology."""

    def __init__(
        self,
        websocket: WebSocket,
        session_id: str,
        settings: Settings,
        controller: InterviewController,
        tts_state: _TtsRuntime,
        active_turn: _ActiveTurn,
        turn_log_path: Path | None,
        clock: Callable[[], float],
        scheduler: TimerSchedulerProtocol,
    ) -> None:
        self.websocket = websocket
        self.session_id = session_id
        self.settings = settings
        self.controller = controller
        self.tts_state = tts_state
        self.active_turn = active_turn
        self.turn_log_path = turn_log_path
        self.clock = clock
        self.scheduler = scheduler
        self.aggregator = TurnAggregator(
            settings,
            clock=clock,
            pending_confirm_end_fn=lambda: controller.pending_confirm_end,
            peek_coverage_fn=controller.peek_coverage,
        )
        self.agg_task: asyncio.Task[None] | None = None
        self.fallback_task: asyncio.Task[None] | None = None
        self.last_eos_ts: float | None = None
        self.last_decision: Decision | None = None
        self.prev_snapshot: ControllerSnapshot | None = None
        self.prev_merged_text: str = ""
        self.prev_first_audio_ts: float | None = None
        self.prev_node_key: str | None = None
        self.rollbacks_on_question: int = 0
        self.apology_pending: bool = False
        self.closed = False

    def cancel_silence_timers(self) -> None:
        task = self.fallback_task
        self.fallback_task = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def cancel_agg_timer(self) -> None:
        task = self.agg_task
        self.agg_task = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def cancel_all(self) -> None:
        self.cancel_silence_timers()
        self.cancel_agg_timer()
        self.aggregator.reset()

    def close(self) -> None:
        self.closed = True
        self.cancel_silence_timers()
        self.cancel_agg_timer()
        self.aggregator.reset()

    def _can_rollback(self, now: float) -> bool:
        return (
            self.prev_snapshot is not None
            and self.prev_first_audio_ts is not None
            and self.rollbacks_on_question < self.settings.interview_max_rollbacks_per_question
            and (now - self.prev_first_audio_ts)
            <= self.settings.interview_continuation_window_s + 1e-9
        )

    def _schedule_agg_poll(self, deadline: float | None) -> None:
        self.cancel_agg_timer()
        if self.closed or deadline is None:
            return
        delay = max(0.0, deadline - self.clock())

        async def _wait_and_poll() -> None:
            try:
                if delay > 0:
                    await self.scheduler.sleep(delay)
                if self.closed:
                    return
                self.agg_task = None
                await self.poll_and_dispatch()
            except asyncio.CancelledError:
                return

        self.agg_task = asyncio.create_task(_wait_and_poll())

    def arm_playback_fallback(self, audio_bytes: int, sample_rate: int) -> None:
        """Start no-answer ladder within 2 s of estimated audio end if playback_ended missing."""
        self.cancel_silence_timers()
        if self.closed or self.controller.phase == "done":
            return
        if audio_bytes <= 0:
            self.start_silence_escalation()
            return
        bytes_per_s = max(1, sample_rate * 2)
        est_s = float(audio_bytes) / bytes_per_s
        fallback_delay_s = min(PLAYBACK_END_FALLBACK_GRACE_S, est_s) + PLAYBACK_END_FALLBACK_GRACE_S

        async def _fallback() -> None:
            try:
                await self.scheduler.sleep(fallback_delay_s)
                if self.closed or self.aggregator.is_holding:
                    return
                self.fallback_task = None
                self.start_silence_escalation()
            except asyncio.CancelledError:
                return

        self.fallback_task = asyncio.create_task(_fallback())

    def start_silence_escalation(self) -> None:
        """Mark interviewer finished and start no-answer ladder (nudge1 -> nudge2 -> move_on)."""
        self.cancel_silence_timers()
        if self.closed or self.controller.phase == "done" or self.aggregator.is_holding:
            return
        now = self.clock()
        self.aggregator.note_interviewer_finished(now=now)
        poll = self.aggregator.poll(now=now)
        if poll.deadline is not None:
            self._schedule_agg_poll(poll.deadline)

    def _record_dev_log(
        self,
        decision: Decision,
        *,
        completeness: str | None = None,
        hold_ms: float | None = None,
        grace_ms: float | None = None,
        total_turn_ms: float | None = None,
        fragments_count: int = 1,
        turn_gap_ms: float | None = None,
    ) -> None:
        if self.turn_log_path is None or not self.controller.turns:
            return
        last_turn = self.controller.turns[-1]
        _append_dev_turn_log(
            self.turn_log_path,
            turn_index=last_turn.index,
            node_id=last_turn.node_id,
            intent=last_turn.intent,
            answer_text=last_turn.answer_text,
            decision=decision,
            expected_signals=self.controller.expected_signals_for(last_turn.node_id),
            completeness=completeness,
            hold_ms=hold_ms,
            grace_ms=grace_ms,
            total_turn_ms=total_turn_ms,
            base_ms=self.aggregator.base_ms,
            fragments_count=fragments_count,
            turn_gap_ms=turn_gap_ms,
        )

    async def launch_decision(
        self,
        decision: Decision,
        *,
        timer: TurnTimer,
        rearm_silence: bool,
        waiting_for: Literal["continuation", "answer"] | None,
        hold_ms: float | None = None,
        total_turn_ms: float | None = None,
        completeness: str | None = None,
        patience_stage: PatienceStage = "none",
        regime: Regime = "no_answer",
        silence_ms: int | None = None,
        next_action_in_ms: int | None = None,
        log_turn: bool = False,
        fragments_count: int = 1,
        track_first_audio: bool = False,
    ) -> None:
        if decision.kind not in ("ack_thinking", "nudge", "apology"):
            self.last_decision = decision
        timer.base_ms = self.aggregator.base_ms
        timer.turn_kind = _decision_turn_kind(decision)
        await _cancel_active_turn(self.active_turn)
        self.active_turn.reset_for_new_turn()
        coordinator = self if rearm_silence else None
        log_cb: Callable[[float | None], None] | None = None
        if log_turn and self.turn_log_path is not None:

            def _write_log(gap_ms: float | None) -> None:
                self._record_dev_log(
                    decision,
                    completeness=completeness,
                    hold_ms=timer.hold_ms,
                    grace_ms=timer.grace_ms,
                    total_turn_ms=timer.total_turn_ms,
                    fragments_count=fragments_count,
                    turn_gap_ms=gap_ms,
                )

            log_cb = _write_log

        first_audio_cb: Callable[[float], None] | None = None
        if track_first_audio:

            def _on_first_audio(ts: float) -> None:
                self.prev_first_audio_ts = ts

            first_audio_cb = _on_first_audio

        task = asyncio.create_task(
            _run_engine_turn(
                websocket=self.websocket,
                session_id=self.session_id,
                decision=decision,
                controller=self.controller,
                timer=timer,
                tts_state=self.tts_state,
                active_turn=self.active_turn,
                dev_timing_debug=self.settings.dev_timing_debug,
                tts_pipelining=self.settings.tts_pipelining,
                waiting_for=waiting_for,
                hold_ms=hold_ms,
                total_turn_ms=total_turn_ms,
                fragments_count=fragments_count,
                completeness=completeness,
                patience_stage=patience_stage,
                regime=regime,
                silence_ms=silence_ms,
                next_action_in_ms=next_action_in_ms,
                rollbacks=self.rollbacks_on_question,
                base_ms=self.aggregator.base_ms,
                coordinator=coordinator,
                clock=self.clock,
                on_turn_logged=log_cb,
                on_first_audio=first_audio_cb,
            )
        )
        self.active_turn.task = task

    async def _emit_waiting_state(
        self,
        poll: TurnPoll,
        *,
        reason_override: str | None = None,
    ) -> None:
        if self.last_decision is None:
            return
        dec = (
            self.last_decision.model_copy(update={"reason": reason_override})
            if reason_override is not None
            else self.last_decision
        )
        comp_kind = poll.assessment.kind if poll.assessment is not None else None
        await _send_json_locked(
            self.websocket,
            self.active_turn.send_lock,
            _decision_state_payload(
                dec,
                waiting_for="continuation",
                hold_ms=poll.held_ms,
                total_turn_ms=poll.total_turn_ms,
                fragments_count=poll.fragments_count,
                completeness=comp_kind,
                patience_stage=poll.patience_stage,
                regime=poll.regime,
                silence_ms=poll.silence_ms,
                next_action_in_ms=poll.next_action_in_ms,
                rollbacks=self.rollbacks_on_question,
                base_ms=self.aggregator.base_ms,
            ),
        )

    async def _perform_rollback(self, now: float) -> None:
        assert self.prev_snapshot is not None
        self.controller.restore(self.prev_snapshot)
        self.rollbacks_on_question += 1
        self.aggregator.record_rollback()
        self.apology_pending = True
        self.aggregator.reopen(self.prev_merged_text, now=now)
        logger.info(
            "ws_rollback_continuation session_id=%s rollbacks=%d base_ms=%d",
            self.session_id,
            self.rollbacks_on_question,
            self.aggregator.base_ms,
        )
        poll = self.aggregator.poll(now=now)
        await self._emit_waiting_state(poll, reason_override="rollback_continuation")

    async def handle_barge_in(self) -> bool:
        """Handle barge_in; returns True when the interrupted decision was rolled back."""
        self.cancel_silence_timers()
        self.cancel_agg_timer()
        now = self.clock()
        if self._can_rollback(now):
            await self._perform_rollback(now)
            return True
        self.apology_pending = False
        self.aggregator.reset()
        return False

    async def on_speech_start(self) -> bool:
        """Handle speech_start; returns True when it triggered a rollback."""
        self.cancel_silence_timers()
        self.cancel_agg_timer()
        now = self.clock()
        if not self.aggregator.is_holding and self._can_rollback(now):
            await self._perform_rollback(now)
            return True
        self.aggregator.on_speech_start(now=now)
        if self.aggregator.is_holding:
            poll = self.aggregator.poll(now=now)
            if poll.state == "holding":
                await self._emit_waiting_state(poll)
                self._schedule_agg_poll(poll.deadline)
            elif poll.state == "ready":
                await self._dispatch_ready(poll, now)
        return False

    async def on_interim(self) -> None:
        self.cancel_silence_timers()
        self.cancel_agg_timer()
        now = self.clock()
        self.aggregator.on_interim(now=now)
        if self.aggregator.is_holding:
            poll = self.aggregator.poll(now=now)
            if poll.state == "holding":
                self._schedule_agg_poll(poll.deadline)
            elif poll.state == "ready":
                await self._dispatch_ready(poll, now)

    async def on_fragment(self, normalized_text: str, eos_ts: float | None) -> None:
        self.cancel_silence_timers()
        self.cancel_agg_timer()
        now = self.clock()
        self.last_eos_ts = eos_ts if eos_ts is not None else now
        self.aggregator.add_fragment(
            normalized_text,
            now=now,
            eos_arrival_ts=self.last_eos_ts,
        )

        # Short interruption after rollback ("sorry", "wait", "i wasn't done"):
        # wait APOLOGY_AFTER_MS of silence before speaking the apology.
        if self.apology_pending and self.aggregator.is_reopened:
            new_part = self.aggregator.new_text
            if new_part and count_informative_tokens(new_part) <= APOLOGY_MAX_INFO_WORDS:
                self.aggregator.schedule_delayed_apology(
                    now=now, eos_arrival_ts=self.last_eos_ts
                )
                poll_ap = self.aggregator.poll(now=now)
                await self._emit_waiting_state(poll_ap)
                self._schedule_agg_poll(poll_ap.deadline)
                return

        await self.poll_and_dispatch()

    async def poll_and_dispatch(self) -> None:
        now = self.clock()
        poll = self.aggregator.poll(now=now)
        if poll.state == "idle":
            return

        if poll.next_event == "apology":
            self.apology_pending = False
            apology_dec = self.controller.apology_decision(now=now)
            self.aggregator.keep_open_after_apology(now=now)
            after_poll = self.aggregator.poll(now=now)
            await self.launch_decision(
                apology_dec,
                timer=TurnTimer(),
                rearm_silence=False,
                waiting_for="continuation",
                hold_ms=after_poll.held_ms,
                total_turn_ms=after_poll.total_turn_ms,
                fragments_count=after_poll.fragments_count,
                completeness=(
                    after_poll.assessment.kind if after_poll.assessment is not None else "empty"
                ),
                patience_stage="none",
                regime=after_poll.regime,
                silence_ms=after_poll.silence_ms,
                next_action_in_ms=after_poll.next_action_in_ms,
            )
            self._schedule_agg_poll(after_poll.deadline)
            return

        if poll.ack_thinking:
            ack_dec = self.controller.ack_thinking(now=now)
            await self.launch_decision(
                ack_dec,
                timer=TurnTimer(),
                rearm_silence=False,
                waiting_for="continuation",
                hold_ms=poll.held_ms,
                total_turn_ms=poll.total_turn_ms,
                fragments_count=poll.fragments_count,
                completeness="thinking",
                patience_stage=poll.patience_stage,
                regime=poll.regime,
                silence_ms=poll.silence_ms,
                next_action_in_ms=poll.next_action_in_ms,
            )

        if poll.next_event in ("nudge1", "nudge2") and poll.state == "holding":
            nudge_dec = self.controller.on_patience_event(
                poll.next_event, poll.merged_text, now=now
            )
            if nudge_dec is not None:
                await self.launch_decision(
                    nudge_dec,
                    timer=TurnTimer(),
                    rearm_silence=False,
                    waiting_for="continuation",
                    hold_ms=poll.held_ms,
                    total_turn_ms=poll.total_turn_ms,
                    fragments_count=poll.fragments_count,
                    completeness=(
                        poll.assessment.kind if poll.assessment is not None else "empty"
                    ),
                    patience_stage=poll.patience_stage,
                    regime="no_answer",
                    silence_ms=poll.silence_ms,
                    next_action_in_ms=poll.next_action_in_ms,
                )
            self._schedule_agg_poll(poll.deadline)
            return

        if poll.state == "holding":
            if not poll.ack_thinking:
                await self._emit_waiting_state(poll)
            self._schedule_agg_poll(poll.deadline)
            return

        await self._dispatch_ready(poll, now)

    async def _dispatch_ready(self, poll: TurnPoll, now: float) -> None:
        self.cancel_agg_timer()
        timer = TurnTimer()
        if poll.t_end_est is not None:
            timer.mark_end_of_speech(poll.t_end_est)
        elif self.last_eos_ts is not None:
            timer.mark_end_of_speech(self.last_eos_ts)
        timer.mark_stt_final(poll.last_fragment_ts if poll.last_fragment_ts is not None else now)
        timer.hold_ms = poll.held_ms
        timer.grace_ms = poll.held_ms
        timer.total_turn_ms = poll.total_turn_ms
        timer.fragments_count = poll.fragments_count
        self.last_eos_ts = None

        await _send_json_locked(
            self.websocket,
            self.active_turn.send_lock,
            {"type": "status", "state": "thinking"},
        )

        # No-answer move_on -> silence non-answer per ladder.
        if poll.next_event == "move_on":
            self.apology_pending = False
            decision = self.controller.on_patience_event("move_on", poll.merged_text, now=now)
            if decision is None:
                return
            self.aggregator.record_clean_decision()
            timer.mark_decision_done(self.clock())
            rearm = decision.kind not in ("close", "ack_thinking")
            await self.launch_decision(
                decision,
                timer=timer,
                rearm_silence=rearm,
                waiting_for="answer" if rearm else None,
                hold_ms=poll.held_ms,
                total_turn_ms=poll.total_turn_ms,
                completeness=(poll.assessment.kind if poll.assessment is not None else "empty"),
                patience_stage="move_on",
                regime="no_answer",
                silence_ms=poll.silence_ms,
                next_action_in_ms=0,
                log_turn=True,
                fragments_count=poll.fragments_count,
            )
            return

        was_apology_cont = self.apology_pending and poll.is_reopened
        self.apology_pending = False
        since_ended = self.aggregator.seconds_since_interviewer_ended(now)
        allow_bare_rep = since_ended is not None and since_ended <= BARE_REPEAT_WINDOW_S

        snap = self.controller.snapshot()
        decision = self.controller.on_answer(
            poll.merged_text,
            now=now,
            force_answer_closed=poll.thinking_with_content,
            allow_bare_repeat=allow_bare_rep,
        )
        new_node_key = f"{decision.node_id}:{decision.probes_used}"
        if was_apology_cont:
            decision = self.controller.prefix_with_interrupt_apology(decision)
            # Keep rollback eligibility if rollbacks_on_question < MAX.
            self.prev_first_audio_ts = None
        else:
            if decision.kind not in ("repeat", "nudge", "ack_thinking", "apology"):
                if new_node_key != self.prev_node_key:
                    self.rollbacks_on_question = 0
                    self.prev_node_key = new_node_key
                self.prev_snapshot = snap
                self.prev_merged_text = poll.merged_text
                self.prev_first_audio_ts = None
                self.aggregator.record_clean_decision()

        timer.mark_decision_done(self.clock())
        rearm = decision.kind not in ("close", "ack_thinking")
        comp_kind = poll.assessment.kind if poll.assessment is not None else None
        track_audio = decision.kind not in (
            "repeat",
            "nudge",
            "ack_thinking",
            "apology",
            "close",
        )
        await self.launch_decision(
            decision,
            timer=timer,
            rearm_silence=rearm,
            waiting_for="answer" if rearm else None,
            hold_ms=poll.held_ms,
            total_turn_ms=poll.total_turn_ms,
            completeness=comp_kind,
            patience_stage=poll.patience_stage,
            regime=poll.regime,
            silence_ms=poll.silence_ms,
            next_action_in_ms=0,
            log_turn=True,
            fragments_count=poll.fragments_count,
            track_first_audio=track_audio,
        )


def _append_dev_turn_log(
    log_path: Path | None,
    *,
    turn_index: int,
    node_id: str | None,
    intent: str,
    answer_text: str,
    decision: Decision,
    expected_signals: list[str],
    completeness: str | None = None,
    hold_ms: float | None = None,
    grace_ms: float | None = None,
    total_turn_ms: float | None = None,
    base_ms: int | None = None,
    fragments_count: int = 1,
    turn_gap_ms: float | None = None,
) -> None:
    """Append one JSONL record to the local gitignored dev turn log (never normal loggers)."""
    if log_path is None:
        return
    record: dict[str, object] = {
        "turn": turn_index,
        "node_id": node_id,
        "intent": intent,
        "answer_text": answer_text,
        "hit_indexes": decision.hit_indexes,
        "coverage": decision.coverage,
        "answered_cov": (
            decision.answered_cov if decision.answered_cov is not None else decision.coverage
        ),
        "decision_kind": decision.kind,
        "probe_type": decision.probe_type,
        "reason": decision.reason,
        "tone": decision.tone,
        "flags": decision.flags,
        "completeness": completeness,
        "hold_ms": hold_ms,
        "grace_ms": grace_ms,
        "total_turn_ms": total_turn_ms,
        "base_ms": base_ms,
        "fragments_count": fragments_count,
        "turn_gap_ms": turn_gap_ms,
        "expected_signals": expected_signals,
    }
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        logger.warning("ws_turn_log_write_error")


async def _run_engine_turn(
    websocket: WebSocket,
    session_id: str,
    decision: Decision,
    controller: InterviewController,
    timer: TurnTimer,
    tts_state: _TtsRuntime,
    active_turn: _ActiveTurn,
    dev_timing_debug: bool,
    tts_pipelining: bool,
    *,
    waiting_for: Literal["continuation", "answer"] | None = None,
    hold_ms: float | None = None,
    total_turn_ms: float | None = None,
    fragments_count: int | None = None,
    completeness: str | None = None,
    patience_stage: PatienceStage = "none",
    regime: Regime = "no_answer",
    silence_ms: int | None = None,
    next_action_in_ms: int | None = None,
    rollbacks: int = 0,
    base_ms: int | None = None,
    coordinator: _EngineTurnCoordinator | None = None,
    clock: Callable[[], float] | None = None,
    on_turn_logged: Callable[[float | None], None] | None = None,
    on_first_audio: Callable[[float], None] | None = None,
) -> None:
    """Speak deterministic controller decision chunks through existing TTS pipelining."""
    send_lock = active_turn.send_lock
    barge_in_event = active_turn.barge_in_event
    state_label = (decision.probe_type or decision.kind).upper()
    now_fn = clock if clock is not None else time.monotonic
    logged = False

    def _emit_log() -> None:
        nonlocal logged
        if not logged and on_turn_logged is not None:
            logged = True
            on_turn_logged(timer.turn_gap_ms)

    await _send_json_locked(
        websocket,
        send_lock,
        _decision_state_payload(
            decision,
            waiting_for=waiting_for,
            hold_ms=hold_ms,
            total_turn_ms=total_turn_ms,
            fragments_count=fragments_count,
            completeness=completeness,
            patience_stage=patience_stage,
            regime=regime,
            silence_ms=silence_ms,
            next_action_in_ms=next_action_in_ms,
            rollbacks=rollbacks,
            base_ms=base_ms,
        ),
    )

    tts_queue: asyncio.Queue[_TtsItem | None] | None = None
    tts_task: asyncio.Task[tuple[bool, bool]] | None = None
    if tts_state.session is not None and decision.speak_chunks:
        tts_queue = asyncio.Queue()
        tts_task = asyncio.create_task(
            _tts_consumer(
                websocket=websocket,
                session_id=session_id,
                tts_state=tts_state,
                tts_queue=tts_queue,
                timer=timer,
                active_turn=active_turn,
                dev_timing_debug=dev_timing_debug,
                tts_pipelining=tts_pipelining,
                clock=now_fn,
                on_first_audio=on_first_audio,
            )
        )

    multi = len(decision.caption_chunks) > 1
    for idx, cap_chunk in enumerate(decision.caption_chunks):
        if barge_in_event.is_set():
            break
        payload: dict[str, object] = {
            "type": "reply_chunk",
            "text": cap_chunk,
            "state": state_label,
        }
        is_lead = multi and idx == 0
        if is_lead:
            payload["kind"] = "opener"
        await _send_json_locked(websocket, send_lock, payload)

        if tts_queue is not None and idx < len(decision.speak_chunks):
            spk = decision.speak_chunks[idx]
            tts_kind: _TtsKind = "opener" if is_lead else "question"
            tts_queue.put_nowait(
                (spk, tts_kind, ChunkTiming(chunk_ready=timer.ms_since_stt_final(now_fn())))
            )

    if tts_queue is not None and not barge_in_event.is_set():
        tts_queue.put_nowait(None)

    if tts_task is not None:
        try:
            await tts_task
        except asyncio.CancelledError:
            _emit_log()
            if not tts_task.done():
                tts_task.cancel()
                with suppress(asyncio.CancelledError):
                    await tts_task
            raise

    _emit_log()
    if barge_in_event.is_set():
        return

    logger.info(
        "ws_engine_turn session_id=%s kind=%s node_id=%s probe=%s reason=%s "
        "cov=%.2f decision_ms=%s tts_ms=%s grace_ms=%s turn_gap_ms=%s total_ms=%s",
        session_id,
        decision.kind,
        decision.node_id,
        decision.probe_type,
        decision.reason,
        decision.coverage,
        timer.decision_ms,
        timer.tts_ms,
        timer.grace_ms,
        timer.turn_gap_ms,
        timer.total_ms,
    )
    if active_turn.audio_started:
        await _send_json_locked(websocket, send_lock, {"type": "audio_end"})
    else:
        await _send_json_locked(
            websocket,
            send_lock,
            cast(dict[str, object], timer.to_latency_payload()),
        )

    if decision.kind == "close":
        await _send_json_locked(
            websocket,
            send_lock,
            {
                "type": "interview_end",
                "turns": len(controller.turns),
                "nodes_covered": controller.nodes_covered,
            },
        )
    elif coordinator is not None and decision.kind not in ("ack_thinking", "nudge", "apology"):
        sample_rate = tts_state.session.sample_rate if tts_state.session is not None else 16000
        coordinator.arm_playback_fallback(active_turn.audio_bytes_sent, sample_rate)
    await _send_json_locked(websocket, send_lock, {"type": "status", "state": "listening"})


async def _read_stt_events(
    websocket: WebSocket,
    session_id: str,
    stt_session: SttSessionProtocol,
    marks: _TurnMarks,
    closing_event: asyncio.Event,
    stt_failed_event: asyncio.Event,
    llm_chain: LlmChainProtocol | None,
    tts_state: _TtsRuntime,
    active_turn: _ActiveTurn,
    history: list[ChatMessage],
    opener_history: list[str],
    max_reply_words: int,
    chunk_mode: ChunkMode,
    dev_timing_debug: bool,
    tts_pipelining: bool,
    controller: InterviewController | None = None,
    turn_log_path: Path | None = None,
    coordinator: _EngineTurnCoordinator | None = None,
    clock: Callable[[], float] | None = None,
) -> None:
    now_fn = clock if clock is not None else time.monotonic
    interim_count = 0
    try:
        async for event in stt_session.events():
            if closing_event.is_set():
                return
            if isinstance(event, InterimTranscript):
                interim_count += 1
                if coordinator is not None:
                    await coordinator.on_interim()
                await _send_json_locked(
                    websocket,
                    active_turn.send_lock,
                    {"type": "transcript", "text": event.text, "final": False},
                )
            elif isinstance(event, UtteranceComplete):
                eos_ts = (
                    marks.end_of_speech if marks.end_of_speech is not None else marks.last_audio_ts
                )
                marks.reset()
                normalized_text = normalize_tech_transcript(event.text)
                if coordinator is not None:
                    logger.info(
                        "ws_utterance session_id=%s source=%s interims=%d mode=engine",
                        session_id,
                        event.source,
                        interim_count,
                    )
                    interim_count = 0
                    await _send_json_locked(
                        websocket,
                        active_turn.send_lock,
                        {"type": "utterance", "text": normalized_text},
                    )
                    await coordinator.on_fragment(normalized_text, eos_ts)
                    continue

                timer = TurnTimer()
                timer.turn_kind = "answer"
                if eos_ts is not None:
                    timer.mark_end_of_speech(eos_ts)
                timer.mark_stt_final(now_fn())
                logger.info(
                    "ws_utterance session_id=%s source=%s interims=%d stt_ms=%s",
                    session_id,
                    event.source,
                    interim_count,
                    timer.stt_ms,
                )
                interim_count = 0
                await _send_json_locked(
                    websocket,
                    active_turn.send_lock,
                    {"type": "utterance", "text": normalized_text},
                )
                await _send_json_locked(
                    websocket,
                    active_turn.send_lock,
                    {"type": "status", "state": "thinking"},
                )
                if controller is not None:
                    prev_node_id = (
                        controller.turns[-1].node_id if controller.turns else None
                    )
                    decision = controller.on_answer(normalized_text)
                    timer.mark_decision_done()
                    if turn_log_path is not None and controller.turns:
                        last_turn = controller.turns[-1]
                        _append_dev_turn_log(
                            turn_log_path,
                            turn_index=last_turn.index,
                            node_id=last_turn.node_id or prev_node_id,
                            intent=last_turn.intent,
                            answer_text=last_turn.answer_text,
                            decision=decision,
                            expected_signals=controller.expected_signals_for(last_turn.node_id),
                        )
                    await _cancel_active_turn(active_turn)
                    active_turn.reset_for_new_turn()
                    turn_task = asyncio.create_task(
                        _run_engine_turn(
                            websocket=websocket,
                            session_id=session_id,
                            decision=decision,
                            controller=controller,
                            timer=timer,
                            tts_state=tts_state,
                            active_turn=active_turn,
                            dev_timing_debug=dev_timing_debug,
                            tts_pipelining=tts_pipelining,
                        )
                    )
                    active_turn.task = turn_task
                elif llm_chain is None:
                    await _send_json_locked(
                        websocket,
                        active_turn.send_lock,
                        cast(dict[str, object], timer.to_latency_payload()),
                    )
                    await _send_json_locked(
                        websocket,
                        active_turn.send_lock,
                        {"type": "status", "state": "listening"},
                    )
                else:
                    await _cancel_active_turn(active_turn)
                    active_turn.reset_for_new_turn()
                    turn_task = asyncio.create_task(
                        _run_llm_turn(
                            websocket=websocket,
                            session_id=session_id,
                            candidate_text=normalized_text,
                            timer=timer,
                            llm_chain=llm_chain,
                            tts_state=tts_state,
                            active_turn=active_turn,
                            history=history,
                            opener_history=opener_history,
                            max_reply_words=max_reply_words,
                            chunk_mode=chunk_mode,
                            dev_timing_debug=dev_timing_debug,
                            tts_pipelining=tts_pipelining,
                        )
                    )
                    active_turn.task = turn_task
            else:
                logger.info("ws_stt_error session_id=%s code=%s", session_id, event.code)
                await _fail_stt_and_close(websocket, session_id)
                stt_failed_event.set()
                return

        if not closing_event.is_set():
            logger.info("ws_stt_eof session_id=%s", session_id)
            await _fail_stt_and_close(websocket, session_id)
            stt_failed_event.set()
    except asyncio.CancelledError:
        raise
    except Exception:
        if not closing_event.is_set():
            logger.info("ws_stt_reader_error session_id=%s", session_id)
            await _fail_stt_and_close(websocket, session_id)
            stt_failed_event.set()


async def _receive_with_timeout_or_fail(
    websocket: WebSocket,
    timeout: float,
    stt_failed_event: asyncio.Event | None,
) -> dict[str, object] | None:
    """Receive next WS message, returning None if idle timeout or STT failure triggers."""
    if stt_failed_event is None:
        return cast(
            dict[str, object],
            await asyncio.wait_for(websocket.receive(), timeout=timeout),
        )

    if stt_failed_event.is_set():
        return None

    recv_task = asyncio.create_task(websocket.receive())
    fail_task = asyncio.create_task(stt_failed_event.wait())
    try:
        done, pending = await asyncio.wait(
            {recv_task, fail_task},
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if not done:
            raise TimeoutError
        if fail_task in done and stt_failed_event.is_set():
            return None
        return cast(dict[str, object], recv_task.result())
    except BaseException:
        for task in (recv_task, fail_task):
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        raise


async def handle_interview_ws(
    websocket: WebSocket,
    session_id: str,
    settings: Settings,
    registry: SessionRegistry = default_session_registry,
    limits: WsLimits = default_ws_limits,
    stt_factory: SttSessionFactory | None = None,
    used_tokens: UsedTokenStore = default_used_tokens,
    llm_chain: LlmChainProtocol | None = None,
    tts_factory: TtsSessionFactory | None = None,
    tts_fallback_factory: TtsSessionFactory | None = None,
    tts_first_audio_timeout_s: float = TTS_FIRST_AUDIO_TIMEOUT_SECONDS,
    interview_graph: QuestionGraph | None = None,
    clock: Callable[[], float] | None = None,
    scheduler: TimerSchedulerProtocol | None = None,
) -> None:
    """Authenticate and serve one interview voice WebSocket session."""
    secret = (
        settings.service_token.get_secret_value().strip()
        if settings.service_token is not None
        else ""
    )
    token = websocket.query_params.get("token", "")
    origin = websocket.headers.get("origin")

    if not _SESSION_ID_RE.match(session_id):
        logger.info("ws_rejected session_id=%s reason=invalid_session_id", session_id)
        await websocket.close(code=1008)
        return

    if not secret:
        logger.info("ws_rejected session_id=%s reason=missing_service_token", session_id)
        await websocket.close(code=1008)
        return

    if not _origin_matches(origin, settings.client_origin):
        logger.info("ws_rejected session_id=%s reason=bad_origin", session_id)
        await websocket.close(code=1008)
        return

    if not verify_ws_token(
        token=token,
        session_id=session_id,
        secret=secret,
        used_tokens=used_tokens,
    ):
        logger.info("ws_rejected session_id=%s reason=bad_or_reused_token", session_id)
        await websocket.close(code=1008)
        return

    if not await registry.acquire(session_id):
        logger.info("ws_rejected session_id=%s reason=duplicate_session", session_id)
        await websocket.close(code=1008)
        return

    session_start = time.monotonic()
    stt_session: SttSessionProtocol | None = None
    tts_state = _TtsRuntime(
        fallback_factory=tts_fallback_factory,
        first_audio_timeout_s=tts_first_audio_timeout_s,
    )
    reader_task: asyncio.Task[None] | None = None
    closing_event = asyncio.Event()
    stt_failed_event = asyncio.Event()
    marks = _TurnMarks()
    active_turn = _ActiveTurn()
    history: list[ChatMessage] = []
    opener_history: list[str] = []

    active_graph = interview_graph
    if active_graph is None and settings.interview_graph_path:
        loaded_graph, load_err = load_interview_graph(settings.interview_graph_path)
        if loaded_graph is not None:
            active_graph = loaded_graph
        else:
            logger.warning(
                "ws_interview_graph_invalid session_id=%s reason=%s",
                session_id,
                load_err or "unknown",
            )
    clock_fn = clock if clock is not None else time.monotonic
    scheduler_impl: TimerSchedulerProtocol = (
        scheduler if scheduler is not None else default_timer_scheduler
    )
    controller: InterviewController | None = (
        InterviewController(active_graph, settings, clock=clock_fn)
        if active_graph is not None
        else None
    )
    turn_log_path: Path | None = None
    if controller is not None and settings.interview_turn_log:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        turn_log_path = Path("probe_results") / f"interview_log_{stamp}.jsonl"
    coordinator: _EngineTurnCoordinator | None = (
        _EngineTurnCoordinator(
            websocket=websocket,
            session_id=session_id,
            settings=settings,
            controller=controller,
            tts_state=tts_state,
            active_turn=active_turn,
            turn_log_path=turn_log_path,
            clock=clock_fn,
            scheduler=scheduler_impl,
        )
        if controller is not None
        else None
    )

    try:
        await websocket.accept()
        logger.info(
            "ws_connected session_id=%s stt=%s llm=%s tts=%s engine=%s",
            session_id,
            stt_factory is not None,
            llm_chain is not None,
            tts_factory is not None,
            controller is not None,
        )

        audio_frames: list[bytes] = []
        buffered_bytes = 0

        while True:
            elapsed_s = time.monotonic() - session_start
            remaining_s = limits.max_session_seconds - elapsed_s
            if remaining_s <= 0:
                logger.info("ws_session_limit session_id=%s", session_id)
                closing_event.set()
                await websocket.close(code=1000)
                break

            wait_timeout = min(limits.idle_timeout_seconds, remaining_s)
            try:
                raw_msg = await _receive_with_timeout_or_fail(
                    websocket,
                    wait_timeout,
                    stt_failed_event if stt_factory is not None else None,
                )
            except TimeoutError:
                logger.info("ws_idle_timeout session_id=%s", session_id)
                closing_event.set()
                await websocket.close(code=1000)
                break

            if raw_msg is None:
                break

            msg_type = raw_msg.get("type")
            if msg_type == "websocket.disconnect":
                logger.info("ws_client_disconnect session_id=%s", session_id)
                closing_event.set()
                break

            raw_bytes = raw_msg.get("bytes")
            if isinstance(raw_bytes, bytes):
                frame_len = len(raw_bytes)
                if frame_len > limits.max_binary_frame_bytes:
                    logger.info(
                        "ws_frame_rejected session_id=%s kind=binary bytes=%d",
                        session_id,
                        frame_len,
                    )
                    closing_event.set()
                    await websocket.close(code=1009)
                    break

                if stt_factory is not None:
                    marks.last_audio_ts = clock_fn()
                    if stt_session is not None:
                        try:
                            await stt_session.send_audio(raw_bytes)
                        except Exception:
                            logger.info("ws_stt_send_error session_id=%s", session_id)
                            closing_event.set()
                            await _fail_stt_and_close(websocket, session_id)
                            break
                    continue

                if buffered_bytes + frame_len > limits.max_turn_buffer_bytes:
                    logger.info(
                        "ws_buffer_exceeded session_id=%s buffered_bytes=%d frame_bytes=%d",
                        session_id,
                        buffered_bytes,
                        frame_len,
                    )
                    closing_event.set()
                    await websocket.close(code=1009)
                    break
                audio_frames.append(raw_bytes)
                buffered_bytes += frame_len
                continue

            raw_text = raw_msg.get("text")
            if isinstance(raw_text, str):
                text_bytes = len(raw_text.encode("utf-8"))
                if text_bytes > limits.max_text_frame_bytes:
                    logger.info(
                        "ws_frame_rejected session_id=%s kind=text bytes=%d",
                        session_id,
                        text_bytes,
                    )
                    closing_event.set()
                    await websocket.close(code=1009)
                    break
                try:
                    parsed_json = json.loads(raw_text)
                    client_msg = ClientMessage.model_validate(parsed_json)
                except (json.JSONDecodeError, ValidationError):
                    logger.info("ws_invalid_message session_id=%s", session_id)
                    closing_event.set()
                    await websocket.close(code=1008)
                    break

                if client_msg.type == "start":
                    marks.reset()
                    audio_frames.clear()
                    buffered_bytes = 0
                    logger.info("ws_start session_id=%s", session_id)
                    if tts_factory is not None and tts_state.session is None:
                        try:
                            candidate_tts = tts_factory()
                            await candidate_tts.connect()
                            tts_state.session = candidate_tts
                        except Exception:
                            logger.info("ws_tts_connect_error session_id=%s", session_id)
                            fb = await _switch_to_fallback_tts(
                                websocket,
                                active_turn.send_lock,
                                session_id,
                                tts_state,
                                "connect_error",
                            )
                            if fb is None:
                                await _send_json_locked(
                                    websocket,
                                    active_turn.send_lock,
                                    {"type": "error", "code": "tts_unavailable"},
                                )
                    if stt_factory is not None and stt_session is None:
                        try:
                            candidate = stt_factory()
                            stt_session = await candidate.__aenter__()
                        except Exception:
                            logger.info("ws_stt_connect_error session_id=%s", session_id)
                            closing_event.set()
                            await _fail_stt_and_close(websocket, session_id)
                            break
                        reader_task = asyncio.create_task(
                            _read_stt_events(
                                websocket=websocket,
                                session_id=session_id,
                                stt_session=stt_session,
                                marks=marks,
                                closing_event=closing_event,
                                stt_failed_event=stt_failed_event,
                                llm_chain=llm_chain,
                                tts_state=tts_state,
                                active_turn=active_turn,
                                history=history,
                                opener_history=opener_history,
                                max_reply_words=settings.llm_max_reply_words,
                                chunk_mode=settings.llm_chunk_mode,
                                dev_timing_debug=settings.dev_timing_debug,
                                tts_pipelining=settings.tts_pipelining,
                                controller=controller,
                                turn_log_path=turn_log_path,
                                coordinator=coordinator,
                                clock=clock_fn,
                            )
                        )
                    if controller is not None and coordinator is not None:
                        start_timer = TurnTimer()
                        start_timer.mark_stt_final(clock_fn())
                        start_decision = controller.on_start(now=clock_fn())
                        start_timer.mark_decision_done(clock_fn())
                        await coordinator.launch_decision(
                            start_decision,
                            timer=start_timer,
                            rearm_silence=True,
                            waiting_for="answer",
                        )
                    else:
                        await _send_json_locked(
                            websocket,
                            active_turn.send_lock,
                            {"type": "status", "state": "listening"},
                        )
                elif client_msg.type == "speech_start":
                    marks.end_of_speech = None
                    if coordinator is not None:
                        rb = await coordinator.on_speech_start()
                        if rb:
                            await _cancel_active_turn(active_turn)
                            if tts_state.session is not None:
                                with suppress(Exception):
                                    await tts_state.session.clear()
                            await _send_json_locked(
                                websocket,
                                active_turn.send_lock,
                                {"type": "audio_end"},
                            )
                            await _send_json_locked(
                                websocket,
                                active_turn.send_lock,
                                {"type": "status", "state": "listening"},
                            )
                elif client_msg.type == "playback_ended":
                    if coordinator is not None and not coordinator.aggregator.is_holding:
                        coordinator.start_silence_escalation()
                elif client_msg.type == "end_of_speech":
                    if stt_factory is not None:
                        marks.end_of_speech = clock_fn()
                        logger.info("ws_end_of_speech session_id=%s mode=stt", session_id)
                        if stt_session is not None:
                            try:
                                # Flush buffered audio immediately per Deepgram Finalize docs:
                                # https://developers.deepgram.com/docs/finalize
                                await stt_session.finalize()
                            except Exception:
                                logger.info("ws_stt_finalize_error session_id=%s", session_id)
                                closing_event.set()
                                await _fail_stt_and_close(websocket, session_id)
                                break
                        continue

                    timer = TurnTimer()
                    timer.mark_end_of_speech()
                    frame_count = len(audio_frames)
                    total_bytes = buffered_bytes
                    logger.info(
                        "ws_end_of_speech session_id=%s frames=%d bytes=%d",
                        session_id,
                        frame_count,
                        total_bytes,
                    )
                    await websocket.send_json({"type": "status", "state": "thinking"})
                    await websocket.send_json({"type": "status", "state": "speaking"})

                    for idx, frame in enumerate(audio_frames):
                        if idx == 0:
                            timer.mark_first_audio_sent()
                        await websocket.send_bytes(frame)

                    logger.info(
                        "ws_loopback_sent session_id=%s frames=%d bytes=%d",
                        session_id,
                        frame_count,
                        total_bytes,
                    )
                    await websocket.send_json(timer.to_latency_payload())
                    audio_frames.clear()
                    buffered_bytes = 0
                    await websocket.send_json({"type": "status", "state": "listening"})
                elif client_msg.type == "barge_in":
                    logger.info("ws_barge_in session_id=%s", session_id)
                    rolled_back = False
                    if coordinator is not None:
                        rolled_back = await coordinator.handle_barge_in()
                    await _cancel_active_turn(active_turn)
                    if tts_state.session is not None:
                        with suppress(Exception):
                            await tts_state.session.clear()
                    await _send_json_locked(
                        websocket,
                        active_turn.send_lock,
                        {"type": "audio_end"},
                    )
                    if not rolled_back:
                        await _send_json_locked(
                            websocket,
                            active_turn.send_lock,
                            {"type": "status", "state": "listening"},
                        )
                    else:
                        await _send_json_locked(
                            websocket,
                            active_turn.send_lock,
                            {"type": "status", "state": "listening"},
                        )
                elif client_msg.type == "end":
                    logger.info("ws_end session_id=%s", session_id)
                    if coordinator is not None:
                        await coordinator.cancel_all()
                    if controller is not None and controller.phase != "done":
                        await _cancel_active_turn(active_turn)
                        active_turn.reset_for_new_turn()
                        end_timer = TurnTimer()
                        end_timer.mark_stt_final(clock_fn())
                        end_dec = controller.mark_ended_early(now=clock_fn())
                        end_timer.mark_decision_done(clock_fn())
                        await _run_engine_turn(
                            websocket=websocket,
                            session_id=session_id,
                            decision=end_dec,
                            controller=controller,
                            timer=end_timer,
                            tts_state=tts_state,
                            active_turn=active_turn,
                            dev_timing_debug=settings.dev_timing_debug,
                            tts_pipelining=settings.tts_pipelining,
                            clock=clock_fn,
                        )
                    closing_event.set()
                    await websocket.close(code=1000)
                    break
    except WebSocketDisconnect:
        closing_event.set()
        logger.info("ws_disconnected session_id=%s", session_id)
    finally:
        closing_event.set()
        if coordinator is not None:
            coordinator.close()
        await _cancel_active_turn(active_turn)
        if reader_task is not None:
            reader_task.cancel()
            with suppress(asyncio.CancelledError):
                await reader_task
        if stt_session is not None:
            with suppress(Exception):
                await stt_session.__aexit__(None, None, None)
        if tts_state.session is not None:
            with suppress(Exception):
                await tts_state.session.close()
        await registry.release(session_id)
