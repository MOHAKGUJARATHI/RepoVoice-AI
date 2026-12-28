import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol

TTS_ENCODING = "linear16"
TTS_SAMPLE_RATE = 16000
TTS_CHANNELS = 1
TTS_CONTAINER = "none"
FLUSH_LIMIT_PER_WINDOW = 16
FLUSH_WINDOW_SECONDS = 60.0
CLEAR_DRAIN_TIMEOUT_SECONDS = 2.0
TTS_FIRST_AUDIO_TIMEOUT_SECONDS = 2.0


class TtsUnavailableError(RuntimeError):
    """Raised when a streaming TTS engine cannot connect or fails unrecoverably."""


class FlushBudget:
    """Sliding-window guard keeping Deepgram Flush calls below 20 per 60 seconds.

    Official docs: https://developers.deepgram.com/docs/tts-ws-flush
    """

    def __init__(
        self,
        limit: int = FLUSH_LIMIT_PER_WINDOW,
        window_seconds: float = FLUSH_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window_seconds = window_seconds
        self._clock = clock
        self._timestamps: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self._window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def used(self) -> int:
        """Return number of flushes recorded within the trailing window."""
        self._prune(self._clock())
        return len(self._timestamps)

    def can_flush(self) -> bool:
        """True when another immediate Flush stays below the safety threshold."""
        return self.used() < self._limit

    def record_flush(self) -> None:
        """Record one Flush call at the current monotonic timestamp."""
        now = self._clock()
        self._prune(now)
        self._timestamps.append(now)


class WsLike(Protocol):
    """Minimal async WebSocket protocol for streaming TTS sessions."""

    async def send(self, message: str | bytes) -> None: ...
    async def recv(self) -> str | bytes: ...
    async def close(self) -> None: ...


class TtsSession(Protocol):
    """Common interface for persistent streaming TTS engines (Aura and Flux)."""

    @property
    def connect_ms(self) -> float | None: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def flush_budget(self) -> FlushBudget: ...
    @property
    def reconnect_count(self) -> int: ...
    async def connect(self) -> None: ...
    async def send_speak(self, text: str) -> None: ...
    def recv_chunk(self) -> AsyncIterator[bytes]: ...
    def speak(self, text: str) -> AsyncIterator[bytes]: ...
    async def clear(self) -> None: ...
    async def close(self) -> None: ...


TtsSessionProtocol = TtsSession
TtsSessionFactory = Callable[[], TtsSession]
WsConnector = Callable[[str, dict[str, str]], Awaitable[WsLike]]
