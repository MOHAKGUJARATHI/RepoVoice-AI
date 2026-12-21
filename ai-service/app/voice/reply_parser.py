import re
from typing import Literal

ReplyState = Literal["CLARIFY", "EDGE_CASE", "TRADE_OFF", "SCALE_STRESS", "PIVOT"]
ChunkMode = Literal["sentence", "clause"]
VALID_STATES: tuple[ReplyState, ...] = (
    "CLARIFY",
    "EDGE_CASE",
    "TRADE_OFF",
    "SCALE_STRESS",
    "PIVOT",
)

_MAX_STATE_PREFIX_CHARS = 20
_FIRST_CLAUSE_MIN_WORDS = 6
_FIRST_CLAUSE_FALLBACK_WORDS = 14
# A "." only counts as a sentence boundary when followed by whitespace (end-of-stream is flushed).
_FIRST_CLAUSE_BOUNDARY_RE = re.compile(r"\.(?=\s)|[,?!;—]")
_SENTENCE_BOUNDARY_RE = re.compile(r"\.(?=\s)|[?!]")
_ABBREV_PREFIXES: frozenset[str] = frozenset(
    {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr"}
)
_LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*•]+|\d+\.)\s+", re.MULTILINE)
_MARKDOWN_AND_QUOTES_RE = re.compile(r"[*`#~\"“”]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _strip_spoken_artifacts(text: str) -> str:
    """Remove markdown formatting, bullet markers, and double quotes while keeping contractions."""
    cleaned = _LEADING_BULLET_RE.sub("", text)
    cleaned = _MARKDOWN_AND_QUOTES_RE.sub("", cleaned)
    return cleaned


def _find_sentence_boundary_end(text: str) -> int | None:
    """Find end index of the first real sentence boundary, ignoring abbreviations and dots."""
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        ch = match.group(0)
        if ch == ".":
            before = text[: match.start()]
            # Skip multi-dot ellipsis like "..." (another dot immediately precedes this one).
            if before.endswith("."):
                continue
            token_match = re.search(r"([A-Za-z.]+)$", before)
            if token_match is not None and token_match.group(1).lower() in _ABBREV_PREFIXES:
                continue
        return match.end()
    return None


class ReplyParser:
    """Streaming parser for the 'STATE|one or two spoken sentences' contract."""

    def __init__(self, suggested_state: ReplyState) -> None:
        self._suggested_state: ReplyState = suggested_state
        self._buffer = ""
        self._resolved_state: ReplyState | None = None

    @property
    def state(self) -> ReplyState | None:
        """Resolved state once parsed, or None while buffering the prefix."""
        return self._resolved_state

    def feed(self, delta: str) -> str:
        """Consume a streamed text delta and return spoken sentence text ready to emit."""
        if not delta:
            return ""
        if self._resolved_state is not None:
            return delta

        self._buffer += delta
        pipe_idx = self._buffer.find("|")
        if pipe_idx != -1:
            if pipe_idx <= _MAX_STATE_PREFIX_CHARS:
                raw_state = self._buffer[:pipe_idx].strip().upper()
                if raw_state in VALID_STATES:
                    self._resolved_state = raw_state  # type: ignore[assignment]
                    remainder = self._buffer[pipe_idx + 1 :]
                    self._buffer = ""
                    return remainder
            self._resolved_state = self._suggested_state
            whole = self._buffer
            self._buffer = ""
            return whole

        if len(self._buffer) > _MAX_STATE_PREFIX_CHARS:
            self._resolved_state = self._suggested_state
            whole = self._buffer
            self._buffer = ""
            return whole

        return ""

    def flush(self) -> str:
        """Finalize parsing at end of stream, falling back to suggested_state if needed."""
        if self._resolved_state is None:
            self._resolved_state = self._suggested_state
            whole = self._buffer
            self._buffer = ""
            return whole
        return ""


class ClauseChunker:
    """Splits streamed spoken text into TTS-ready chunks with a hard total word cap."""

    def __init__(self, max_words: int = 35, mode: ChunkMode = "sentence") -> None:
        if max_words < 1:
            raise ValueError("max_words must be >= 1")
        self._max_words = max_words
        self._mode: ChunkMode = mode
        self._buffer = ""
        self._emitted_first = False
        self._words_emitted = 0
        self._reached_limit = False

    @property
    def mode(self) -> ChunkMode:
        """Active chunking mode ('sentence' or 'clause')."""
        return self._mode

    @property
    def words_emitted(self) -> int:
        """Total number of words emitted so far."""
        return self._words_emitted

    @property
    def reached_limit(self) -> bool:
        """True once max_words has been reached and the caller should close the stream."""
        return self._reached_limit

    def _emit(self, raw_chunk: str) -> str | None:
        normalized = _MULTI_SPACE_RE.sub(" ", raw_chunk).strip()
        if not normalized or self._reached_limit:
            return None
        words = normalized.split(" ")
        remaining = self._max_words - self._words_emitted
        if remaining <= 0:
            self._reached_limit = True
            self._buffer = ""
            return None
        if len(words) >= remaining:
            words = words[:remaining]
            self._reached_limit = True
            self._buffer = ""
        self._words_emitted += len(words)
        self._emitted_first = True
        return " ".join(words)

    def feed(self, delta: str) -> list[str]:
        """Consume cleaned sentence delta and return any chunks ready to send."""
        if self._reached_limit or not delta:
            return []

        self._buffer += _strip_spoken_artifacts(delta)
        chunks: list[str] = []

        while not self._reached_limit:
            if self._mode == "sentence":
                emitted = self._try_emit_sentence_mode_chunk()
            elif not self._emitted_first:
                emitted = self._try_emit_first_chunk()
            else:
                emitted = self._try_emit_sentence_chunk()
            if emitted is None:
                break
            chunks.append(emitted)

        return chunks

    def _try_emit_sentence_mode_chunk(self) -> str | None:
        stripped = self._buffer.lstrip()
        if not stripped:
            return None

        boundary_end = _find_sentence_boundary_end(stripped)
        if boundary_end is not None:
            candidate = stripped[:boundary_end]
            self._buffer = stripped[boundary_end:]
            return self._emit(candidate)

        remaining = self._max_words - self._words_emitted
        words = stripped.split()
        if remaining > 0 and (
            len(words) > remaining or (len(words) == remaining and stripped[-1].isspace())
        ):
            chunk_text = " ".join(words[:remaining])
            self._buffer = ""
            return self._emit(chunk_text)
        return None

    def _try_emit_first_chunk(self) -> str | None:
        stripped = self._buffer.lstrip()
        if not stripped:
            return None

        for match in _FIRST_CLAUSE_BOUNDARY_RE.finditer(stripped):
            candidate = stripped[: match.end()]
            if len(candidate.split()) >= _FIRST_CLAUSE_MIN_WORDS:
                self._buffer = stripped[match.end() :]
                return self._emit(candidate)

        words = stripped.split()
        # Wait for the 14th word to finish (whitespace or 15th word) so tokens never split mid-word.
        if len(words) > _FIRST_CLAUSE_FALLBACK_WORDS or (
            len(words) == _FIRST_CLAUSE_FALLBACK_WORDS and stripped[-1].isspace()
        ):
            chunk_text = " ".join(words[:_FIRST_CLAUSE_FALLBACK_WORDS])
            cut_pos = 0
            for _ in range(_FIRST_CLAUSE_FALLBACK_WORDS):
                match = re.search(r"\S+", stripped[cut_pos:])
                if match is None:
                    break
                cut_pos += match.end()
            self._buffer = stripped[cut_pos:]
            return self._emit(chunk_text)
        return None

    def _try_emit_sentence_chunk(self) -> str | None:
        stripped = self._buffer.lstrip()
        if not stripped:
            return None
        boundary_end = _find_sentence_boundary_end(stripped)
        if boundary_end is None:
            return None
        candidate = stripped[:boundary_end]
        self._buffer = stripped[boundary_end:]
        return self._emit(candidate)

    def flush(self) -> list[str]:
        """Emit any remaining buffered text up to max_words."""
        if self._reached_limit:
            self._buffer = ""
            return []
        emitted = self._emit(self._buffer)
        self._buffer = ""
        return [emitted] if emitted is not None else []
