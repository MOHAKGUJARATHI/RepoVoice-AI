"""Pure rule-based turn intent classifier v2 with pragmatic flags (no LLM, no I/O)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.interview.turn_taking import is_thinking_only, strip_leading_thinking
from app.voice.stt_vocab import BASE_TECH_TERMS

TurnIntent = Literal[
    "answer",
    "dont_know",
    "repeat_request",
    "attention_check",
    "clarify_request",
    "skip_request",
    "finish_request",
    "thinking",
    "ack_only",
]

THIN_ANSWER_MAX_INFORMATIVE = 7

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "so",
        "because",
        "if",
        "when",
        "while",
        "then",
        "also",
        "just",
        "very",
        "really",
        "much",
        "more",
        "most",
        "some",
        "any",
        "all",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "i",
        "im",
        "i'm",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "they",
        "their",
        "he",
        "she",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "done",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "into",
        "about",
        "over",
        "under",
        "after",
        "before",
        "between",
        "through",
        "as",
        "not",
        "no",
        "yes",
        "yeah",
        "yup",
        "yep",
        "nope",
        "ok",
        "okay",
        "alright",
        "right",
        "sure",
        "maybe",
        "well",
        "like",
        "um",
        "umm",
        "uh",
        "hmm",
        "hm",
        "mm",
        "basically",
        "actually",
        "literally",
        "kind",
        "sort",
        "mean",
        "know",
        "dont",
        "don't",
        "cant",
        "can't",
        "didnt",
        "didn't",
        "havent",
        "haven't",
        "sorry",
        "please",
        "sir",
        "maam",
        "there",
        "here",
        "what",
        "how",
        "why",
        "which",
        "who",
        "where",
        "part",
        "thing",
        "things",
        "stuff",
        "question",
        "one",
        "two",
        "bit",
        "little",
    }
)

_LEADING_GREETING_RE = re.compile(
    r"^(?:(?:hello|hi|hey)[,.!?\s]+)+",
    re.IGNORECASE,
)

_SOFT_FINISH_RE = re.compile(
    r"(?:^|[,.;!\s]+)(?:please\s+|okay,?\s*|ok,?\s*|alright,?\s*|actually,?\s*)?"
    r"(?:i(?:'m|\s+am)\s+(?:done|finished)\s+(?:here|with\s+this|for\s+today|with\s+the\s+interview)"
    r"|that(?:'s|\s+is)\s+enough\s+for\s+today"
    r"|i(?:'d|\s+would)\s+like\s+to\s+finish(?:\s+(?:here|now|for\s+today))?"
    r"|let'?s\s+(?:wrap\s+up|call\s+it\s+a\s+day|wind\s+up)(?:\s+(?:here|now))?"
    r"|(?:can|could|shall)\s+we\s+(?:stop|end|wrap\s+up|wind\s+up)(?:\s+(?:here|now|for\s+today))?"
    r"|i\s+think\s+we\s+can\s+(?:stop|end|wrap\s+up)(?:\s+(?:here|now))?"
    r"|we\s+can\s+(?:wrap\s+up|stop|wind\s+up)\s+here)"
    r"[\s,.!?]*$",
    re.IGNORECASE,
)

_ATTENTION_CHECK_RE = re.compile(
    r"^\s*(?:(?:hello|hi|hey)(?:[\s,.!?]+|$))*"
    r"(?:are\s+you\s+(?:still\s+)?there"
    r"|can\s+you\s+hear\s+me(?:\s+(?:now|clearly|okay|ok))?"
    r"|is\s+anyone\s+there"
    r"|are\s+you\s+audible|am\s+i\s+audible"
    r"|you\s+there)?"
    r"[\s,.!?]*$",
    re.IGNORECASE,
)

_FINISH_RE = re.compile(
    r"^\s*(?:please\s+|okay,?\s*|ok,?\s*|alright,?\s*|actually,?\s*)?"
    r"(?:end\s+(?:the|this)\s+interview"
    r"|stop\s+(?:the|this)\s+interview"
    r"|finish\s+(?:the|this)\s+interview"
    r"|i\s+want\s+to\s+(?:end|stop)(?:\s+(?:now|here|the\s+interview|this))?"
    r"|i(?:'d|\s+would)\s+like\s+to\s+(?:end|stop)(?:\s+(?:now|here|the\s+interview|this))?"
    r"|let'?s\s+(?:end|stop)\s+(?:here|this)(?:\s+now)?"
    r"|i\s+quit"
    r"|i\s+want\s+to\s+leave)"
    r"[\s,.!?]*$",
    re.IGNORECASE,
)

_REPEAT_RE = re.compile(
    r"^\s*(?:sorry\??|pardon(?:\s+me)?\??|excuse\s+me\??|come\s+again\??)\s*$"
    r"|\b(?:"
    r"sorry,?\s+i\s+didn'?t\s+hear\s+you(?:\s+well|\s+properly|\s+clearly)?"
    r"|i\s+didn'?t\s+hear\s+you(?:\s+well|\s+properly|\s+clearly)?"
    r"|i\s+couldn'?t\s+hear\s+you(?:\s+well|\s+properly|\s+clearly)?"
    r"|i\s+can'?t\s+hear\s+you(?:\s+well|\s+properly|\s+clearly)?"
    r"|i\s+didn'?t\s+catch\s+that"
    r"|i\s+didn'?t\s+get\s+that"
    r"|could\s+you\s+(?:please\s+)?repeat(?:\s+that|\s+the\s+question)?"
    r"|can\s+you\s+(?:please\s+)?repeat(?:\s+that|\s+the\s+question)?"
    r"|please\s+repeat(?:\s+that|\s+the\s+question)?"
    r"|repeat\s+(?:that|the\s+question)"
    r"|say\s+that\s+again"
    r"|ask\s+that\s+again"
    r"|what\s+was\s+the\s+question"
    r"|what\s+did\s+you\s+say"
    r"|your\s+voice\s+is\s+breaking(?:\s+up)?"
    r"|you\s+(?:are|'re)\s+cutting\s+out"
    r"|audio\s+is\s+not\s+clear"
    r"|can\s+you\s+speak\s+(?:a\s+bit\s+)?louder"
    r"|could\s+you\s+speak\s+(?:a\s+bit\s+)?louder"
    r"|can\s+you\s+speak\s+(?:a\s+bit\s+)?slowly"
    r"|could\s+you\s+speak\s+(?:a\s+bit\s+)?slowly"
    r")\b",
    re.IGNORECASE,
)

_BARE_REPEAT_RE = re.compile(
    r"^\s*(?:um+|uh+|hmm+)?[\s,.!?]*(?:sorry|what|huh|pardon)[\s,.!?]*$",
    re.IGNORECASE,
)

_CLARIFY_RE = re.compile(
    r"\b(?:what\s+do\s+you\s+mean|can\s+you\s+rephrase|could\s+you\s+rephrase"
    r"|rephrase\s+that|i\s+didn'?t\s+understand|i\s+don'?t\s+understand"
    r"|could\s+you\s+clarify|can\s+you\s+clarify|clarify\s+that)\b",
    re.IGNORECASE,
)

_SKIP_RE = re.compile(
    r"^\s*(?:please\s+|okay,?\s*)?(?:skip|skip\s+this(?:\s+question)?|skip\s+it|pass"
    r"|pass\s+on\s+this|next\s+question|let'?s\s+move\s+on|move\s+on"
    r"|i(?:'d|\s+would)\s+rather\s+not\s+answer|prefer\s+not\s+to\s+answer)\s*[.!?]?\s*$"
    r"|\b(?:let'?s\s+move\s+on|next\s+question|i(?:'d|\s+would)\s+rather\s+not\s+answer"
    r"|prefer\s+not\s+to\s+answer)\b",
    re.IGNORECASE,
)

_DONT_KNOW_RE = re.compile(
    r"\b(?:"
    r"i\s+don'?t\s+know|i\s+do\s+not\s+know|idk"
    r"|i\s+don'?t\s+have\s+(?:much\s+|any\s+)?idea"
    r"|no\s+idea|no\s+clue"
    r"|i'?m\s+not\s+sure|i\s+am\s+not\s+sure|not\s+sure"
    r"|i\s+forgot|i\s+don'?t\s+remember|i\s+do\s+not\s+remember"
    r"|i\s+can'?t\s+recall|i\s+cannot\s+recall|i\s+don'?t\s+recall"
    r"|i\s+haven'?t\s+worked\s+on(?:\s+(?:that|this|it))?"
    r"|i\s+have\s+not\s+worked\s+on(?:\s+(?:that|this|it))?"
    r"|i\s+didn'?t\s+work\s+on(?:\s+(?:that|this|it))?"
    r"|i'?m\s+not\s+aware|i\s+am\s+not\s+aware|not\s+aware(?:\s+of\s+(?:that|this|it))?"
    r"|not\s+very\s+familiar(?:\s+with\s+(?:that|this|it))?"
    r"|not\s+familiar\s+with(?:\s+(?:that|this|it))?"
    r"|i\s+never\s+(?:used|did|implemented)(?:\s+(?:that|this|it))?"
    r"|my\s+teammate\s+did\s+that|someone\s+else\s+did\s+that"
    r"|i\s+didn'?t\s+implement(?:\s+(?:that|this|it))?"
    r"|can'?t\s+say|cannot\s+say"
    r")\b",
    re.IGNORECASE,
)

_ANSWER_CLOSED_PHRASE = (
    r"(?:"
    r"so\s+yeah\s+that'?s\s+it"
    r"|that\s+is\s+all\s+i\s+(?:have|know)(?:\s+for\s+(?:now|today|this))?"
    r"|that'?s\s+all\s+i\s+(?:have|know)(?:\s+for\s+(?:now|today|this))?"
    r"|that'?s\s+how\s+it\s+works"
    r"|i\s+think\s+that'?s\s+about\s+it"
    r"|that'?s\s+about\s+it"
    r"|that'?s\s+it|that\s+is\s+it"
    r"|that'?s\s+all(?:\s+for\s+(?:now|this))?|that\s+is\s+all"
    r"|nothing\s+more(?:\s+to\s+add)?|nothing\s+else(?:\s+to\s+add)?"
    r"|i\s+am\s+done|i'?m\s+done|(?<!wasn't\s)(?<!not\s)(?<!was\snot\s)done"
    r")"
)

_ANSWER_CLOSED_ONLY_RE = re.compile(
    rf"^\s*(?:okay,?\s*|ok,?\s*|yeah,?\s*|alright,?\s*|um+,?\s*|uh+,?\s*)*"
    rf"{_ANSWER_CLOSED_PHRASE}[\s,.!?]*$",
    re.IGNORECASE,
)

_ANSWER_CLOSED_TRAILING_RE = re.compile(
    rf"(?:[,.;!\s]+|^){_ANSWER_CLOSED_PHRASE}[\s,.!?]*$",
    re.IGNORECASE,
)

_ACK_ONLY_RE = re.compile(
    r"^\s*(?:yes|no|yeah|yup|yep|nope|okay|ok|hmm+|hm+|mm+|uh+|um+|umm|right|sure|maybe"
    r"|not\s+really|got\s+it|alright|fine|cool|nah)"
    r"(?:[\s,.!?]+(?:yes|no|yeah|okay|ok|hmm+|uh+|um+|right|sure|maybe|not\s+really))*"
    r"[\s,.!?]*$",
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r"\b(?:"
    r"i\s+think|maybe|perhaps|probably|i\s+guess|i\s+believe"
    r"|not\s+sure|i'?m\s+not\s+sure|i\s+am\s+not\s+sure|not\s+really\s+sure"
    r"|as\s+far\s+as\s+i\s+know|if\s+i\s+remember(?:\s+correctly)?"
    r"|kind\s+of|sort\s+of"
    r")\b",
    re.IGNORECASE,
)

_YES_CONFIRM_RE = re.compile(
    r"^\s*(?:yes|yeah|yup|yep|sure|okay|ok|go\s+ahead|end\s+it|please\s+end|stop\s+it"
    r"|yes,?\s+(?:please|end\s+it|stop\s+it|go\s+ahead|wrap\s+up))"
    r"[\s,.!?]*$",
    re.IGNORECASE,
)

_NO_CONFIRM_RE = re.compile(
    r"^\s*(?:no|nope|nah|not\s+yet|continue|keep\s+going|let'?s\s+continue"
    r"|no,?\s+(?:continue|keep\s+going|not\s+yet|let'?s\s+continue))"
    r"[\s,.!?]*$",
    re.IGNORECASE,
)

_DOTTED_NAME_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z][A-Za-z0-9_]*\b")
_FILENAME_RE = re.compile(
    r"\b[A-Za-z0-9_-]+\.(?:js|ts|tsx|jsx|py|json|yml|yaml|sql|css|html|env|md|sh)\b",
    re.IGNORECASE,
)
_CAMEL_CASE_RE = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b")
_SNAKE_CASE_RE = re.compile(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+(?:\.[A-Za-z0-9_]+)*")

_BASE_TERM_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
    for term in BASE_TECH_TERMS
    if term.lower() not in {"parse", "parsing", "verify"}
)


class TurnClassification(BaseModel):
    """Structured intent classification and pragmatic flags for one candidate turn."""

    model_config = ConfigDict(extra="forbid")

    intent: TurnIntent
    hedged: bool = False
    answer_closed: bool = False
    thin: bool = False
    technical: bool = False


def _has_tech_marker(text: str) -> bool:
    if (
        _DOTTED_NAME_RE.search(text)
        or _FILENAME_RE.search(text)
        or _CAMEL_CASE_RE.search(text)
        or _SNAKE_CASE_RE.search(text)
    ):
        return True
    return any(pat.search(text) is not None for pat in _BASE_TERM_PATTERNS)


def _informative_tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw_tok in _TOKEN_RE.findall(text):
        low = raw_tok.lower().strip("'")
        if not low or low in _STOPWORDS:
            continue
        if len(low) <= 1 and not low.isdigit():
            continue
        out.append(low)
    return out


def _is_technical(text: str, informative_outside: list[str]) -> bool:
    return _has_tech_marker(text) or len(informative_outside) >= 3


def has_technical_marker(text: str) -> bool:
    """True when text contains a dotted name, filename, camelCase, snake_case, or tech term."""
    return _has_tech_marker(text)


_NON_SUB_FILLER_RE = re.compile(
    r"\b(?:um+|uh+|hmm+|hm+|mm+|er+|ah+|you\s+know|i\s+mean|basically|actually)\b",
    re.IGNORECASE,
)
_NON_SUB_ACK_RE = re.compile(
    r"\b(?:yes|no|yeah|yup|yep|nope|okay|ok|alright|sure|not\s+really|got\s+it|nah)\b",
    re.IGNORECASE,
)


def strip_non_substantive_cues(text: str) -> str:
    """Remove fillers, dont_know phrases, and standalone ack words before scoring substance."""
    cleaned = _DONT_KNOW_RE.sub(" ", text)
    cleaned = _NON_SUB_FILLER_RE.sub(" ", cleaned)
    cleaned = _NON_SUB_ACK_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" ,.;:!?")


def count_informative_tokens(text: str) -> int:
    """Count non-stopword informative tokens in text."""
    return len(_informative_tokens(text))


def is_bare_repeat(text: str) -> bool:
    """True for bare 'sorry', 'what', 'huh' (<= 3 words) used right after a question."""
    stripped = text.strip()
    if not stripped or len(stripped.split()) > 3:
        return False
    return _BARE_REPEAT_RE.match(stripped) is not None


def is_yes_like(text: str) -> bool:
    """True when text is a short confirmation yes (for confirm_end)."""
    return _YES_CONFIRM_RE.match(text.strip()) is not None


def is_no_like(text: str) -> bool:
    """True when text declines ending the interview (for confirm_end)."""
    return _NO_CONFIRM_RE.match(text.strip()) is not None


def classify_turn(text: str) -> TurnClassification:
    """Classify a candidate utterance into TurnIntent plus pragmatic flags."""
    raw = text.strip()
    if not raw:
        return TurnClassification(intent="ack_only")

    effective = strip_leading_thinking(raw)
    hedged = _HEDGE_RE.search(effective) is not None
    # Strip optional leading greeting ("Hello. I'm done here.", "Hi, can we stop here?").
    without_greeting = _LEADING_GREETING_RE.sub("", effective).strip()
    core = without_greeting if without_greeting else effective

    # Explicit interview-ending request (strict: excludes "i am done", "that's all").
    if _FINISH_RE.match(core):
        return TurnClassification(intent="finish_request", hedged=hedged)

    # Whole-utterance attention check ("hello?", "are you there", "can you hear me", etc.).
    if _ATTENTION_CHECK_RE.match(effective) and not is_thinking_only(raw):
        return TurnClassification(intent="attention_check", hedged=False)

    # Soft finish requests -> confirm_end unless >= 5 informative tokens precede the cue.
    soft_match = _SOFT_FINISH_RE.search(core)
    if soft_match is not None:
        before = core[: soft_match.start()].strip()
        if len(_informative_tokens(before)) >= 5:
            return TurnClassification(
                intent="answer",
                hedged=hedged,
                answer_closed=True,
                thin=len(_informative_tokens(before)) <= THIN_ANSWER_MAX_INFORMATIVE,
                technical=_has_tech_marker(before) or len(_informative_tokens(before)) >= 3,
            )
        return TurnClassification(intent="finish_request", hedged=hedged)

    # Standalone thinking cue (must check before ack_only for "hmm"/"uh"/"um").
    if is_thinking_only(raw):
        return TurnClassification(intent="thinking", hedged=hedged)

    if _REPEAT_RE.search(effective):
        return TurnClassification(intent="repeat_request", hedged=hedged)

    if _CLARIFY_RE.search(effective):
        return TurnClassification(intent="clarify_request", hedged=hedged)

    if _SKIP_RE.search(effective):
        return TurnClassification(intent="skip_request", hedged=hedged)

    # Standalone answer-closed phrase ("I am done", "that's all", "done").
    if _ANSWER_CLOSED_ONLY_RE.match(effective):
        return TurnClassification(intent="ack_only", hedged=hedged, answer_closed=True)

    answer_closed = _ANSWER_CLOSED_TRAILING_RE.search(effective) is not None
    content_without_close = (
        _ANSWER_CLOSED_TRAILING_RE.sub("", effective).strip() if answer_closed else effective
    )

    # Standalone dont_know check: must NOT contain technical content beyond the pattern.
    dk_match = _DONT_KNOW_RE.search(content_without_close)
    if dk_match is not None:
        outside = _DONT_KNOW_RE.sub(" ", content_without_close).strip()
        outside_info = _informative_tokens(outside)
        outside_tech = _is_technical(outside, outside_info)
        if not outside_tech:
            return TurnClassification(
                intent="dont_know",
                hedged=hedged or True,
                answer_closed=answer_closed,
                thin=False,
                technical=False,
            )

    info_tokens = _informative_tokens(content_without_close)
    has_tech = _has_tech_marker(content_without_close)

    # Short acknowledgement-only utterances ("yes", "okay", "not really").
    if not has_tech and len(info_tokens) <= 2 and _ACK_ONLY_RE.match(content_without_close):
        return TurnClassification(
            intent="ack_only",
            hedged=hedged,
            answer_closed=answer_closed,
            thin=False,
            technical=False,
        )

    # Substantive answer (including short technical answers like "it uses JWT").
    thin = len(info_tokens) <= THIN_ANSWER_MAX_INFORMATIVE
    return TurnClassification(
        intent="answer",
        hedged=hedged,
        answer_closed=answer_closed,
        thin=thin,
        technical=has_tech or len(info_tokens) >= 3,
    )
