import re

# Match slash-separated file paths (e.g. src/routes/webhooks.ts) while avoiding URLs.
_FILE_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/_.-])/?(?:[A-Za-z0-9._-]+/)+([A-Za-z0-9._-]+)")
_DASH_BREAK_RE = re.compile(r"\s*[\u2014\u2013]\s*")
_NON_BREAKING_HYPHEN_RE = re.compile(r"[\u2011\u2010]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_COMMA_RE = re.compile(r"\s+,")
_IDENT_DOT_RE = re.compile(r"(?<=[A-Za-z0-9_])\.(?=[A-Za-z_])|(?<=[A-Za-z_])\.(?=[0-9])")
_SNAKE_UNDERSCORE_RE = re.compile(r"(?<=[A-Za-z0-9])_+(?=[A-Za-z0-9])")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def _split_camel_word(match: re.Match[str]) -> str:
    word = match.group(0)
    parts = _CAMEL_BOUNDARY_RE.split(word)
    if len(parts) <= 1:
        return word
    # Preserve all-caps acronyms (e.g. HMAC, HTTP) while lowercasing split camelCase parts.
    normalized = [p if (len(p) >= 2 and p.isupper()) else p.lower() for p in parts]
    return " ".join(normalized)


def to_caption_text(text: str) -> str:
    """Clean a reply chunk for visual caption display while preserving identifiers."""
    cleaned = text
    cleaned = _DASH_BREAK_RE.sub(", ", cleaned)
    cleaned = _NON_BREAKING_HYPHEN_RE.sub("-", cleaned)
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.replace("`", "")
    cleaned = _FILE_PATH_RE.sub(r"\1", cleaned)
    cleaned = _SPACE_BEFORE_COMMA_RE.sub(",", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _should_keep_initial_cap(first_word: str) -> bool:
    """Keep initial capital for 'I', acronyms (HMAC, JSON), or identifiers."""
    cleaned = first_word.strip("\"'`()[]{}.,?!:;")
    if not cleaned:
        return True
    if cleaned == "I" or cleaned.startswith(("I'", "I\u2019")):
        return True
    if "." in cleaned or "_" in cleaned:
        return True
    if any(ch.isdigit() for ch in cleaned):
        return True
    # Acronyms (HMAC, JSON, API) or camelCase/PascalCase identifiers (MongoDB, UseEffect).
    if len(cleaned) >= 2 and cleaned[:2].isupper():
        return True
    return any(ch.isupper() for ch in cleaned[1:])


def polish_question_caption(opener: str, caption: str) -> str:
    """Lowercase question caption's first letter after a continuation opener ('So,', 'Okay, so').

    Leaves TTS text unchanged and preserves acronyms, 'I', dotted/underscore identifiers,
    digits, and camelCase/PascalCase words.
    """
    if not caption:
        return caption
    op = opener.strip()
    is_continuation = op.endswith(",") or op.lower().endswith(" so")
    if not is_continuation:
        return caption
    first_word = caption.split(None, 1)[0]
    if not caption[0].isupper() or _should_keep_initial_cap(first_word):
        return caption
    return caption[0].lower() + caption[1:]


def to_speakable(text: str) -> str:
    """Normalize a reply chunk so TTS pronounces identifiers and punctuation naturally."""
    cleaned = to_caption_text(text)
    cleaned = cleaned.replace("()", "")
    cleaned = _IDENT_DOT_RE.sub(" dot ", cleaned)
    cleaned = _SNAKE_UNDERSCORE_RE.sub(" ", cleaned)
    cleaned = _WORD_RE.sub(_split_camel_word, cleaned)
    cleaned = _SPACE_BEFORE_COMMA_RE.sub(",", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned
