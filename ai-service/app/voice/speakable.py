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
