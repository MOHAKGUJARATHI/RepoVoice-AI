import re

# Match slash-separated file paths (e.g. src/routes/webhooks.ts) while avoiding URLs.
_FILE_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/_.-])/?(?:[A-Za-z0-9._-]+/)+([A-Za-z0-9._-]+)")
_DASH_BREAK_RE = re.compile(r"\s*[\u2014\u2013]\s*")
_NON_BREAKING_HYPHEN_RE = re.compile(r"[\u2011\u2010]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_COMMA_RE = re.compile(r"\s+,")


def to_speakable(text: str) -> str:
    """Normalize a reply chunk so it reads cleanly when spoken aloud by TTS."""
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
