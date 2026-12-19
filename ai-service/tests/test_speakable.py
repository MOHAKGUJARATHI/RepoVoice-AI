from app.voice.speakable import to_speakable


def test_to_speakable_required_cases() -> None:
    """Required formatting cases produce clean TTS-safe strings."""
    assert to_speakable("src/routes/webhooks.ts") == "webhooks.ts"
    assert to_speakable("timing\u2011safe") == "timing-safe"
    assert to_speakable("express.json") == "express.json"
    assert to_speakable("JSON\u2014how") == "JSON, how"


def test_to_speakable_dashes_quotes_backticks_and_paths() -> None:
    """Em/en dashes, Unicode hyphens, curly quotes, backticks, and paths normalize cleanly."""
    raw = "Check \u201ca/b/c.ts\u201d \u2013 it\u2019s `non\u2010blocking` \u2014 right?"
    assert to_speakable(raw) == 'Check "c.ts", it\'s non-blocking, right?'
