from app.voice.speakable import to_caption_text, to_speakable


def test_to_caption_text_preserves_identifiers() -> None:
    """Caption cleanup keeps identifiers intact while fixing paths, dashes, and quotes."""
    assert to_caption_text("src/routes/webhooks.ts") == "webhooks.ts"
    assert to_caption_text("timing\u2011safe") == "timing-safe"
    assert to_caption_text("express.json") == "express.json"
    assert to_caption_text("JSON\u2014how") == "JSON, how"
    raw = "Check \u201ca/b/c.ts\u201d \u2013 it\u2019s `non\u2010blocking` \u2014 right?"
    assert to_caption_text(raw) == 'Check "c.ts", it\'s non-blocking, right?'


def test_to_speakable_required_identifier_cases() -> None:
    """TTS normalization expands camelCase, snake_case, dots, parens, and keeps acronyms/nums."""
    assert to_speakable("verifyWebhookSignature") == "verify webhook signature"
    assert to_speakable("express.json()") == "express dot json"
    assert to_speakable("req.body") == "req dot body"
    assert to_speakable("HMAC") == "HMAC"
    assert to_speakable("orders.ts") == "orders dot ts"
    assert to_speakable("timingSafeEqual") == "timing safe equal"
    assert to_speakable("snake_case_name") == "snake case name"


def test_to_speakable_dashes_paths_and_numbers() -> None:
    """Paths, dashes, quotes, backticks, and numbers are handled cleanly for speech."""
    assert to_speakable("src/routes/webhooks.ts") == "webhooks dot ts"
    assert to_speakable("timing\u2011safe") == "timing-safe"
    assert to_speakable("JSON\u2014how") == "JSON, how"
    assert to_speakable("Use `SHA256` version 1.5 with `express.json()`?") == (
        "Use SHA256 version 1.5 with express dot json?"
    )
