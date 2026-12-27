from app.voice.speakable import polish_question_caption, to_caption_text, to_speakable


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


def test_polish_question_caption_cases() -> None:
    """Continuation openers lowercase ordinary starters while preserving identifiers/acronyms."""
    assert polish_question_caption("So,", "What happens next?") == "what happens next?"
    assert polish_question_caption("Okay, so", "How does that work?") == "how does that work?"
    assert (
        polish_question_caption("So,", "HMAC checks the raw body?") == "HMAC checks the raw body?"
    )
    assert polish_question_caption("So,", "JSON parsing runs first?") == "JSON parsing runs first?"
    assert polish_question_caption("So,", "I noticed a retry bug?") == "I noticed a retry bug?"
    assert polish_question_caption("So,", "I'm curious why?") == "I'm curious why?"
    assert polish_question_caption("So,", "express.json runs first?") == "express.json runs first?"
    assert (
        polish_question_caption("So,", "verifyWebhookSignature checks it?")
        == "verifyWebhookSignature checks it?"
    )
    assert polish_question_caption("So,", "UseEffect runs twice?") == "UseEffect runs twice?"
    assert polish_question_caption("Okay.", "What happens next?") == "What happens next?"
    assert polish_question_caption("Alright.", "How does that work?") == "How does that work?"
    assert polish_question_caption("", "What happens next?") == "What happens next?"
    assert polish_question_caption("So,", "") == ""
