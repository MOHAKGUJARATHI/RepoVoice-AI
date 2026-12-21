from app.voice.reply_parser import ClauseChunker, ReplyParser


def test_reply_parser_valid_state() -> None:
    """Valid STATE|sentence extracts state and returns spoken text."""
    parser = ReplyParser(suggested_state="CLARIFY")
    text = parser.feed("TRADE_OFF|Why pick raw body over parsed JSON?")
    assert parser.state == "TRADE_OFF"
    assert text == "Why pick raw body over parsed JSON?"


def test_reply_parser_lowercase_state() -> None:
    """Lowercase state prefix is normalized to uppercase."""
    parser = ReplyParser(suggested_state="CLARIFY")
    text = parser.feed("edge_case|What happens on retry?")
    assert parser.state == "EDGE_CASE"
    assert text == "What happens on retry?"


def test_reply_parser_state_split_across_chunks() -> None:
    """State split across multiple streamed chunks resolves accurately."""
    parser = ReplyParser(suggested_state="CLARIFY")
    assert parser.feed("SCALE") == ""
    assert parser.state is None
    assert parser.feed("_STR") == ""
    assert parser.state is None
    out = parser.feed("ESS|What breaks at ten thousand requests?")
    assert parser.state == "SCALE_STRESS"
    assert out == "What breaks at ten thousand requests?"
    assert parser.feed(" More?") == " More?"


def test_reply_parser_invalid_format_falls_back_to_suggested_state() -> None:
    """Unknown state or missing pipe within 20 chars falls back to suggested_state."""
    p_unknown = ReplyParser(suggested_state="PIVOT")
    out_unknown = p_unknown.feed("BOGUS|Hello there?")
    assert p_unknown.state == "PIVOT"
    assert out_unknown == "BOGUS|Hello there?"

    p_no_pipe = ReplyParser(suggested_state="CLARIFY")
    out_long = p_no_pipe.feed("This sentence definitely has no pipe separator at all.")
    assert p_no_pipe.state == "CLARIFY"
    assert out_long == "This sentence definitely has no pipe separator at all."

    p_short = ReplyParser(suggested_state="EDGE_CASE")
    assert p_short.feed("Short reply?") == ""
    assert p_short.flush() == "Short reply?"
    assert p_short.state == "EDGE_CASE"


def test_clause_chunker_first_chunk_min_six_words_and_boundary() -> None:
    """First chunk emits at >=6 words with clause boundary; next chunk at sentence boundary."""
    chunker = ClauseChunker(max_words=35, mode="clause")
    assert chunker.feed("Too short, ") == []
    first = chunker.feed("Wait, you didn't check raw bytes, ")
    assert first == ["Too short, Wait, you didn't check raw bytes,"]
    rest = chunker.feed("so how do you verify it?")
    assert rest == ["so how do you verify it?"]
    assert chunker.flush() == []


def test_clause_chunker_fourteen_word_fallback_without_boundary() -> None:
    """First chunk emits at 14 words when no clause boundary appears."""
    chunker = ClauseChunker(max_words=35, mode="clause")
    text = (
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
    )
    chunks = chunker.feed(text)
    assert len(chunks) == 1
    assert len(chunks[0].split()) == 14
    assert chunker.flush() == ["fifteen"]


def test_clause_chunker_fourteen_word_fallback_does_not_split_partial_word() -> None:
    """Streaming token splits on word 14 wait for a boundary before emitting."""
    chunker = ClauseChunker(max_words=35, mode="clause")
    first_part = "one two three four five six seven eight nine ten eleven twelve thirteen H"
    assert chunker.feed(first_part) == []
    chunks = chunker.feed("MAC and more")
    assert chunks == [
        "one two three four five six seven eight nine ten eleven twelve thirteen HMAC"
    ]
    assert chunker.flush() == ["and more"]


def test_clause_chunker_enforces_word_cap_and_strips_markdown() -> None:
    """Markdown, bullets, and double quotes are stripped while contractions stay intact."""
    chunker = ClauseChunker(max_words=8)
    raw = '- **Don\'t** parse `"JSON"` first, because *it\'s* gonna break signatures really fast.'
    chunks = chunker.feed(raw) + chunker.flush()
    combined = " ".join(chunks)
    assert "*" not in combined
    assert "`" not in combined
    assert '"' not in combined
    assert "Don't" in combined
    assert chunker.reached_limit is True
    assert chunker.words_emitted == 8
    assert chunker.feed("extra words ignored") == []
    assert chunker.flush() == []


def test_clause_chunker_does_not_split_inside_dotted_identifiers_or_versions() -> None:
    """Dots inside express.json, orders.ts, e.g., and v1.2 never act as sentence boundaries."""
    chunker = ClauseChunker(max_words=35, mode="clause")
    text = (
        "Why call express.json inside orders.ts for v1.2 routes, "
        "e.g., before raw HMAC checks run? That breaks signatures."
    )
    chunks = chunker.feed(text) + chunker.flush()
    combined = " ".join(chunks)
    assert "express.json" in combined
    assert "orders.ts" in combined
    assert "v1.2" in combined
    assert "e.g.," in combined
    assert not any(c.endswith("express.") for c in chunks)
    assert not any(c.endswith("orders.") for c in chunks)
    assert not any(c.endswith("v1.") for c in chunks)


def test_clause_chunker_keeps_dotted_identifier_split_across_stream_chunks() -> None:
    """Dot arriving at end of a chunk waits for the next token before deciding boundary."""
    chunker = ClauseChunker(max_words=35)
    assert chunker.feed("I see you parse JSON with express.") == []
    # Dot followed by 'json' is an identifier, not a sentence boundary.
    assert chunker.feed("json inside orders.") == []
    assert chunker.feed("ts for v1.") == []
    assert chunker.feed("2 webhooks.") == []
    # Dot followed by whitespace IS a real sentence boundary.
    chunks = chunker.feed(" Next question?")
    assert chunks == [
        "I see you parse JSON with express.json inside orders.ts for v1.2 webhooks.",
        "Next question?",
    ]
    assert chunker.flush() == []


def test_sentence_mode_never_splits_on_comma_or_dash_or_14_words() -> None:
    """Default sentence mode holds commas, dashes, and >14 words until a sentence end."""
    chunker = ClauseChunker(max_words=35)
    assert chunker.mode == "sentence"
    assert chunker.feed("one two three four five six, ") == []
    assert chunker.feed("seven eight nine - ten eleven twelve thirteen fourteen fifteen ") == []
    out = chunker.feed("sixteen? Next sentence")
    assert out == [
        "one two three four five six, seven eight nine - ten eleven twelve thirteen fourteen "
        "fifteen sixteen?"
    ]
    assert chunker.flush() == ["Next sentence"]


def test_sentence_mode_ignores_identifiers_abbreviations_and_flushes_at_cap() -> None:
    """express.json, e.g., orders.ts, v1.2, and ellipsis do not split; word cap flushes."""
    chunker = ClauseChunker(max_words=35)
    assert chunker.feed("Use express.json in orders.ts, e.g. for v1.2 routes...") == []
    out = chunker.feed(" Does that fail? Second.")
    assert out == ["Use express.json in orders.ts, e.g. for v1.2 routes... Does that fail?"]
    assert chunker.flush() == ["Second."]

    capped = ClauseChunker(max_words=6)
    assert capped.feed("one two three four five") == []
    cap_chunks = capped.feed(" six seven eight")
    assert cap_chunks == ["one two three four five six"]
    assert capped.reached_limit is True
    assert capped.flush() == []
