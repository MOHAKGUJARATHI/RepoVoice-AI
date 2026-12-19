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
    chunker = ClauseChunker(max_words=35)
    assert chunker.feed("Too short, ") == []
    first = chunker.feed("Wait, you didn't check raw bytes, ")
    assert first == ["Too short, Wait, you didn't check raw bytes,"]
    rest = chunker.feed("so how do you verify it?")
    assert rest == ["so how do you verify it?"]
    assert chunker.flush() == []


def test_clause_chunker_fourteen_word_fallback_without_boundary() -> None:
    """First chunk emits at 14 words when no clause boundary appears."""
    chunker = ClauseChunker(max_words=35)
    text = (
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
    )
    chunks = chunker.feed(text)
    assert len(chunks) == 1
    assert len(chunks[0].split()) == 14
    assert chunker.flush() == ["fifteen"]


def test_clause_chunker_fourteen_word_fallback_does_not_split_partial_word() -> None:
    """Streaming token splits on word 14 wait for a boundary before emitting."""
    chunker = ClauseChunker(max_words=35)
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
    chunks = chunker.feed(raw)
    combined = " ".join(chunks)
    assert "*" not in combined
    assert "`" not in combined
    assert '"' not in combined
    assert "Don't" in combined
    assert chunker.reached_limit is True
    assert chunker.words_emitted == 8
    assert chunker.feed("extra words ignored") == []
    assert chunker.flush() == []
