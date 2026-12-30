from app.builder.schemas import (
    BuilderStats,
    CrossCheckSummary,
    GroundingRef,
    Probes,
    QuestionGraph,
    QuestionGraphMeta,
    QuestionNode,
)
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE
from app.voice.stt_vocab import (
    BASE_TECH_TERMS,
    MAX_KEYTERM_COUNT,
    MAX_KEYTERM_TOKENS,
    build_keyterms,
    build_session_keyterms,
    estimate_keyterm_tokens,
    extract_node_keyterms,
)


def test_base_tech_terms_size_and_core_terms() -> None:
    """Base vocabulary includes ~80 software-interview terms."""
    assert len(BASE_TECH_TERMS) >= 75
    for expected in ("express", "HMAC", "MongoDB", "JWT", "Redis", "FastAPI", "useEffect", "CORS"):
        assert expected in BASE_TECH_TERMS


def test_build_keyterms_prioritizes_session_and_dedupes_case_insensitively() -> None:
    """Session terms appear first and win case-insensitive deduplication over base terms."""
    result = build_keyterms(
        ["verifyWebhookSignature", "hmac", "  Redis  ", ""],
        base_terms=["HMAC", "Redis", "Docker", "JWT"],
    )
    assert result == ["verifyWebhookSignature", "hmac", "Redis", "Docker", "JWT"]


def test_build_keyterms_enforces_count_cap() -> None:
    """Result never exceeds max_count."""
    session = [f"term{i}" for i in range(15)]
    base = [f"base{i}" for i in range(20)]
    result = build_keyterms(session, base_terms=base, max_count=10, max_tokens=500)
    assert len(result) == 10
    assert result == session[:10]


def test_build_keyterms_enforces_token_cap_with_session_priority() -> None:
    """Result respects the documented 500-token cap while prioritizing session terms."""
    long_session = ["verifyWebhookSignature", "stripeWebhookSecret", "idempotencyKeyHeader"]
    base = [f"customServiceToken{i}" for i in range(200)]
    result = build_keyterms(long_session, base_terms=base, max_count=100, max_tokens=30)
    total_tokens = sum(estimate_keyterm_tokens(term) for term in result)
    assert total_tokens <= 30
    assert result[:3] == long_session


def test_default_build_keyterms_fits_deepgram_limits() -> None:
    """Production sample node keyterms stay strictly within Deepgram Nova-3 limits."""
    node_terms = extract_node_keyterms(SAMPLE_WEBHOOK_NODE)
    assert "verifyWebhookSignature" in node_terms
    assert "webhooks.ts" in node_terms
    merged = build_keyterms(node_terms)
    assert len(merged) <= MAX_KEYTERM_COUNT
    assert sum(estimate_keyterm_tokens(term) for term in merged) <= MAX_KEYTERM_TOKENS


def test_build_session_keyterms_priority_split_dedupe_cap_and_safety() -> None:
    """Node identifiers come first (camelCase kept + split); emails/secrets filtered; capped."""
    graph = QuestionGraph(
        nodes=[
            QuestionNode(
                node_id="n1",
                source_mode="github",
                node_type="code",
                source="claim",
                file_ref="backend/middlewares/checkApiRequestLimit.js:4",
                resume_claim=(
                    "Used Redis, JWT, and contact dev@example.com with sk-1234567890abcdef"
                ),
                concept="Rate limiting middleware",
                seed_question="How does checkApiRequestLimit decide quotas?",
                expected_signals=["verifies JWT with MongoDB", "returns 429 error"],
                common_wrong_answers=[],
                probes=Probes(clarify=["q?"], edge_case=["q?"], trade_off=["q?"], scale=["q?"]),
                difficulty=2,
                grounding=[
                    GroundingRef(
                        file="backend/middlewares/checkApiRequestLimit.js",
                        start_line=4,
                        end_line=20,
                        symbol="checkApiRequestLimit",
                    )
                ],
            )
        ],
        order=["n1"],
        meta=QuestionGraphMeta(
            mode="github",
            project_name="PayHub",
            builder_stats=BuilderStats(),
            cross_check_summary=[
                CrossCheckSummary(technology="Stripe", status="found", confidence="high"),
                CrossCheckSummary(technology="Stripe", status="found", confidence="high"),
            ],
            created_at="2026-12-30T00:00:00+00:00",
        ),
    )
    terms = build_session_keyterms(graph)
    assert len(terms) <= MAX_KEYTERM_COUNT
    assert sum(estimate_keyterm_tokens(t) for t in terms) <= MAX_KEYTERM_TOKENS
    assert len({t.casefold() for t in terms}) == len(terms)
    assert "checkApiRequestLimit" in terms
    assert any(t.casefold() == "limit" for t in terms)
    assert terms.index("checkApiRequestLimit") < terms.index("PayHub")
    assert terms.index("PayHub") < terms.index("Stripe")
    assert all("@" not in t for t in terms)
    assert all("sk-" not in t for t in terms)
