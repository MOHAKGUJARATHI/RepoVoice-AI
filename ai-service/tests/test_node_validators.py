from app.builder.claims import ResumeClaim
from app.builder.node_validators import dedupe_nodes_by_seed, validate_node_draft
from app.builder.planning import EvidenceBundle, NodePlan
from app.builder.schemas import NodeDraft, Probes, QuestionNode
from app.ingest.claim_mapping import CrossCheckFinding


def _valid_draft(**overrides: object) -> NodeDraft:
    base: dict[str, object] = {
        "concept": "JWT verification flow",
        "seed_question": (
            "How did you handle expired tokens and rotation inside your login "
            "flow when users stayed signed in across tabs?"
        ),
        "expected_signals": [
            "signature expiry check",
            "refresh token rotation",
            "revocation strategy",
        ],
        "common_wrong_answers": ["Tokens never expire in local testing."],
        "probes": Probes(
            clarify=["What exact error response does your API return for expired sessions?"],
            edge_case=["What happens if a revoked token arrives right after a password change?"],
            trade_off=["Why did you choose stateless tokens over server-side session storage?"],
            scale=["How would token verification behave under ten times your normal traffic?"],
        ),
        "difficulty": 2,
    }
    base.update(overrides)
    return NodeDraft.model_validate(base)


def _code_plan() -> NodePlan:
    return NodePlan(
        plan_id="p1",
        node_type="code",
        source="claim",
        claim=ResumeClaim(
            id="c1",
            text="Added JWT auth.",
            quote="Added JWT auth.",
            technologies=["JWT"],
        ),
        technologies=["JWT"],
        evidence=[
            EvidenceBundle(
                file="src/auth.js",
                symbol="verifyToken",
                start_line=1,
                end_line=10,
                snippet="function verifyToken(req) { return jwt.verify(req.token, key); }",
            )
        ],
        priority=20,
    )


def test_valid_code_draft_passes() -> None:
    res = validate_node_draft(_valid_draft(), _code_plan(), None, "github")
    assert res.is_valid, res.violations


def test_hallucinated_identifier_and_signal_removal() -> None:
    draft = _valid_draft(
        seed_question=(
            "How did fakeHelperFunc handle expired tokens and rotation when users stayed "
            "signed in across multiple browser tabs today?"
        ),
        expected_signals=[
            "signature expiry check",
            "refresh token rotation",
            "revocation strategy",
            "uses ghostCacheManager helper",
        ],
    )
    res = validate_node_draft(draft, _code_plan(), None, "github")
    assert not res.is_valid
    assert any(
        v.rule == "seed_unknown_identifier" and "fakeHelperFunc" in v.tokens
        for v in res.violations
    )
    assert res.signals_removed == 1
    assert len(res.draft.expected_signals) == 3


def test_resume_only_forbids_file_paths() -> None:
    plan = NodePlan(
        plan_id="p1",
        node_type="claim",
        source="claim",
        claim=ResumeClaim(id="c1", text="Built caching.", quote="Built caching."),
        technologies=["Redis"],
        priority=10,
    )
    draft = _valid_draft(
        seed_question=(
            "How did you design caching inside src/cache.js to keep data fresh "
            "when records changed frequently in production traffic?"
        )
    )
    res = validate_node_draft(draft, plan, None, "resume_only")
    assert any(v.rule == "seed_unknown_identifier" for v in res.violations)


def test_answer_leak_markdown_two_qmarks_word_count_and_too_many_ids() -> None:
    draft = _valid_draft(
        seed_question=(
            "Why use signature expiry check and refresh token rotation in auth? "
            "And what about `revocation strategy` too?"
        ),
        expected_signals=[
            "signature expiry check",
            "refresh token rotation",
            "revocation strategy",
        ],
    )
    rules = {v.rule for v in validate_node_draft(draft, _code_plan(), None, "github").violations}
    assert "seed_question_mark_count" in rules
    assert "seed_markdown" in rules
    assert "seed_answer_leak" in rules

    too_many_ids = _valid_draft(
        seed_question=(
            "How do verifyToken, refreshAccessToken, and buildAuthHeader coordinate "
            "whenever a user signs in across multiple active sessions?"
        )
    )
    rules2 = {
        v.rule for v in validate_node_draft(too_many_ids, _code_plan(), None, "github").violations
    }
    assert "seed_too_many_identifiers" in rules2


def test_cross_check_wording_neutral_vs_accusatory() -> None:
    cc_plan = NodePlan(
        plan_id="p2",
        node_type="cross_check",
        source="cross_check",
        technologies=["Redis"],
        finding=CrossCheckFinding(
            technology="Redis",
            status="missing",
            evidence=[],
            confidence="high",
            note="none",
        ),
        priority=500,
    )
    good = _valid_draft(
        seed_question=(
            "Redis appears on your resume, though it was not visible in the repository; "
            "where and how do you use it?"
        )
    )
    assert validate_node_draft(good, cc_plan, None, "github").is_valid

    bad = _valid_draft(
        seed_question=(
            "You claimed Redis on your resume, but it is missing and fake here; "
            "why did you write that anyway?"
        )
    )
    bad_rules = {v.rule for v in validate_node_draft(bad, cc_plan, None, "github").violations}
    assert "cross_check_accusatory" in bad_rules
    assert "cross_check_missing_hedge" in bad_rules


def test_dedupe_nodes_by_seed() -> None:
    d = _valid_draft()
    n1 = QuestionNode(
        node_id="n1",
        source_mode="github",
        node_type="code",
        source="claim",
        concept="c",
        seed_question=d.seed_question,
        expected_signals=d.expected_signals,
        common_wrong_answers=d.common_wrong_answers,
        probes=d.probes,
        difficulty=2,
    )
    n2 = n1.model_copy(update={"node_id": "n2"})
    n3 = n1.model_copy(
        update={
            "node_id": "n3",
            "seed_question": (
                "How do you handle webhook retry storms when Stripe sends duplicate events "
                "over several minutes to your endpoint?"
            ),
        }
    )
    kept, dropped = dedupe_nodes_by_seed([n1, n2, n3])
    assert [n.node_id for n in kept] == ["n1", "n3"]
    assert dropped == 1
