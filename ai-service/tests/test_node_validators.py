from app.builder.claims import ResumeClaim
from app.builder.node_prompts import extract_behavior_hints
from app.builder.node_validators import (
    dedupe_nodes_by_seed,
    extract_seed_opening,
    validate_node_draft,
)
from app.builder.planning import EvidenceBundle, NodePlan
from app.builder.schemas import NodeDraft, Probes, QuestionNode
from app.ingest.claim_mapping import CrossCheckFinding


def _valid_draft(**overrides: object) -> NodeDraft:
    base: dict[str, object] = {
        "concept": "JWT verification flow",
        "seed_question": (
            "How does your login flow handle expired tokens when users stay signed in?"
        ),
        "expected_signals": [
            "signature expiry check",
            "refresh token rotation",
            "revocation strategy",
        ],
        "common_wrong_answers": ["Tokens never expire in local testing."],
        "probes": Probes(
            clarify=["What exact error response does your API return for expired sessions?"],
            edge_case=["What happens if a revoked token arrives after a password change?"],
            trade_off=["Why did you choose stateless tokens instead of server-side sessions?"],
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
        project_name="PayHub",
        project_technologies=["JWT", "Express"],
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
            "How did fakeHelperFunc handle expired tokens when users stayed signed in across tabs?"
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
        project_name="CacheApp",
        project_technologies=["Redis"],
        claim=ResumeClaim(id="c1", text="Built caching.", quote="Built caching."),
        technologies=["Redis"],
        priority=10,
    )
    draft = _valid_draft(
        seed_question=(
            "How did you design caching inside src/cache.js for frequent production updates?"
        )
    )
    res = validate_node_draft(draft, plan, None, "resume_only")
    assert any(v.rule == "seed_unknown_identifier" for v in res.violations)


def test_answer_leak_markdown_two_qmarks_and_too_many_ids() -> None:
    draft = _valid_draft(
        seed_question=(
            "Why use signature expiry check? And what about `revocation strategy` too?"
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
            "How do verifyToken, refreshAccessToken, and buildAuthHeader coordinate user sessions?"
        )
    )
    rules2 = {
        v.rule for v in validate_node_draft(too_many_ids, _code_plan(), None, "github").violations
    }
    assert "seed_too_many_identifiers" in rules2


def test_technology_premise_validator_rules() -> None:
    """Blocks unsupported tech in seed/clarify/edge_case; allows hypothetical trade_off."""
    dashboard_plan = NodePlan(
        plan_id="p2",
        node_type="claim",
        source="claim",
        project_name="EAR Dashboard",
        project_technologies=["React", "Vercel"],
        claim=ResumeClaim(
            id="c7",
            text="Created live EAR analytics dashboard and deployed on Vercel.",
            quote="Created live EAR analytics dashboard and deployed on Vercel.",
            technologies=["Vercel"],
        ),
        technologies=["Vercel"],
        priority=50,
    )
    bad_probe = _valid_draft(
        seed_question=(
            "How did you deploy the live EAR dashboard on Vercel for smooth updates?"
        ),
        probes=Probes(
            clarify=["How did you manage JWT authentication for the dashboard requests?"],
            edge_case=["What happens on Vercel when a dashboard update request fails?"],
            trade_off=["Why did you choose Vercel instead of Docker for hosting this dashboard?"],
            scale=["How would your dashboard stay fast under ten times more traffic?"],
        ),
    )
    res_bad = validate_node_draft(bad_probe, dashboard_plan, None, "resume_only")
    tech_viols = [v for v in res_bad.violations if v.rule == "question_unsupported_technology"]
    assert len(tech_viols) == 1
    assert "JWT" in tech_viols[0].tokens

    mongo_overview = NodePlan(
        plan_id="p1",
        node_type="overview",
        source="overview",
        project_name="Content App",
        project_technologies=["MongoDB", "Express", "React"],
        technologies=["MongoDB", "Express", "React"],
        priority=1000,
    )
    bad_overview = _valid_draft(
        seed_question=(
            "Can you walk me through how MongoDB and MySQL fit inside Content App?"
        ),
        probes=Probes(
            clarify=["How does MongoDB store user records during normal application usage?"],
            edge_case=["What happens when MongoDB becomes unreachable during a write request?"],
            trade_off=["Why would you choose Postgres instead of MongoDB for relational data?"],
            scale=["How would MongoDB scale if ten times more users joined tomorrow?"],
        ),
    )
    res_ov = validate_node_draft(bad_overview, mongo_overview, None, "resume_only")
    ov_tech = [v for v in res_ov.violations if v.rule == "question_unsupported_technology"]
    assert len(ov_tech) == 1
    assert "MySQL" in ov_tech[0].tokens
    # Legitimate "instead of" trade-off mentioning Postgres MUST pass!
    assert not any("Postgres" in v.tokens for v in ov_tech)


def test_voice_quality_single_ask_walkthrough_references_and_opening() -> None:
    """Tests exact live violating seeds for multi-ask, walkthrough, references, and opening."""
    plan = _code_plan()

    # Exact live violating seed 1: serial clauses + non-overview walkthrough + >22 words
    s1 = (
        "Can you walk me through how the isAuthenticated middleware validates a JWT, "
        "retrieves the user, and handles cases where the token is missing or invalid?"
    )
    res1 = validate_node_draft(_valid_draft(seed_question=s1), plan, None, "github")
    r1 = {v.rule for v in res1.violations}
    assert "seed_word_count" in r1
    assert "seed_forbidden_walkthrough" in r1
    assert "seed_multi_ask" in r1

    # Exact live violating seed 2: "why ... and how ..."
    s2 = (
        "Can you explain why you chose a cron schedule to deactivate expired trial users "
        "and how you ensure this process runs reliably each day?"
    )
    res2 = validate_node_draft(_valid_draft(seed_question=s2), plan, None, "github")
    r2 = {v.rule for v in res2.violations}
    assert "seed_multi_ask" in r2

    # Exact live violating seed 3: ", and why ..."
    s3 = (
        "How did you design the trial subscription system to enforce per-user generation "
        "limits using MongoDB, and why choose that approach?"
    )
    res3 = validate_node_draft(_valid_draft(seed_question=s3), plan, None, "github")
    r3 = {v.rule for v in res3.violations}
    assert "seed_multi_ask" in r3

    # Exact live violating seed 4: "this errorHandler"
    s4 = (
        "Can you explain why this errorHandler sets the status code and conditionally "
        "includes stack traces?"
    )
    res4 = validate_node_draft(_valid_draft(seed_question=s4), plan, None, "github")
    r4 = {v.rule for v in res4.violations}
    assert "seed_forbidden_reference" in r4

    # Forbidden phrases: "the above", "the code", "the snippet", "this function"
    for phrase in ("the above", "the code", "the snippet", "this function"):
        bad_q = f"What happens when {phrase} fails during login under heavy load today?"
        rr = {
            v.rule
            for v in validate_node_draft(
                _valid_draft(seed_question=bad_q), plan, None, "github"
            ).violations
        }
        assert "seed_forbidden_reference" in rr or "seed_banned_phrase" in rr

    # Overview node IS allowed to use "Can you walk me through"
    ov_plan = plan.model_copy(update={"node_type": "overview", "source": "overview"})
    ov_ok = _valid_draft(
        seed_question="Can you walk me through how PayHub handles login flows end to end?"
    )
    assert validate_node_draft(ov_ok, ov_plan, None, "github").is_valid

    # Opening diversity check
    opening = extract_seed_opening(
        "How does your login flow handle expired tokens when users stay signed in?"
    )
    assert opening == "how does your"
    dup_res = validate_node_draft(
        _valid_draft(), plan, None, "github", avoid_openings=["How does your"]
    )
    assert any(v.rule == "seed_duplicate_opening" for v in dup_res.violations)


def test_behavior_hints_and_no_false_limit_premise() -> None:
    """Behavior hints extract calls/returns; Payment+save handler cannot claim enforcing limits."""
    snippet = (
        "async function handleFreeSubscription(req, res) {\n"
        "  // shouldIgnoreComment()\n"
        "  const ok = shouldRenewSubscriptionPlan(user);\n"
        "  if (!ok) return res.status(403).json({ msg: 'no' });\n"
        "  const payment = await Payment.create({ user: user._id });\n"
        "  await user.save();\n"
        "}"
    )
    hints = extract_behavior_hints(snippet)
    assert "shouldRenewSubscriptionPlan" in hints.calls
    assert "Payment.create" in hints.calls
    assert "user.save" in hints.calls
    assert "shouldIgnoreComment" not in hints.calls
    assert "res.status(403)" in hints.returns

    # Handler with NO limit/403/quota hints must reject "enforces ... limit" premise!
    pay_only = (
        "async function recordPayment(req, res) {\n"
        "  await Payment.create({ amount: req.amount });\n"
        "  await user.save();\n"
        "}"
    )
    pay_plan = NodePlan(
        plan_id="p3",
        node_type="code",
        source="claim",
        project_name="PayHub",
        project_technologies=["MongoDB"],
        evidence=[
            EvidenceBundle(
                file="backend/pay.js",
                symbol="recordPayment",
                start_line=1,
                end_line=5,
                snippet=pay_only,
            )
        ],
        priority=20,
    )
    bad_premise = _valid_draft(
        seed_question=(
            "How does recordPayment enforce per-user generation limits when saving payment data?"
        )
    )
    rules = {
        v.rule for v in validate_node_draft(bad_premise, pay_plan, None, "github").violations
    }
    assert "unsupported_behavior_premise" in rules


def test_cross_check_wording_neutral_vs_accusatory() -> None:
    cc_plan = NodePlan(
        plan_id="p2",
        node_type="cross_check",
        source="cross_check",
        project_name="PayHub",
        project_technologies=["Redis"],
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
            "Redis was not visible in the repository; where do you use it?"
        )
    )
    assert validate_node_draft(good, cc_plan, None, "github").is_valid

    bad = _valid_draft(
        seed_question=(
            "You claimed Redis is missing and fake here; why write that anyway?"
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
                "How do you handle duplicate Stripe webhook events arriving over several minutes?"
            ),
        }
    )
    kept, dropped = dedupe_nodes_by_seed([n1, n2, n3])
    assert [n.node_id for n in kept] == ["n1", "n3"]
    assert dropped == 1


def test_allowed_identifiers_in_prompt_and_min_signals_two() -> None:
    """Prompt lists capped allowed_identifiers; 2 signals kept with signals_low=True."""
    from app.builder.node_prompts import build_node_messages, extract_allowed_identifiers

    plan = _code_plan()
    allowed = extract_allowed_identifiers(plan)
    assert "verifyToken" in allowed
    assert "auth.js" in allowed
    assert len(allowed) <= 40

    _sys, user = build_node_messages(
        plan,
        mode="github",
        project_name="PayHub",
        project_summary="Auth API.",
        tech_stack=["JWT"],
    )
    assert "allowed_identifiers:" in user
    assert "verifyToken" in user

    two_sigs = _valid_draft(expected_signals=["signature expiry check", "refresh token rotation"])
    res_low = validate_node_draft(two_sigs, plan, None, "github", min_signals=2)
    assert res_low.is_valid
    assert res_low.signals_low is True

    one_sig = _valid_draft(expected_signals=["signature expiry check"])
    res_too_low = validate_node_draft(one_sig, plan, None, "github", min_signals=2)
    assert not res_too_low.is_valid
    assert any(v.rule == "expected_signals_count" for v in res_too_low.violations)
