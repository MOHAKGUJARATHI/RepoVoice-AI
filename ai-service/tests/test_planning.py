from app.builder.claims import ResumeClaim, ResumeClaims, ResumeProject
from app.builder.planning import plan_nodes, symbol_name_overlap
from app.builder.project_match import select_project
from app.config import Settings
from app.ingest.code_index import build_code_index
from app.ingest.repo_snapshot import RepoSnapshot, SnapshotFile, SnapshotStats
from app.ingest.repo_url import RepoRef


def _build_index(files: list[tuple[str, str, str]]):
    snaps = [
        SnapshotFile(path=p, language=lang, size=len(txt), text=txt, dropped=False)
        for p, lang, txt in files
    ]
    return build_code_index(
        RepoSnapshot(
            repo=RepoRef(
                owner="octo",
                repo="pay",
                canonical_url="https://github.com/octo/pay",
            ),
            files=snaps,
            warnings=[],
            stats=SnapshotStats(
                clone_ms=1.0,
                files_seen=len(snaps),
                files_kept=len(snaps),
                files_dropped_for_secrets=0,
                skipped_by_reason={},
                total_bytes_read=sum(s.size for s in snaps),
                languages={},
            ),
        )
    )


def test_plan_nodes_github_mode_rules_and_determinism() -> None:
    """Overview first, cross_check in first 3 (missing+high only), distinct symbols, <=2/file."""
    idx = _build_index(
        [
            (
                "package.json",
                "json",
                '{"dependencies":{"express":"^4","jsonwebtoken":"^9","stripe":"^14"}}',
            ),
            (
                "src/auth.js",
                "javascript",
                "\n".join(
                    [
                        'const jwt = require("jsonwebtoken");',
                        "function login(req, res) {",
                        "  return jwt.sign({ id: 1 }, process.env.JWT_SECRET);",
                        "}",
                        "function verify(req, res) {",
                        "  return jwt.verify(req.token, process.env.JWT_SECRET);",
                        "}",
                        "function refresh(req, res) {",
                        "  return jwt.sign({ id: 2 }, process.env.JWT_SECRET);",
                        "}",
                    ]
                ),
            ),
            (
                "src/webhook.js",
                "javascript",
                "\n".join(
                    [
                        'const crypto = require("crypto");',
                        "function handleWebhook(req, res) {",
                        "  const h = crypto.createHmac('sha256', process.env.HOOK_SECRET);",
                        "  return h;",
                        "}",
                    ]
                ),
            ),
        ]
    )
    rc = ResumeClaims(
        projects=[
            ResumeProject(
                name="Pay API",
                summary="Payments and JWT auth.",
                technologies=["JWT", "Stripe", "Redis", "Kubernetes"],
                claims=[
                    ResumeClaim(
                        id="c1",
                        text="Implemented JWT login, verify, and refresh.",
                        technologies=["JWT"],
                    ),
                    ResumeClaim(
                        id="c2",
                        text="Handled webhook HMAC signatures.",
                        technologies=["Stripe"],
                    ),
                    ResumeClaim(
                        id="c3",
                        text="Cached sessions in Redis on Kubernetes.",
                        technologies=["Redis", "Kubernetes"],
                    ),
                ],
            )
        ]
    )
    sel = select_project(rc, None, idx)
    settings = Settings(graph_max_nodes=6, graph_max_claims=8)
    plans_a = plan_nodes(sel, idx, settings)
    plans_b = plan_nodes(sel, idx, settings)

    assert [p.model_dump() for p in plans_a] == [p.model_dump() for p in plans_b]
    assert len(plans_a) <= 6
    assert plans_a[0].node_type == "overview"
    assert plans_a[0].source == "overview"
    assert plans_a[0].evidence == []

    cc_indices = [i for i, p in enumerate(plans_a) if p.node_type == "cross_check"]
    assert cc_indices and cc_indices[0] <= 2
    cc_techs = {p.finding.technology for p in plans_a if p.finding is not None}
    assert cc_techs == {"Redis"}

    code_plans = [p for p in plans_a if p.node_type == "code"]
    assert code_plans
    file_counts: dict[str, int] = {}
    seen_keys: set[tuple[str, str]] = set()
    for cp in code_plans:
        ev = cp.evidence[0]
        assert ev.symbol is not None
        file_counts[ev.file] = file_counts.get(ev.file, 0) + 1
        key = (ev.file, ev.symbol or ev.route or str(ev.start_line))
        assert key not in seen_keys
        seen_keys.add(key)
    assert all(cnt <= 2 for cnt in file_counts.values())


def test_discovery_picks_cron_callback_and_auth_middleware_with_topics() -> None:
    """Discovery plans pick symbol-enclosed cron callback and auth middleware with topics."""
    assert symbol_name_overlap("generateWithOpenAI", "generateWithOpenAICompatible") > 0.6
    idx = _build_index(
        [
            (
                "package.json",
                "json",
                '{"dependencies":{"express":"^4","jsonwebtoken":"^9","node-cron":"^3","cors":"^2"}}',
            ),
            (
                "src/jobs.js",
                "javascript",
                "\n".join(
                    [
                        'const cron = require("node-cron");',
                        'cron.schedule("0 * * * *", async () => {',
                        '  return cron.schedule("0 0 * * *", () => {});',
                        "});",
                    ]
                ),
            ),
            (
                "src/auth.js",
                "javascript",
                "\n".join(
                    [
                        'const jwt = require("jsonwebtoken");',
                        "function requireAuth(req, res, next) {",
                        "  return jwt.verify(req.token, process.env.JWT_SECRET);",
                        "}",
                    ]
                ),
            ),
        ]
    )
    rc = ResumeClaims(
        projects=[
            ResumeProject(
                name="App",
                summary="API app.",
                technologies=[],
                claims=[],
            )
        ]
    )
    sel = select_project(rc, None, idx)
    plans = plan_nodes(sel, idx, Settings(graph_max_nodes=6, graph_max_claims=8))
    disc = [p for p in plans if p.source == "discovery"]
    assert len(disc) == 2
    by_tag = {p.technologies[0]: p for p in disc}
    assert by_tag["queue"].topic == "scheduled job"
    assert by_tag["queue"].evidence[0].symbol is not None
    assert "cron.schedule" in by_tag["queue"].evidence[0].symbol
    assert by_tag["jwt"].topic == "auth middleware"
    assert by_tag["jwt"].evidence[0].symbol == "requireAuth"


def test_discovery_excludes_cors_only_repo() -> None:
    """A cors-only repo produces zero discovery plans."""
    idx = _build_index(
        [
            ("package.json", "json", '{"dependencies":{"express":"^4","cors":"^2"}}'),
            (
                "src/server.js",
                "javascript",
                'const cors = require("cors");\nfunction setup(app) { return app.use(cors()); }\n',
            ),
        ]
    )
    sel = select_project(
        ResumeClaims(projects=[ResumeProject(name="App", summary="Web app.")]),
        None,
        idx,
    )
    plans = plan_nodes(sel, idx, Settings(graph_max_nodes=6))
    assert [p for p in plans if p.source == "discovery"] == []


def test_plan_nodes_resume_only_mode() -> None:
    """Resume-only mode emits overview + claim plans ranked by tech specificity, no evidence."""
    rc = ResumeClaims(
        projects=[
            ResumeProject(
                name="App",
                summary="s",
                technologies=["React", "JWT", "Redis"],
                claims=[
                    ResumeClaim(id="c1", text="Short claim.", technologies=[]),
                    ResumeClaim(
                        id="c2",
                        text="Built JWT and Redis session cache.",
                        technologies=["JWT", "Redis"],
                    ),
                ],
            )
        ]
    )
    sel = select_project(rc, None, None)
    plans = plan_nodes(sel, None, Settings(graph_max_nodes=5))
    assert plans[0].node_type == "overview"
    assert plans[1].node_type == "claim"
    assert plans[1].claim is not None and plans[1].claim.id == "c2"
    assert all(p.evidence == [] for p in plans)
    assert all(p.node_type != "cross_check" for p in plans)
