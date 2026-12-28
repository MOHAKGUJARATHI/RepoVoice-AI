from app.ingest.claim_mapping import (
    Claim,
    crosscheck,
    map_claim_to_code,
    stem_token,
    tech_inventory,
)
from app.ingest.code_index import build_code_index
from app.ingest.repo_snapshot import RepoSnapshot, SnapshotFile, SnapshotStats
from app.ingest.repo_url import RepoRef


def _snapshot(files: list[SnapshotFile]) -> RepoSnapshot:
    return RepoSnapshot(
        repo=RepoRef(
            owner="octocat",
            repo="payments",
            canonical_url="https://github.com/octocat/payments",
        ),
        files=files,
        warnings=[],
        stats=SnapshotStats(
            clone_ms=1.0,
            files_seen=len(files),
            files_kept=len(files),
            files_dropped_for_secrets=0,
            skipped_by_reason={},
            total_bytes_read=sum(f.size for f in files),
            languages={},
        ),
    )


def _sf(path: str, lang: str, text: str) -> SnapshotFile:
    return SnapshotFile(path=path, language=lang, size=len(text), text=text, dropped=False)


def test_claim_mapping_ranks_webhook_first_with_synonyms_and_stable_ties() -> None:
    """Payment webhook claim ranks webhook handler first; tie-breaks deterministically."""
    files = [
        _sf("package.json", "json", '{"dependencies":{"express":"^4","stripe":"^14"}}'),
        _sf(
            "src/utils/strings.ts",
            "typescript",
            "export function slugify(text: string) { return text.toLowerCase(); }\n",
        ),
        _sf(
            "src/routes/webhooks.ts",
            "typescript",
            'import Stripe from "stripe";\n'
            'import crypto from "crypto";\n'
            "/** Handle Stripe payment webhook with HMAC check. */\n"
            "export function handlePaymentWebhook(req: any) {\n"
            "  return crypto.createHmac('sha256', 'k');\n"
            "}\n",
        ),
        _sf("src/a.ts", "typescript", "export function helperOne() { return 1; }\n"),
        _sf("src/b.ts", "typescript", "export function helperTwo() { return 2; }\n"),
    ]
    index = build_code_index(_snapshot(files))

    claim = Claim(
        id="c1",
        text="Built payment processing using Stripe webhooks",
        technologies=["Stripe"],
    )
    matches = map_claim_to_code(claim, index, top_k=5)
    assert matches
    assert matches[0].file == "src/routes/webhooks.ts"
    assert matches[0].symbol == "handlePaymentWebhook"

    tie_matches = map_claim_to_code(Claim(id="c2", text="helper"), index, top_k=5)
    assert [(m.file, m.symbol) for m in tie_matches] == [
        ("src/a.ts", "helperOne"),
        ("src/b.ts", "helperTwo"),
    ]


def test_crosscheck_found_missing_confidence_not_detectable_and_aliases() -> None:
    """Cross-check handles aliases, manifest-based confidence, and never flags not_detectable."""
    with_manifest = build_code_index(
        _snapshot(
            [
                _sf(
                    "package.json",
                    "json",
                    '{"dependencies":{"jsonwebtoken":"^9","mongoose":"^8","socket.io":"^4"}}',
                ),
                _sf("src/a.ts", "typescript", "export const a = 1;\n"),
                _sf("src/b.ts", "typescript", "export const b = 2;\n"),
                _sf("src/c.ts", "typescript", "export const c = 3;\n"),
            ]
        )
    )
    results = {
        f.technology: f
        for f in crosscheck(
            [
                "JSON Web Token",
                "MongoDB",
                "Socket.io",
                "Redis",
                "Kubernetes",
                "AWS",
                "Kafka",
                "scalable",
                "improved latency by 40%",
                "leadership",
            ],
            with_manifest,
        )
    }
    assert results["JSON Web Token"].status == "found"
    assert results["MongoDB"].status == "found"
    assert results["Socket.io"].status == "found"
    assert results["Redis"].status == "missing"
    assert results["Redis"].confidence == "high"
    non_detectable_items = (
        "Kubernetes",
        "AWS",
        "Kafka",
        "scalable",
        "improved latency by 40%",
        "leadership",
    )
    for non_det in non_detectable_items:
        assert results[non_det].status == "not_detectable"

    inv = tech_inventory(with_manifest)
    assert inv.dependencies == ["jsonwebtoken", "mongoose", "socket.io"]
    assert inv.capability_counts["jwt"] >= 1

    # Without a dependency manifest, missing confidence is medium.
    no_manifest = build_code_index(
        _snapshot(
            [
                _sf("src/a.js", "javascript", "export const a = 1;\n"),
                _sf("src/b.js", "javascript", "export const b = 2;\n"),
                _sf("src/c.js", "javascript", "export const c = 3;\n"),
            ]
        )
    )
    redis_finding = crosscheck(["Redis"], no_manifest)[0]
    assert redis_finding.status == "missing"
    assert redis_finding.confidence == "medium"


def test_cjs_content_generator_layout_symbol_evidence_and_routes() -> None:
    """Mirrors CONTENT-GENERATOR-V2 CJS layout: routes, asyncHandler, decoy helper, stripe."""
    files = [
        _sf(
            "backend/package.json",
            "json",
            '{"dependencies":{"express":"^4","jsonwebtoken":"^9","bcryptjs":"^2","stripe":"^14"}}',
        ),
        _sf(
            "backend/server.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    'const usersRouter = require("./routes/usersRouter");',
                    'const stripeRouter = require("./routes/stripeRouter");',
                    'const missingRouter = require("./routes/missingRouter");',
                    "const app = express();",
                    'app.use("/api/v1/users", usersRouter);',
                    'app.use("/api/v1/stripe", stripeRouter);',
                    'app.use("/api/v1/missing", missingRouter);',
                ]
            ),
        ),
        _sf(
            "backend/routes/usersRouter.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const usersRouter = express.Router();",
                    'const { register, login } = require("../controllers/usersController");',
                    'usersRouter.post("/register", validateInput, register);',
                    'usersRouter.post("/login", rateLimit, login);',
                    "module.exports = usersRouter;",
                ]
            ),
        ),
        _sf(
            "backend/routes/stripeRouter.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const stripeRouter = express.Router();",
                    'const { checkout } = require("../controllers/stripeController");',
                    'stripeRouter.post("/checkout", isAuthenticated, checkout);',
                    "module.exports = stripeRouter;",
                ]
            ),
        ),
        _sf(
            "backend/controllers/usersController.js",
            "javascript",
            "\n".join(
                [
                    'const asyncHandler = require("express-async-handler");',
                    'const jwt = require("jsonwebtoken");',
                    'const bcrypt = require("bcryptjs");',
                    "function sanitizeUser(user) {",
                    "  return { id: user.id, name: user.name };",
                    "}",
                    "const login = asyncHandler(async (req, res) => {",
                    "  const ok = await bcrypt.compare(req.body.pw, req.body.hash);",
                    "  const token = jwt.sign({ id: req.body.id }, process.env.JWT_SECRET);",
                    "  return { ok, token };",
                    "});",
                    "const register = asyncHandler(async (req, res) => {",
                    "  const hash = await bcrypt.hash(req.body.pw, 10);",
                    "  const token = jwt.sign({ id: 1 }, process.env.JWT_SECRET);",
                    "  return { hash, token };",
                    "});",
                    "module.exports = { register, login, sanitizeUser };",
                ]
            ),
        ),
        _sf(
            "backend/controllers/stripeController.js",
            "javascript",
            "\n".join(
                [
                    'const stripe = require("stripe")(process.env.STRIPE_SECRET_KEY);',
                    "async function checkout(req, res) {",
                    "  return stripe.paymentIntents.create({ amount: 100 });",
                    "}",
                    "module.exports = { checkout };",
                ]
            ),
        ),
    ]
    index = build_code_index(_snapshot(files))

    # Full path routes and middleware order preserved.
    by_route = {(r.method, r.full_path): r for r in index.routes}
    assert ("POST", "/api/v1/users/login") in by_route
    assert by_route[("POST", "/api/v1/users/login")].handlers == ["rateLimit", "login"]
    assert by_route[("POST", "/api/v1/users/login")].middleware == ["rateLimit"]
    assert by_route[("POST", "/api/v1/users/register")].handlers == ["validateInput", "register"]
    assert by_route[("POST", "/api/v1/stripe/checkout")].handlers == [
        "isAuthenticated",
        "checkout",
    ]
    assert by_route[("USE", "/api/v1/missing")].resolved is False

    # Stripe has import-level evidence in addition to package-level.
    stripe_kinds = {h.evidence_kind for h in index.capabilities if h.tag == "stripe"}
    assert {"package", "import"} <= stripe_kinds

    # Claim "user authentication with JWT" ranks login/register above sanitizeUser decoy.
    matches = map_claim_to_code(
        Claim(id="c1", text="user authentication with JWT", technologies=["JWT"]),
        index,
        top_k=5,
    )
    ranked_syms = [m.symbol for m in matches]
    assert "login" in ranked_syms
    assert "register" in ranked_syms
    if "sanitizeUser" in ranked_syms:
        assert ranked_syms.index("login") < ranked_syms.index("sanitizeUser")
        assert ranked_syms.index("register") < ranked_syms.index("sanitizeUser")
    else:
        assert matches[0].symbol in ("login", "register")

    login_match = next(m for m in matches if m.symbol == "login" and m.route is None)
    assert any(r.startswith("evidence_lines:") for r in login_match.reasons)
    assert any(m.route == "POST /api/v1/users/login" for m in matches)


def test_addendum_openai_router_async_handler_and_check_auth() -> None:
    """Mirrors real CONTENT-GENERATOR-V2 asyncHandler controllers, routers, and exports."""
    files = [
        _sf(
            "backend/package.json",
            "json",
            '{"dependencies":{"express":"^4","jsonwebtoken":"^9","bcryptjs":"^2"}}',
        ),
        _sf(
            "backend/server.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    'const usersRouter = require("./routes/usersRouter");',
                    'const openAIRouter = require("./routes/openAIRouter");',
                    'const stripeRouter = require("./routes/stripeRouter");',
                    "const app = express();",
                    'app.use("/api/v1/users", usersRouter);',
                    'app.use("/api/v1/openai", openAIRouter);',
                    'app.use("/api/v1/stripe", stripeRouter);',
                ]
            ),
        ),
        _sf(
            "backend/middlewares/auth.js",
            "javascript",
            "\n".join(
                [
                    'const jwt = require("jsonwebtoken");',
                    "function isAuthenticated(req, res, next) {",
                    "  jwt.verify(req.headers.auth, process.env.JWT_SECRET);",
                    "  return next();",
                    "}",
                    "function checkApiRequestLimit(req, res, next) {",
                    "  return next();",
                    "}",
                    "module.exports = { isAuthenticated, checkApiRequestLimit };",
                ]
            ),
        ),
        _sf(
            "backend/controllers/usersController.js",
            "javascript",
            "\n".join(
                [
                    'const asyncHandler = require("express-async-handler");',
                    'const jwt = require("jsonwebtoken");',
                    "const sanitizeUser = (user) => ({ id: user.id });",
                    "const login = asyncHandler(async (req, res) => {",
                    "  const tok = jwt.sign({ id: req.body.id }, process.env.JWT_SECRET);",
                    "  return tok;",
                    "});",
                    "const checkAuth = asyncHandler(async (req, res) => {",
                    "  return jwt.verify(req.cookies.token, process.env.JWT_SECRET);",
                    "});",
                    "module.exports = { login, checkAuth, sanitizeUser };",
                ]
            ),
        ),
        _sf(
            "backend/controllers/openAIController.js",
            "javascript",
            "\n".join(
                [
                    'const asyncHandler = require("express-async-handler");',
                    "const openAIController = asyncHandler(async (req, res) => {",
                    "  return { text: 'ok' };",
                    "});",
                    "const updateGeneratedContent = asyncHandler(async (req, res) => {",
                    "  return { updated: true };",
                    "});",
                    "module.exports = { openAIController, updateGeneratedContent };",
                ]
            ),
        ),
        _sf(
            "backend/controllers/stripeController.js",
            "javascript",
            "\n".join(
                [
                    "const checkout = (req, res) => ({ ok: true });",
                    "module.exports = { checkout };",
                ]
            ),
        ),
        _sf(
            "backend/routes/usersRouter.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const usersRouter = express.Router();",
                    'const { login, checkAuth } = require("../controllers/usersController");',
                    'usersRouter.post("/login", login);',
                    'usersRouter.get("/auth/check", checkAuth);',
                    "module.exports = usersRouter;",
                ]
            ),
        ),
        _sf(
            "backend/routes/openAIRouter.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const openAIRouter = express.Router();",
                    'const { isAuthenticated, checkApiRequestLimit } = '
                    'require("../middlewares/auth");',
                    'const { openAIController, updateGeneratedContent } = '
                    'require("../controllers/openAIController");',
                    'openAIRouter.post("/generate", isAuthenticated, '
                    "checkApiRequestLimit, openAIController);",
                    'openAIRouter.put("/content/:id", isAuthenticated, updateGeneratedContent);',
                    "module.exports = openAIRouter;",
                ]
            ),
        ),
        _sf(
            "backend/routes/stripeRouter.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const stripeRouter = express.Router();",
                    'const { checkout } = require("../controllers/stripeController");',
                    'stripeRouter.post("/checkout", checkout);',
                    "module.exports = stripeRouter;",
                ]
            ),
        ),
    ]
    index = build_code_index(_snapshot(files))

    # login and checkAuth are function symbols wrapped by asyncHandler with full ranges.
    user_syms = {
        s.name: s for s in index.symbols if s.file == "backend/controllers/usersController.js"
    }
    assert user_syms["login"].kind == "function"
    assert user_syms["login"].wrapper == "asyncHandler"
    assert (user_syms["login"].start_line, user_syms["login"].end_line) == (4, 7)
    assert user_syms["checkAuth"].kind == "function"
    assert user_syms["checkAuth"].wrapper == "asyncHandler"
    assert (user_syms["checkAuth"].start_line, user_syms["checkAuth"].end_line) == (8, 10)

    # Claim "user authentication with JWT" ranks login and checkAuth above sanitizeUser.
    matches = map_claim_to_code(
        Claim(id="c1", text="user authentication with JWT", technologies=["JWT"]),
        index,
        top_k=5,
    )
    ranked = [m.symbol for m in matches if m.route is None]
    assert "login" in ranked
    assert "checkAuth" in ranked
    if "sanitizeUser" in ranked:
        assert ranked.index("login") < ranked.index("sanitizeUser")
        assert ranked.index("checkAuth") < ranked.index("sanitizeUser")

    # No source text leaked in any claim-match reason.
    for m in matches:
        for reason in m.reasons:
            assert "jwt.sign" not in reason
            assert "jwt.verify" not in reason
            assert "JWT_SECRET" not in reason
    login_m = next(m for m in matches if m.symbol == "login" and m.route is None)
    assert "evidence_lines:backend/controllers/usersController.js:5" in login_m.reasons
    check_m = next(m for m in matches if m.symbol == "checkAuth" and m.route is None)
    assert "evidence_lines:backend/controllers/usersController.js:9" in check_m.reasons

    # OpenAI routes resolved with middleware order and symbol targets.
    by_route = {(r.method, r.full_path): r for r in index.routes}
    gen = by_route[("POST", "/api/v1/openai/generate")]
    assert gen.middleware == ["isAuthenticated", "checkApiRequestLimit"]
    final_h = gen.resolved_handlers[-1]
    assert final_h.role == "handler"
    assert final_h.resolved is True
    assert final_h.symbol == "openAIController"
    assert final_h.file == "backend/controllers/openAIController.js"
    assert final_h.line == 2
    assert gen.resolved_handlers[0].file == "backend/middlewares/auth.js"
    assert gen.resolved_handlers[1].file == "backend/middlewares/auth.js"
    assert ("PUT", "/api/v1/openai/content/:id") in by_route


def test_stemming_trial_limit_ranking_and_composite_aliases() -> None:
    """Tests light stemming, trial-limit ranking over connectDB, MERN/MEAN/MEVN, and MVC."""
    assert stem_token("limits") == stem_token("limit")
    assert stem_token("generating") == stem_token("generation") == stem_token("generated")
    assert stem_token("generate") == stem_token("generation")

    files = [
        _sf(
            "backend/package.json",
            "json",
            '{"dependencies":{"express":"^4","mongoose":"^8","react":"^18"}}',
        ),
        _sf(
            "backend/utils/connectDB.js",
            "javascript",
            "\n".join(
                [
                    'const mongoose = require("mongoose");',
                    "const connectDB = async () => {",
                    "  return mongoose.connect(process.env.MONGO_URL);",
                    "};",
                    "module.exports = connectDB;",
                ]
            ),
        ),
        _sf(
            "backend/middlewares/checkApiRequestLimit.js",
            "javascript",
            "\n".join(
                [
                    "const checkApiRequestLimit = async (req, res, next) => {",
                    "  if (req.user.apiRequestCount >= req.user.monthlyRequestCount) {",
                    '    return res.status(403).json({ message: "API request limit reached" });',
                    "  }",
                    "  return next();",
                    "};",
                    "module.exports = checkApiRequestLimit;",
                ]
            ),
        ),
        _sf(
            "backend/routes/openAIRouter.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const openAIRouter = express.Router();",
                    'const checkApiRequestLimit = require("../middlewares/checkApiRequestLimit");',
                    'openAIRouter.post("/generate", checkApiRequestLimit, gen);',
                    "module.exports = openAIRouter;",
                ]
            ),
        ),
    ]
    index = build_code_index(_snapshot(files))

    matches = map_claim_to_code(
        Claim(
            id="trial",
            text="Designed trial subscription with per-user generation limits stored in MongoDB",
            technologies=["MongoDB"],
        ),
        index,
        top_k=5,
    )
    syms = [m.symbol for m in matches if m.route is None]
    assert "checkApiRequestLimit" in syms
    if "connectDB" in syms:
        assert syms.index("checkApiRequestLimit") < syms.index("connectDB")

    # Composite aliases & architecture terms
    cc = {f.technology: f for f in crosscheck(["MERN", "MEAN", "MEVN", "MVC"], index)}
    assert cc["MERN"].status == "found"
    assert cc["MERN"].evidence
    assert cc["MEAN"].status == "found"  # mongodb + express + node (>=2)
    assert cc["MVC"].status == "not_detectable"

    small_idx = build_code_index(
        _snapshot([_sf("src/only.js", "javascript", "export const x = 1;\n")])
    )
    missing_mern = crosscheck(["MERN"], small_idx)[0]
    assert missing_mern.status == "missing"
    assert missing_mern.confidence == "medium"


def test_stripe_heavy_fixture_keeps_limit_middleware_in_top_3() -> None:
    """IDF downweights common payment words so checkApiRequestLimit stays in top 3."""
    files = [
        _sf(
            "backend/package.json",
            "json",
            '{"dependencies":{"express":"^4","mongoose":"^8","stripe":"^14"}}',
        ),
        _sf(
            "backend/middlewares/checkApiRequestLimit.js",
            "javascript",
            "function checkApiRequestLimit(req, res, next) {\n  return next();\n}\n",
        ),
    ]
    for i in range(6):
        files.append(
            _sf(
                f"backend/payments/stripeHelper{i}.js",
                "javascript",
                f"function stripePaymentAction{i}() {{ return {i}; }}\n",
            )
        )
    idx = build_code_index(_snapshot(files))
    matches = map_claim_to_code(
        Claim(
            id="limit",
            text="Designed a trial subscription system with per-user generation limits",
            technologies=["MongoDB"],
        ),
        idx,
        top_k=5,
    )
    top3 = [m.symbol for m in matches[:3]]
    assert "checkApiRequestLimit" in top3
