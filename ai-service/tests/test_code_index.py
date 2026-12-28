import time

from app.ingest.code_index import MAX_SNIPPET_BYTES, MAX_SNIPPET_LINES, build_code_index
from app.ingest.repo_snapshot import RepoSnapshot, SnapshotFile, SnapshotStats
from app.ingest.repo_url import RepoRef


def _make_snapshot(files: list[SnapshotFile]) -> RepoSnapshot:
    return RepoSnapshot(
        repo=RepoRef(
            owner="octocat",
            repo="demo",
            canonical_url="https://github.com/octocat/demo",
        ),
        files=files,
        warnings=[],
        stats=SnapshotStats(
            clone_ms=10.0,
            files_seen=len(files),
            files_kept=len(files),
            files_dropped_for_secrets=sum(1 for f in files if f.dropped),
            skipped_by_reason={},
            total_bytes_read=sum(f.size for f in files),
            languages={},
        ),
    )


def _file(path: str, language: str, text: str | None, *, dropped: bool = False) -> SnapshotFile:
    size = len(text.encode("utf-8")) if text is not None else 0
    return SnapshotFile(path=path, language=language, size=size, text=text, dropped=dropped)


def test_js_ts_symbols_comments_lines_and_env_names_only() -> None:
    """Extracts JS/TS functions, classes, methods, arrows, default exports, and env names only."""
    src = "\n".join(
        [
            'import express from "express";',
            'import { helper } from "./helper";',
            'const stripeLib = require("stripe");',
            'const secretVal = process.env.STRIPE_KEY || "never-captured-value";',
            'const dbUrl = process.env["MONGO_URI"];',
            "/** Verifies webhook HMAC signature. */",
            "export function verifyWebhook(req: Request, res: Response) {",
            "  return helper(req);",
            "}",
            "export class PaymentService {",
            "  charge(amount: number, currency = 'usd') {",
            "    return stripeLib(amount, currency);",
            "  }",
            "}",
            "// Arrow handler",
            "export const listOrders = async (req: Request) => {",
            "  return [];",
            "};",
            "export default (x: number) => x + 1;",
        ]
    )
    idx = build_code_index(_make_snapshot([_file("src/payments.ts", "typescript", src)]))
    by_name = {s.name: s for s in idx.symbols}

    assert by_name["verifyWebhook"].kind == "function"
    assert by_name["verifyWebhook"].start_line == 7
    assert by_name["verifyWebhook"].params == ["req", "res"]
    assert by_name["verifyWebhook"].comment == "Verifies webhook HMAC signature."

    assert by_name["PaymentService"].kind == "class"
    assert by_name["PaymentService.charge"].kind == "method"
    assert by_name["PaymentService.charge"].params == ["amount", "currency"]

    assert by_name["listOrders"].kind == "arrow_function"
    assert by_name["listOrders"].comment == "Arrow handler"
    assert by_name["default"].kind == "default_export"

    imports = {(i.module, i.is_relative) for i in idx.imports}
    assert ("express", False) in imports
    assert ("./helper", True) in imports
    assert ("stripe", False) in imports

    env_names = {e.name for e in idx.env_vars}
    assert env_names == {"STRIPE_KEY", "MONGO_URI"}
    assert "never-captured-value" not in idx.model_dump_json()


def test_express_routes_and_global_middleware_order() -> None:
    """Extracts Express routes with per-route middleware and ordered global app.use."""
    src = "\n".join(
        [
            'const app = express();',
            "app.use(helmet());",
            "app.use(cors());",
            'app.use("/api", express.json());',
            'router.post("/webhooks/stripe", rawBody, verifySig, handleWebhook);',
            "app.get(`/health`, healthCheck);",
        ]
    )
    idx = build_code_index(_make_snapshot([_file("src/app.js", "javascript", src)]))
    assert [m.line for m in idx.global_middleware] == [2, 3, 4]
    assert idx.global_middleware[2].path == "/api"

    post_route = next(r for r in idx.routes if r.method == "POST")
    assert post_route.path == "/webhooks/stripe"
    assert post_route.handlers == ["rawBody", "verifySig", "handleWebhook"]
    assert post_route.middleware == ["rawBody", "verifySig"]
    assert any(r.method == "GET" and r.path == "/health" for r in idx.routes)


def test_python_symbols_docstrings_routes_imports_and_env() -> None:
    """Extracts Python FastAPI/Flask routes, docstrings, methods, imports, and env names."""
    src = "\n".join(
        [
            "import os",
            "from fastapi import FastAPI",
            "from .utils import helper",
            "API_KEY = os.getenv('OPENAI_API_KEY', 'should_not_appear')",
            "DB = os.environ['DATABASE_URL']",
            "",
            "class Billing:",
            '    """Handles billing operations."""',
            "    def charge(self, amount: int) -> bool:",
            '        """Charge customer amount."""',
            "        return True",
            "",
            '@app.post("/checkout")',
            "async def create_checkout(item_id: str):",
            '    """Create checkout session."""',
            "    return item_id",
            "",
            '@app.route("/legacy", methods=["GET", "POST"])',
            "def legacy_endpoint():",
            "    return 'ok'",
        ]
    )
    idx = build_code_index(_make_snapshot([_file("api/main.py", "python", src)]))
    by_name = {s.name: s for s in idx.symbols}
    assert by_name["Billing"].comment == "Handles billing operations."
    assert by_name["Billing.charge"].params == ["self", "amount"]
    assert by_name["Billing.charge"].comment == "Charge customer amount."
    assert by_name["create_checkout"].comment == "Create checkout session."

    routes = {(r.method, r.path, r.framework) for r in idx.routes}
    assert ("POST", "/checkout", "fastapi") in routes
    assert ("GET", "/legacy", "flask") in routes
    assert ("POST", "/legacy", "flask") in routes

    imports = {(i.module, i.is_relative) for i in idx.imports}
    assert ("os", False) in imports
    assert ("fastapi", False) in imports
    assert (".utils", True) in imports

    assert {e.name for e in idx.env_vars} == {"OPENAI_API_KEY", "DATABASE_URL"}
    assert "should_not_appear" not in idx.model_dump_json()


def test_nested_manifests_syntax_errors_dropped_files_and_snippet_caps() -> None:
    """Parses nested manifests, survives syntax errors, skips dropped files, caps snippets."""
    long_fn = "export function huge() {\n" + ("  const x = 1234567890;\n" * 200) + "}\n"
    broken_js = "export function broken( { return 1; }\nexport function valid() { return 2; }\n"
    files = [
        _file(
            "apps/web/package.json",
            "json",
            '{"dependencies":{"react":"^18.0.0"},"devDependencies":{"vitest":"^3.0.0"},'
            '"scripts":{"build":"vite build"}}',
        ),
        _file("services/ml/requirements.txt", "requirements", "fastapi>=0.115\n# comment\nredis\n"),
        _file(
            "services/api/pyproject.toml",
            "toml",
            '[project]\nname="api"\ndependencies=["pydantic>=2.0","httpx>=0.27"]\n',
        ),
        _file("apps/api/broken.js", "javascript", broken_js),
        _file("apps/api/secret.ts", "typescript", None, dropped=True),
        _file("apps/api/huge.ts", "typescript", long_fn),
    ]
    idx = build_code_index(_make_snapshot(files))
    dep_names = {d.name for d in idx.dependencies}
    assert {"react", "vitest", "build", "fastapi", "redis", "pydantic", "httpx"} <= dep_names
    assert idx.stats.manifest_count == 3
    assert idx.stats.dropped_files_skipped == 1
    assert idx.stats.syntax_error_files == 1
    assert all(s.file != "apps/api/secret.ts" for s in idx.symbols)

    huge_sym = next(s for s in idx.symbols if s.name == "huge")
    assert len(huge_sym.snippet.splitlines()) <= MAX_SNIPPET_LINES
    assert len(huge_sym.snippet.encode("utf-8")) <= MAX_SNIPPET_BYTES


def test_build_code_index_500_files_performance() -> None:
    """Indexing 500 synthetic source files finishes comfortably under 10 seconds."""
    files = [
        _file(
            f"src/mod_{i}.ts",
            "typescript",
            f'import express from "express";\n'
            f"export function fn{i}(a: number) {{ return a + {i}; }}\n",
        )
        for i in range(500)
    ]
    t0 = time.monotonic()
    idx = build_code_index(_make_snapshot(files))
    elapsed = time.monotonic() - t0
    assert idx.stats.symbol_count == 500
    assert elapsed < 10.0


def test_js_router_detection_chained_routes_mounts_and_unresolved() -> None:
    """Detects custom routers, chained route().get().post(), prefix resolution, and unresolved."""
    files = [
        _file(
            "backend/server.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    'const usersRouter = require("./routes/users");',
                    'const missingRouter = require("./routes/doesNotExist");',
                    "const app = express();",
                    'app.use("/api/v1/users", usersRouter);',
                    'app.use("/api/v1/missing", missingRouter);',
                    'app.get("/health", healthCheck);',
                ]
            ),
        ),
        _file(
            "backend/routes/users.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const userApi = express.Router();",
                    'const authSub = require("./sub");',
                    'userApi.post("/login", validate, loginHandler);',
                    'userApi.route("/profile").get(authMw, getProfile).put(authMw, updateProfile);',
                    'userApi.use("/sub", authSub);',
                    "module.exports = userApi;",
                ]
            ),
        ),
        _file(
            "backend/routes/sub.js",
            "javascript",
            "\n".join(
                [
                    'const sub = require("express").Router();',
                    'sub.get("/ping", pingHandler);',
                    "module.exports = sub;",
                ]
            ),
        ),
    ]
    idx = build_code_index(_make_snapshot(files))
    by_key = {(r.method, r.full_path): r for r in idx.routes}

    assert ("POST", "/api/v1/users/login") in by_key
    login_route = by_key[("POST", "/api/v1/users/login")]
    assert login_route.route_path == "/login"
    assert login_route.resolved is True
    assert login_route.handlers == ["validate", "loginHandler"]
    assert login_route.middleware == ["validate"]

    get_prof = by_key[("GET", "/api/v1/users/profile")]
    put_prof = by_key[("PUT", "/api/v1/users/profile")]
    assert get_prof.handlers == ["authMw", "getProfile"]
    assert put_prof.handlers == ["authMw", "updateProfile"]

    sub_route = by_key[("GET", "/api/v1/users/sub/ping")]
    assert sub_route.resolved is True
    assert sub_route.handlers == ["pingHandler"]

    unresolved = by_key[("USE", "/api/v1/missing")]
    assert unresolved.resolved is False


def test_python_fastapi_include_router_and_flask_blueprint_prefixes() -> None:
    """Resolves FastAPI include_router(prefix=...) and Flask register_blueprint(url_prefix=...)."""
    files = [
        _file(
            "app/main.py",
            "python",
            "\n".join(
                [
                    "from fastapi import FastAPI",
                    "from .routers.items import items_router",
                    "app = FastAPI()",
                    'app.include_router(items_router, prefix="/api/v1")',
                ]
            ),
        ),
        _file(
            "app/routers/items.py",
            "python",
            "\n".join(
                [
                    "from fastapi import APIRouter",
                    'items_router = APIRouter(prefix="/items")',
                    '@items_router.get("/{item_id}")',
                    "def read_item(item_id: str):",
                    "    return item_id",
                ]
            ),
        ),
        _file(
            "flask_app/app.py",
            "python",
            "\n".join(
                [
                    "from flask import Flask",
                    "from .auth import auth_bp",
                    "web = Flask(__name__)",
                    'web.register_blueprint(auth_bp, url_prefix="/v2")',
                ]
            ),
        ),
        _file(
            "flask_app/auth.py",
            "python",
            "\n".join(
                [
                    "from flask import Blueprint",
                    'auth_bp = Blueprint("auth", __name__, url_prefix="/auth")',
                    '@auth_bp.route("/login", methods=["POST"])',
                    "def login():",
                    "    return 'ok'",
                ]
            ),
        ),
    ]
    idx = build_code_index(_make_snapshot(files))
    by_key = {(r.method, r.full_path): r for r in idx.routes}

    assert ("GET", "/api/v1/items/{item_id}") in by_key
    assert by_key[("GET", "/api/v1/items/{item_id}")].resolved is True
    assert by_key[("GET", "/api/v1/items/{item_id}")].handlers == ["read_item"]

    assert ("POST", "/v2/auth/login") in by_key
    assert by_key[("POST", "/v2/auth/login")].resolved is True
    assert by_key[("POST", "/v2/auth/login")].handlers == ["login"]


def test_detection_gaps_chained_requires_new_dynamic_import_and_middleware() -> None:
    """Covers require()(key), new Stripe(), require().prop, dynamic import(), cors/helmet/json."""
    files = [
        _file("package.json", "json", '{"dependencies":{"stripe":"^14","express":"^4"}}'),
        _file(
            "src/setup.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    'const cors = require("cors");',
                    'const helmet = require("helmet");',
                    'const stripeClient = require("stripe")(process.env.STRIPE_SECRET_KEY);',
                    'const stripeSdk = new Stripe(key);',
                    'const { Router } = require("express");',
                    'const sub = require("jsonwebtoken").sign;',
                    'const app = express();',
                    "app.use(cors());",
                    "app.use(helmet());",
                    "app.use(express.json());",
                    "async function loadLazy() {",
                    '  const r = await import("redis");',
                    "  return r;",
                    "}",
                    "function sig(buf, key) {",
                    "  const h = crypto.createHmac('sha256', key);",
                    "  return crypto.timingSafeEqual(buf, buf);",
                    "}",
                    'const apiRouter = new Router();',
                    'apiRouter.post("/hook", sig);',
                ]
            ),
        ),
    ]
    idx = build_code_index(_make_snapshot(files))
    cap_kinds: dict[str, set[str]] = {}
    for h in idx.capabilities:
        cap_kinds.setdefault(h.tag, set()).add(h.evidence_kind)

    assert {"package", "import", "call"} <= cap_kinds["stripe"]
    assert {"import", "call"} <= cap_kinds["cors"]
    assert {"import", "call"} <= cap_kinds["helmet"]
    assert {"package", "import", "call"} <= cap_kinds["express"]
    assert "import" in cap_kinds["jwt"]
    assert "import" in cap_kinds["redis"]
    assert "call" in cap_kinds["hmac_signature"]


def test_wrapped_handlers_exports_inline_route_and_handler_resolution() -> None:
    """Covers generic wrappers, exports.x/module.exports.x, <inline> ranges, and import lookup."""
    files = [
        _file(
            "backend/controllers/items.js",
            "javascript",
            "\n".join(
                [
                    'const useCb = useCallback((x) => x + 1, []);',
                    "const deb = debounce((x) => x, 200);",
                    "exports.listItems = catchAsync(async (req, res) => {",
                    "  return [];",
                    "});",
                    "module.exports.deleteItem = tryCatch(async (req, res) => {",
                    "  return true;",
                    "});",
                    "const defaultHandler = wrapAsync(async (req, res) => {",
                    "  return req;",
                    "});",
                    "const mapped = [1, 2].map((n) => n * 2);",
                ]
            ),
        ),
        _file(
            "backend/routes/itemsRouter.js",
            "javascript",
            "\n".join(
                [
                    'const express = require("express");',
                    "const r = express.Router();",
                    'const { listItems, deleteItem: delItem } = require("../controllers/items");',
                    'r.get("/list", listItems);',
                    'r.delete("/:id", unknownMw, delItem);',
                    'r.get("/inline", (req, res) => {',
                    "  return res.send('ok');",
                    "});",
                    "module.exports = r;",
                ]
            ),
        ),
    ]
    idx = build_code_index(_make_snapshot(files))
    by_name = {s.name: s for s in idx.symbols}

    assert by_name["useCb"].kind == "function"
    assert by_name["useCb"].wrapper == "useCallback"
    assert by_name["deb"].kind == "function"
    assert by_name["deb"].wrapper == "debounce"
    assert by_name["listItems"].kind == "function"
    assert by_name["listItems"].wrapper == "catchAsync"
    assert by_name["deleteItem"].kind == "function"
    assert by_name["deleteItem"].wrapper == "tryCatch"
    assert by_name["defaultHandler"].wrapper == "wrapAsync"
    assert "mapped" not in by_name

    by_route = {(r.method, r.route_path): r for r in idx.routes}
    list_r = by_route[("GET", "/list")]
    assert list_r.resolved_handlers[0].resolved is True
    assert list_r.resolved_handlers[0].file == "backend/controllers/items.js"
    assert list_r.resolved_handlers[0].line == 3

    del_r = by_route[("DELETE", "/:id")]
    assert del_r.resolved_handlers[0].name == "unknownMw"
    assert del_r.resolved_handlers[0].resolved is False
    assert del_r.resolved_handlers[1].name == "delItem"
    assert del_r.resolved_handlers[1].symbol == "deleteItem"
    assert del_r.resolved_handlers[1].resolved is True
    assert del_r.resolved_handlers[1].line == 6

    inline_r = by_route[("GET", "/inline")]
    assert inline_r.handlers == ["<inline>"]
    assert inline_r.resolved_handlers[0].resolved is True
    assert inline_r.resolved_handlers[0].line == 6
    assert inline_r.resolved_handlers[0].end_line == 8


def test_callback_symbols_and_inline_route_symbol() -> None:
    """Records cron.schedule, setInterval, listen, .on, and inline route callbacks as symbols."""
    src = "\n".join(
        [
            'const cron = require("node-cron");',
            'cron.schedule("0 0 * * *", async () => {',
            "  const db = await mongoose.connect(process.env.MONGO_URL);",
            "  return db;",
            "});",
            "setInterval(() => {",
            "  tick();",
            "}, 1000);",
            "app.listen(4000, () => {",
            "  ready();",
            "});",
            'socket.on("message", (msg) => {',
            "  handle(msg);",
            "});",
            'app.get("/hook", (req, res) => {',
            "  return res.send('ok');",
            "});",
        ]
    )
    idx = build_code_index(_make_snapshot([_file("src/server.js", "javascript", src)]))
    by_name = {s.name: s for s in idx.symbols}

    cron_sym = by_name["<callback:cron.schedule@src/server.js:2>"]
    assert (cron_sym.start_line, cron_sym.end_line) == (2, 5)
    assert "mongoose.connect" in cron_sym.snippet
    assert "<callback:setInterval@src/server.js:6>" in by_name
    assert "<callback:app.listen@src/server.js:9>" in by_name
    assert "<callback:socket.on@src/server.js:12>" in by_name
    assert "<inline GET /hook>" in by_name

    # Capability hit inside cron callback attaches inside its line range.
    mongo_call = next(
        h for h in idx.capabilities if h.tag == "mongodb" and h.evidence_kind == "call"
    )
    assert cron_sym.start_line <= mongo_call.line <= cron_sym.end_line
