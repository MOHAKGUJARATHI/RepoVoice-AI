"""In-memory Tree-sitter code index for JS/TS/TSX/Python repositories.

Official API docs:
- py-tree-sitter: https://tree-sitter.github.io/py-tree-sitter/
- tree-sitter-javascript: https://github.com/tree-sitter/tree-sitter-javascript
- tree-sitter-typescript: https://github.com/tree-sitter/tree-sitter-typescript
- tree-sitter-python: https://github.com/tree-sitter/tree-sitter-python
"""

import json
import posixpath
import re
import time
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Literal, cast

import tree_sitter_javascript as tsjs
import tree_sitter_python as tspy
import tree_sitter_typescript as tsts
from pydantic import BaseModel
from tree_sitter import Language, Node, Parser

from app.ingest.capabilities import (
    CallSite,
    CapabilityHit,
    ImportRef,
    ManifestDep,
    detect_capabilities,
)
from app.ingest.repo_snapshot import RepoSnapshot

MAX_COMMENT_CHARS = 300
MAX_SNIPPET_LINES = 60
MAX_SNIPPET_BYTES = 3072

SymbolKind = Literal["function", "class", "method", "arrow_function", "default_export"]
FrameworkKind = Literal["express", "fastapi", "flask"]

_JS_LANG = Language(tsjs.language())
_TS_LANG = Language(tsts.language_typescript())
_TSX_LANG = Language(tsts.language_tsx())
_PY_LANG = Language(tspy.language())

_EXPRESS_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "patch", "delete", "all", "use"}
)
_EXPRESS_HTTP_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "patch", "delete", "all"}
)
_DEFAULT_JS_RECEIVERS: frozenset[str] = frozenset({"app", "router"})
_DEFAULT_PY_RECEIVERS: frozenset[str] = frozenset({"app", "router", "bp", "blueprint", "api"})
_PY_HTTP_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "patch", "delete", "options", "head"}
)
_JS_EXTENSIONS: tuple[str, ...] = (".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs")
_CALLBACK_CALLEES: frozenset[str] = frozenset(
    {"schedule", "setinterval", "settimeout", "listen", "on"}
)


def _is_tracked_callback_callee(fn_text: str) -> bool:
    lower = fn_text.lower()
    if lower in ("setinterval", "settimeout", "schedule", "cron.schedule"):
        return True
    short = lower.rsplit(".", 1)[-1]
    return short in _CALLBACK_CALLEES and (
        "." in lower or short in ("setinterval", "settimeout", "schedule")
    )


_REQ_SPLIT_RE = re.compile(r"[<>=!~;\[\s]")
_PYPROJECT_DEP_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


class SymbolEntry(BaseModel):
    """Extracted function, class, method, arrow function, or default export."""

    name: str
    kind: SymbolKind
    file: str
    start_line: int
    end_line: int
    params: list[str]
    comment: str | None = None
    wrapper: str | None = None
    snippet: str


class ResolvedHandler(BaseModel):
    """Resolved target symbol (or inline body range) for a route handler or middleware."""

    name: str
    role: Literal["middleware", "handler"]
    file: str | None = None
    line: int | None = None
    end_line: int | None = None
    symbol: str | None = None
    resolved: bool = False


class RouteEntry(BaseModel):
    """HTTP route extracted from Express/Koa or FastAPI/Flask."""

    method: str
    path: str
    route_path: str = ""
    full_path: str = ""
    resolved: bool = True
    file: str
    line: int
    handlers: list[str]
    middleware: list[str]
    resolved_handlers: list[ResolvedHandler] = []
    framework: FrameworkKind


class MiddlewareEntry(BaseModel):
    """Global app.use(...) registration preserving source order."""

    file: str
    line: int
    path: str | None
    handlers: list[str]


class ImportEntry(BaseModel):
    """Module import extracted from JS/TS or Python source."""

    file: str
    line: int
    module: str
    is_relative: bool


class DependencyEntry(BaseModel):
    """Dependency or script name parsed from a package manifest (names only)."""

    name: str
    source: Literal["package.json", "requirements.txt", "pyproject.toml"]
    manifest_file: str
    section: str


class EnvVarRef(BaseModel):
    """Environment variable name referenced in source code (never values)."""

    name: str
    file: str
    line: int


class IndexStats(BaseModel):
    """Non-secret counters summarizing code index construction."""

    files_indexed: int
    dropped_files_skipped: int
    syntax_error_files: int
    symbol_count: int
    route_count: int
    global_middleware_count: int
    import_count: int
    dependency_count: int
    manifest_count: int
    env_var_count: int
    capability_count: int
    languages: dict[str, int]
    index_ms: float


class CodeIndex(BaseModel):
    """In-memory structured code index built from a sanitized RepoSnapshot."""

    symbols: list[SymbolEntry]
    routes: list[RouteEntry]
    global_middleware: list[MiddlewareEntry]
    imports: list[ImportEntry]
    dependencies: list[DependencyEntry]
    env_vars: list[EnvVarRef]
    capabilities: list[CapabilityHit]
    stats: IndexStats


def _empty_inline_ranges() -> dict[int, tuple[int, int]]:
    return {}


@dataclass(frozen=True)
class _RawRoute:
    route: RouteEntry
    owner_var: str
    inline_ranges: dict[int, tuple[int, int]] = field(default_factory=_empty_inline_ranges)


@dataclass(frozen=True)
class _RouterMount:
    file: str
    line: int
    owner_var: str
    prefix: str
    target_expr: str
    target_is_inline_require: bool
    middleware: list[str]
    handlers: list[str]
    framework: FrameworkKind


def _empty_str_set() -> set[str]:
    return set()


def _empty_str_dict() -> dict[str, str]:
    return {}


def _empty_js_origins() -> dict[str, tuple[str, str | None]]:
    return {}


def _empty_py_imports() -> dict[str, tuple[str, bool, str | None]]:
    return {}


def _empty_mounts() -> list[_RouterMount]:
    return []


@dataclass
class _FileBindingInfo:
    language: str
    app_vars: set[str] = field(default_factory=_empty_str_set)
    router_vars: set[str] = field(default_factory=_empty_str_set)
    router_prefixes: dict[str, str] = field(default_factory=_empty_str_dict)
    js_var_imports: dict[str, str] = field(default_factory=_empty_str_dict)
    js_var_import_origins: dict[str, tuple[str, str | None]] = field(
        default_factory=_empty_js_origins
    )
    default_export_symbol: str | None = None
    named_exports: dict[str, str] = field(default_factory=_empty_str_dict)
    py_var_imports: dict[str, tuple[str, bool, str | None]] = field(
        default_factory=_empty_py_imports
    )
    mounts: list[_RouterMount] = field(default_factory=_empty_mounts)


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _strip_quotes(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"', "`"):
        return raw[1:-1]
    return raw


def _truncate_snippet(text: str) -> str:
    lines = text.splitlines()[:MAX_SNIPPET_LINES]
    joined = "\n".join(lines)
    encoded = joined.encode("utf-8")
    if len(encoded) > MAX_SNIPPET_BYTES:
        joined = encoded[:MAX_SNIPPET_BYTES].decode("utf-8", errors="ignore")
    return joined


def _clean_comment(raw: str) -> str | None:
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("/**"):
            stripped = stripped[3:].strip()
        elif stripped.startswith("/*"):
            stripped = stripped[2:].strip()
        if stripped.endswith("*/"):
            stripped = stripped[:-2].strip()
        if stripped.startswith("*"):
            stripped = stripped[1:].strip()
        elif stripped.startswith("//"):
            stripped = stripped[2:].strip()
        elif stripped.startswith("#"):
            stripped = stripped[1:].strip()
        if stripped:
            lines.append(stripped)
    if not lines:
        return None
    joined = " ".join(lines)
    return joined[:MAX_COMMENT_CHARS]


def _leading_comment(node: Node, source_bytes: bytes) -> str | None:
    """Collect immediately preceding comment sibling(s) for JS/TS or Python declarations."""
    parts: list[str] = []
    prev = node.prev_sibling
    while prev is not None and prev.type == "comment":
        next_node = prev.next_sibling
        if next_node is not None and next_node.start_point[0] - prev.end_point[0] > 1:
            break
        parts.append(_node_text(prev, source_bytes))
        prev = prev.prev_sibling
    if not parts:
        return None
    parts.reverse()
    return _clean_comment("\n".join(parts))


def _js_extract_params(params_node: Node | None, source_bytes: bytes) -> list[str]:
    if params_node is None:
        return []
    params: list[str] = []
    for child in params_node.named_children:
        if child.type in ("identifier", "shorthand_property_pattern"):
            params.append(_node_text(child, source_bytes))
        elif child.type in ("required_parameter", "optional_parameter"):
            pattern = child.child_by_field_name("pattern")
            if pattern is not None:
                params.append(_node_text(pattern, source_bytes))
        elif child.type == "assignment_pattern":
            left = child.child_by_field_name("left")
            if left is not None:
                params.append(_node_text(left, source_bytes))
        elif child.type == "rest_pattern" and child.named_children:
            params.append(f"...{_node_text(child.named_children[0], source_bytes)}")
    return params


def _py_extract_params(params_node: Node | None, source_bytes: bytes) -> list[str]:
    if params_node is None:
        return []
    params: list[str] = []
    for child in params_node.named_children:
        if child.type == "identifier":
            params.append(_node_text(child, source_bytes))
        elif child.type in ("typed_parameter", "default_parameter", "typed_default_parameter"):
            name_node = child.child_by_field_name("name")
            if name_node is not None:
                params.append(_node_text(name_node, source_bytes))
            elif child.named_children:
                params.append(_node_text(child.named_children[0], source_bytes))
        elif child.type in ("list_splat_pattern", "dictionary_splat_pattern"):
            params.append(_node_text(child, source_bytes))
    return params


def _py_docstring(body_node: Node | None, source_bytes: bytes) -> str | None:
    if body_node is None or not body_node.named_children:
        return None
    first = body_node.named_children[0]
    if first.type == "expression_statement" and first.named_children:
        expr = first.named_children[0]
        if expr.type == "string":
            raw = _node_text(expr, source_bytes)
            for quote in ('"""', "'''", '"', "'"):
                if raw.startswith(quote) and raw.endswith(quote) and len(raw) >= 2 * len(quote):
                    cleaned = raw[len(quote) : -len(quote)].strip()
                    return " ".join(cleaned.split())[:MAX_COMMENT_CHARS] or None
    return None


def _is_static_js_string(node: Node, source_bytes: bytes) -> str | None:
    if node.type == "string":
        return _strip_quotes(_node_text(node, source_bytes))
    if node.type == "template_string":
        if any(c.type == "template_substitution" for c in node.children):
            return None
        return _strip_quotes(_node_text(node, source_bytes))
    return None


def _extract_js_handler_name(node: Node, source_bytes: bytes) -> str:
    if node.type in ("identifier", "member_expression"):
        return _node_text(node, source_bytes)
    if node.type in ("arrow_function", "function_expression"):
        return "<inline>"
    return _node_text(node, source_bytes)[:40]


def _extract_js_inline_ranges(
    arg_nodes: list[Node],
) -> dict[int, tuple[int, int]]:
    ranges: dict[int, tuple[int, int]] = {}
    for idx, arg in enumerate(arg_nodes):
        if arg.type in ("arrow_function", "function_expression"):
            ranges[idx] = (arg.start_point[0] + 1, arg.end_point[0] + 1)
    return ranges


def _pick_js_language(file_path: str) -> Language:
    lower = file_path.lower()
    if lower.endswith(".tsx"):
        return _TSX_LANG
    if lower.endswith(".ts"):
        return _TS_LANG
    return _JS_LANG


def _is_relative_js_import(module: str) -> bool:
    return module.startswith((".", "/"))


def _join_paths(prefix: str, suffix: str) -> str:
    p = prefix.strip()
    s = suffix.strip()
    if not p or p == "/":
        if not s or s == "/":
            return "/"
        return s if s.startswith("/") else f"/{s}"
    p_clean = "/" + p.strip("/")
    s_clean = s.strip("/")
    if not s_clean:
        return p_clean
    return f"{p_clean}/{s_clean}"


def _resolve_js_module(from_file: str, specifier: str, indexed_files: set[str]) -> str | None:
    if not _is_relative_js_import(specifier):
        return None
    if specifier.startswith("/"):
        base = posixpath.normpath(specifier.lstrip("/"))
    else:
        base = posixpath.normpath(posixpath.join(posixpath.dirname(from_file), specifier))
    if base in indexed_files:
        return base
    for ext in _JS_EXTENSIONS:
        cand = f"{base}{ext}"
        if cand in indexed_files:
            return cand
    for ext in _JS_EXTENSIONS:
        cand = f"{base}/index{ext}"
        if cand in indexed_files:
            return cand
    return None


def _resolve_py_module(
    from_file: str,
    module: str,
    is_relative: bool,
    imported_name: str | None,
    indexed_files: set[str],
) -> str | None:
    candidates: list[str] = []
    if is_relative:
        dots = len(module) - len(module.lstrip("."))
        rest = module.lstrip(".").replace(".", "/")
        base_dir = posixpath.dirname(from_file)
        for _ in range(max(dots - 1, 0)):
            base_dir = posixpath.dirname(base_dir)
        base = posixpath.normpath(posixpath.join(base_dir, rest)) if rest else base_dir
        if imported_name:
            sub = posixpath.normpath(posixpath.join(base, imported_name))
            candidates.extend((f"{sub}.py", f"{sub}/__init__.py"))
        candidates.extend((f"{base}.py", f"{base}/__init__.py"))
    else:
        rel = module.replace(".", "/")
        roots: list[str] = [""]
        cur = posixpath.dirname(from_file)
        while cur:
            roots.append(cur)
            parent = posixpath.dirname(cur)
            if parent == cur:
                break
            cur = parent
        for root in roots:
            base = posixpath.normpath(posixpath.join(root, rel)) if root else rel
            if imported_name:
                sub = posixpath.normpath(posixpath.join(base, imported_name))
                candidates.extend((f"{sub}.py", f"{sub}/__init__.py"))
            candidates.extend((f"{base}.py", f"{base}/__init__.py"))

    for cand in candidates:
        if cand in indexed_files:
            return cand
    return None


def _extract_require_module(node: Node, src: bytes) -> str | None:
    """Return static module name if node is require("...") or require("...").prop."""
    if node.type == "call_expression":
        fn = node.child_by_field_name("function")
        args = node.child_by_field_name("arguments")
        if (
            fn is not None
            and args is not None
            and _node_text(fn, src) in ("require", "import")
            and args.named_children
        ):
            return _is_static_js_string(args.named_children[0], src)
    elif node.type == "member_expression":
        obj = node.child_by_field_name("object")
        if obj is not None:
            return _extract_require_module(obj, src)
    elif node.type == "await_expression" and node.named_children:
        return _extract_require_module(node.named_children[0], src)
    return None


_ARRAY_ITER_METHODS: frozenset[str] = frozenset(
    {"map", "filter", "reduce", "find", "findIndex", "some", "every", "flatMap", "forEach", "sort"}
)


def _unwrap_js_handler_callback(val_node: Node, src: bytes) -> tuple[Node, str] | None:
    """Unwrap wrapper(...fn...) calls such as asyncHandler, catchAsync, useCallback, debounce."""
    if val_node.type != "call_expression":
        return None
    fn_node = val_node.child_by_field_name("function")
    args_node = val_node.child_by_field_name("arguments")
    if fn_node is None or args_node is None:
        return None
    if fn_node.type == "member_expression":
        prop = fn_node.child_by_field_name("property")
        if prop is not None and _node_text(prop, src) in _ARRAY_ITER_METHODS:
            return None
    elif fn_node.type != "identifier":
        return None
    for arg in args_node.named_children:
        if arg.type in ("arrow_function", "function_expression"):
            return (arg, _node_text(fn_node, src))
    return None


def _extract_require_member_prop(node: Node, src: bytes) -> str | None:
    """Return property name for require("./x").prop expressions."""
    if node.type == "member_expression":
        obj = node.child_by_field_name("object")
        prop = node.child_by_field_name("property")
        if obj is not None and prop is not None and _extract_require_module(obj, src) is not None:
            return _node_text(prop, src)
    return None


def _find_js_chained_route_root(
    node: Node,
    src: bytes,
) -> tuple[str, str] | None:
    """Given <receiver>.route("/p").get(h), return (receiver, "/p") if present."""
    cur: Node = node
    while cur.type == "call_expression":
        fn = cur.child_by_field_name("function")
        args = cur.child_by_field_name("arguments")
        if fn is None or fn.type != "member_expression" or args is None:
            return None
        obj = fn.child_by_field_name("object")
        prop = fn.child_by_field_name("property")
        if obj is None or prop is None:
            return None
        prop_name = _node_text(prop, src)
        if prop_name == "route" and args.named_children:
            route_path = _is_static_js_string(args.named_children[0], src)
            if route_path is not None and obj.type == "identifier":
                return (_node_text(obj, src), route_path)
            return None
        if prop_name.lower() in _EXPRESS_HTTP_METHODS:
            cur = obj
            continue
        return None
    return None


def _classify_js_router_init(
    val_node: Node,
    src: bytes,
    express_router_ctors: set[str],
    express_app_ctors: set[str],
) -> Literal["app", "router"] | None:
    """Return 'app' or 'router' for express(), express.Router(), new Router(), etc."""
    if val_node.type == "call_expression":
        fn = val_node.child_by_field_name("function")
        if fn is None:
            return None
        fn_text = _node_text(fn, src)
        if fn_text in express_app_ctors:
            return "app"
        if fn_text in express_router_ctors:
            return "router"
        if fn_text.endswith(".Router"):
            return "router"
        if fn.type == "call_expression" and _extract_require_module(fn, src) == "express":
            return "app"
        if fn.type == "member_expression":
            obj = fn.child_by_field_name("object")
            prop = fn.child_by_field_name("property")
            if (
                obj is not None
                and prop is not None
                and _node_text(prop, src) == "Router"
                and (
                    _extract_require_module(obj, src) == "express"
                    or _node_text(obj, src) in express_app_ctors
                )
            ):
                return "router"
    elif val_node.type == "new_expression":
        ctor = val_node.child_by_field_name("constructor")
        if ctor is not None:
            ctor_text = _node_text(ctor, src)
            if ctor_text in express_router_ctors or ctor_text.endswith("Router"):
                return "router"
    return None


def _index_js_ts_file(
    file_path: str,
    text: str,
    symbols: list[SymbolEntry],
    raw_routes: list[_RawRoute],
    global_middleware: list[MiddlewareEntry],
    imports: list[ImportEntry],
    env_vars: list[EnvVarRef],
    call_sites: list[CallSite],
    seen_env: set[tuple[str, str, int]],
) -> tuple[bool, _FileBindingInfo]:
    lang = _pick_js_language(file_path)
    parser = Parser(lang)
    src = text.encode("utf-8")
    tree = parser.parse(src)
    has_error = tree.root_node.has_error
    bindings = _FileBindingInfo(language="typescript" if lang != _JS_LANG else "javascript")
    express_app_ctors: set[str] = {"express"}
    express_router_ctors: set[str] = {"Router", "express.Router"}

    def _is_js_receiver(name: str) -> bool:
        return (
            name in bindings.app_vars
            or name in bindings.router_vars
            or name.lower() in _DEFAULT_JS_RECEIVERS
        )

    def _add_env(name: str, line: int) -> None:
        if not name or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            return
        key = (name, file_path, line)
        if key not in seen_env:
            seen_env.add(key)
            env_vars.append(EnvVarRef(name=name, file=file_path, line=line))

    def _add_symbol(
        node: Node,
        name: str,
        kind: SymbolKind,
        params_node: Node | None,
        comment_anchor: Node,
        wrapper: str | None = None,
    ) -> None:
        snippet = _truncate_snippet(_node_text(node, src))
        comment = _leading_comment(comment_anchor, src)
        symbols.append(
            SymbolEntry(
                name=name,
                kind=kind,
                file=file_path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                params=_js_extract_params(params_node, src),
                comment=comment,
                wrapper=wrapper,
                snippet=snippet,
            )
        )

    def _record_express_route(
        owner_var: str,
        method: str,
        route_path: str,
        line: int,
        handlers: list[str],
        middleware: list[str],
        inline_ranges: dict[int, tuple[int, int]] | None = None,
    ) -> None:
        raw_routes.append(
            _RawRoute(
                route=RouteEntry(
                    method=method,
                    path=route_path,
                    route_path=route_path,
                    full_path=route_path,
                    resolved=True,
                    file=file_path,
                    line=line,
                    handlers=handlers,
                    middleware=middleware,
                    framework="express",
                ),
                owner_var=owner_var,
                inline_ranges=inline_ranges or {},
            )
        )

    def _walk(node: Node, parent_class: str | None = None) -> None:
        ntype = node.type

        if ntype == "import_statement":
            source_node = node.child_by_field_name("source")
            if source_node is not None:
                mod = _strip_quotes(_node_text(source_node, src))
                if mod:
                    is_rel = _is_relative_js_import(mod)
                    imports.append(
                        ImportEntry(
                            file=file_path,
                            line=node.start_point[0] + 1,
                            module=mod,
                            is_relative=is_rel,
                        )
                    )
                    clause = next(
                        (c for c in node.named_children if c.type == "import_clause"),
                        None,
                    )
                    if clause is not None:
                        for c in clause.named_children:
                            if c.type == "identifier":
                                local = _node_text(c, src)
                                if is_rel:
                                    bindings.js_var_imports[local] = mod
                                    bindings.js_var_import_origins[local] = (mod, None)
                                elif mod == "express":
                                    express_app_ctors.add(local)
                                    express_router_ctors.add(f"{local}.Router")
                            elif c.type == "namespace_import":
                                for ns_c in c.named_children:
                                    if ns_c.type == "identifier":
                                        local = _node_text(ns_c, src)
                                        if is_rel:
                                            bindings.js_var_imports[local] = mod
                                            bindings.js_var_import_origins[local] = (mod, None)
                            elif c.type == "named_imports":
                                for spec in c.named_children:
                                    if spec.type != "import_specifier":
                                        continue
                                    name_n = spec.child_by_field_name("name")
                                    alias_n = spec.child_by_field_name("alias")
                                    orig = _node_text(name_n, src) if name_n is not None else ""
                                    local = (
                                        _node_text(alias_n, src)
                                        if alias_n is not None
                                        else orig
                                    )
                                    if local and is_rel:
                                        bindings.js_var_imports[local] = mod
                                        bindings.js_var_import_origins[local] = (mod, orig or None)
                                    elif local and mod == "express" and orig == "Router":
                                        express_router_ctors.add(local)
            return

        if ntype == "function_declaration":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                anchor = (
                    node.parent
                    if node.parent is not None and node.parent.type == "export_statement"
                    else node
                )
                _add_symbol(
                    node,
                    _node_text(name_node, src),
                    "function",
                    node.child_by_field_name("parameters"),
                    anchor,
                )

        elif ntype == "class_declaration":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                cls_name = _node_text(name_node, src)
                anchor = (
                    node.parent
                    if node.parent is not None and node.parent.type == "export_statement"
                    else node
                )
                _add_symbol(node, cls_name, "class", None, anchor)
                body = node.child_by_field_name("body")
                if body is not None:
                    for child in body.named_children:
                        _walk(child, parent_class=cls_name)
                return

        elif ntype == "method_definition":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                m_name = _node_text(name_node, src)
                display = f"{parent_class}.{m_name}" if parent_class else m_name
                _add_symbol(
                    node,
                    display,
                    "method",
                    node.child_by_field_name("parameters"),
                    node,
                )

        elif ntype == "variable_declarator":
            name_node = node.child_by_field_name("name")
            val_node = node.child_by_field_name("value")
            if name_node is not None and val_node is not None:
                req_mod = _extract_require_module(val_node, src)
                req_prop = _extract_require_member_prop(val_node, src)
                if name_node.type == "identifier":
                    var_name = _node_text(name_node, src)
                    if req_mod is not None:
                        if _is_relative_js_import(req_mod):
                            bindings.js_var_imports[var_name] = req_mod
                            bindings.js_var_import_origins[var_name] = (req_mod, req_prop)
                        elif req_mod == "express":
                            express_app_ctors.add(var_name)
                            express_router_ctors.add(f"{var_name}.Router")
                    role = _classify_js_router_init(
                        val_node, src, express_router_ctors, express_app_ctors
                    )
                    if role == "app":
                        bindings.app_vars.add(var_name)
                    elif role == "router":
                        bindings.router_vars.add(var_name)
                elif name_node.type == "object_pattern" and req_mod is not None:
                    for prop in name_node.named_children:
                        if prop.type == "shorthand_property_identifier_pattern":
                            local = _node_text(prop, src)
                            if _is_relative_js_import(req_mod):
                                bindings.js_var_imports[local] = req_mod
                                bindings.js_var_import_origins[local] = (req_mod, local)
                            elif req_mod == "express" and local == "Router":
                                express_router_ctors.add(local)
                        elif prop.type == "pair_pattern":
                            key_n = prop.child_by_field_name("key")
                            val_n = prop.child_by_field_name("value")
                            if key_n is not None and val_n is not None:
                                orig = _node_text(key_n, src)
                                local = _node_text(val_n, src)
                                if _is_relative_js_import(req_mod):
                                    bindings.js_var_imports[local] = req_mod
                                    bindings.js_var_import_origins[local] = (req_mod, orig)
                                elif req_mod == "express" and orig == "Router":
                                    express_router_ctors.add(local)

                if name_node.type == "identifier" and val_node.type in (
                    "arrow_function",
                    "function_expression",
                ):
                    anchor: Node = node
                    if node.parent is not None and node.parent.type in (
                        "lexical_declaration",
                        "variable_declaration",
                    ):
                        anchor = node.parent
                        if anchor.parent is not None and anchor.parent.type == "export_statement":
                            anchor = anchor.parent
                    _add_symbol(
                        val_node,
                        _node_text(name_node, src),
                        "arrow_function" if val_node.type == "arrow_function" else "function",
                        val_node.child_by_field_name("parameters"),
                        anchor,
                    )
                elif name_node.type == "identifier":
                    unwrapped = _unwrap_js_handler_callback(val_node, src)
                    if unwrapped is not None:
                        cb_node, wrapper_name = unwrapped
                        anchor = node
                        if node.parent is not None and node.parent.type in (
                            "lexical_declaration",
                            "variable_declaration",
                        ):
                            anchor = node.parent
                            if (
                                anchor.parent is not None
                                and anchor.parent.type == "export_statement"
                            ):
                                anchor = anchor.parent
                        _add_symbol(
                            anchor,
                            _node_text(name_node, src),
                            "function",
                            cb_node.child_by_field_name("parameters"),
                            anchor,
                            wrapper=wrapper_name,
                        )

        elif ntype == "assignment_expression":
            left_node = node.child_by_field_name("left")
            right_node = node.child_by_field_name("right")
            if left_node is not None and right_node is not None:
                left_text = _node_text(left_node, src)
                if left_text == "module.exports":
                    if right_node.type == "identifier":
                        bindings.default_export_symbol = _node_text(right_node, src)
                    elif right_node.type == "object":
                        for prop in right_node.named_children:
                            if prop.type == "shorthand_property_identifier":
                                name_t = _node_text(prop, src)
                                bindings.named_exports[name_t] = name_t
                            elif prop.type == "pair":
                                key_n = prop.child_by_field_name("key")
                                val_n = prop.child_by_field_name("value")
                                if key_n is not None and val_n is not None:
                                    k_text = _strip_quotes(_node_text(key_n, src))
                                    if val_n.type == "identifier":
                                        bindings.named_exports[k_text] = _node_text(val_n, src)
                elif left_text.startswith(("module.exports.", "exports.")):
                    export_name = left_text.rsplit(".", 1)[-1]
                    bindings.named_exports[export_name] = export_name
                    if right_node.type in ("arrow_function", "function_expression"):
                        _add_symbol(
                            node,
                            export_name,
                            "function",
                            right_node.child_by_field_name("parameters"),
                            node,
                        )
                    else:
                        unwrapped = _unwrap_js_handler_callback(right_node, src)
                        if unwrapped is not None:
                            cb_node, wrapper_name = unwrapped
                            _add_symbol(
                                node,
                                export_name,
                                "function",
                                cb_node.child_by_field_name("parameters"),
                                node,
                                wrapper=wrapper_name,
                            )
                        elif right_node.type == "identifier":
                            bindings.named_exports[export_name] = _node_text(right_node, src)

        elif ntype == "export_statement":
            is_default = any(c.type == "default" for c in node.children)
            if is_default:
                value_node = node.child_by_field_name("value")
                decl_node = node.child_by_field_name("declaration")
                target = decl_node or value_node
                if target is not None and target.type == "identifier":
                    bindings.default_export_symbol = _node_text(target, src)
                if target is not None and target.type not in (
                    "function_declaration",
                    "class_declaration",
                ):
                    params_node = (
                        target.child_by_field_name("parameters")
                        if target.type in ("arrow_function", "function_expression")
                        else None
                    )
                    _add_symbol(node, "default", "default_export", params_node, node)

        elif ntype == "member_expression":
            obj = node.child_by_field_name("object")
            prop = node.child_by_field_name("property")
            if obj is not None and prop is not None and _node_text(obj, src) == "process.env":
                _add_env(_node_text(prop, src), node.start_point[0] + 1)

        elif ntype == "subscript_expression":
            obj = node.child_by_field_name("object")
            idx = node.child_by_field_name("index")
            if obj is not None and idx is not None and _node_text(obj, src) == "process.env":
                _add_env(_strip_quotes(_node_text(idx, src)), node.start_point[0] + 1)

        elif ntype == "new_expression":
            ctor_node = node.child_by_field_name("constructor")
            if ctor_node is not None:
                call_sites.append(
                    CallSite(
                        name=_node_text(ctor_node, src),
                        file=file_path,
                        line=node.start_point[0] + 1,
                    )
                )

        elif ntype == "call_expression":
            fn_node = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")
            if fn_node is not None:
                fn_text = _node_text(fn_node, src)
                line = node.start_point[0] + 1
                call_sites.append(CallSite(name=fn_text, file=file_path, line=line))

                if (
                    fn_text in ("require", "import")
                    and args_node is not None
                    and args_node.named_children
                ):
                    first_arg = args_node.named_children[0]
                    mod = _is_static_js_string(first_arg, src)
                    if mod:
                        imports.append(
                            ImportEntry(
                                file=file_path,
                                line=line,
                                module=mod,
                                is_relative=_is_relative_js_import(mod),
                            )
                        )

                if args_node is not None and _is_tracked_callback_callee(fn_text):
                    for cb_arg in args_node.named_children:
                        if cb_arg.type in ("arrow_function", "function_expression"):
                            _add_symbol(
                                cb_arg,
                                f"<callback:{fn_text}@{file_path}:{line}>",
                                "function",
                                cb_arg.child_by_field_name("parameters"),
                                node,
                            )
                            break

                if fn_node.type == "member_expression" and args_node is not None:
                    obj_node = fn_node.child_by_field_name("object")
                    prop_node = fn_node.child_by_field_name("property")
                    if obj_node is not None and prop_node is not None:
                        receiver_raw = _node_text(obj_node, src)
                        method = _node_text(prop_node, src).lower()
                        arg_nodes = args_node.named_children

                        # Chained router.route("/path").get(h1).post(h2)
                        if (
                            method in _EXPRESS_HTTP_METHODS
                            and obj_node.type == "call_expression"
                        ):
                            chained = _find_js_chained_route_root(obj_node, src)
                            if chained is not None and _is_js_receiver(chained[0]):
                                owner_var, chained_path = chained
                                handlers = [_extract_js_handler_name(a, src) for a in arg_nodes]
                                middleware = handlers[:-1] if len(handlers) > 1 else []
                                _record_express_route(
                                    owner_var,
                                    method.upper(),
                                    chained_path,
                                    line,
                                    handlers,
                                    middleware,
                                    inline_ranges=_extract_js_inline_ranges(arg_nodes),
                                )

                        elif (
                            _is_js_receiver(receiver_raw)
                            and method in _EXPRESS_METHODS
                            and arg_nodes
                        ):
                            first_str = _is_static_js_string(arg_nodes[0], src)
                            if method == "use":
                                if first_str is not None:
                                    handlers = [
                                        _extract_js_handler_name(a, src) for a in arg_nodes[1:]
                                    ]
                                    route_path: str | None = first_str
                                    tail_args = arg_nodes[1:]
                                else:
                                    handlers = [
                                        _extract_js_handler_name(a, src) for a in arg_nodes
                                    ]
                                    route_path = None
                                    tail_args = arg_nodes
                                global_middleware.append(
                                    MiddlewareEntry(
                                        file=file_path,
                                        line=line,
                                        path=route_path,
                                        handlers=handlers,
                                    )
                                )
                                if route_path is not None and tail_args:
                                    last_arg = tail_args[-1]
                                    inline_mod = _extract_require_module(last_arg, src)
                                    if inline_mod is not None and _is_relative_js_import(
                                        inline_mod
                                    ):
                                        bindings.mounts.append(
                                            _RouterMount(
                                                file=file_path,
                                                line=line,
                                                owner_var=receiver_raw,
                                                prefix=route_path,
                                                target_expr=inline_mod,
                                                target_is_inline_require=True,
                                                middleware=handlers[:-1],
                                                handlers=handlers,
                                                framework="express",
                                            )
                                        )
                                    elif last_arg.type in ("identifier", "member_expression"):
                                        bindings.mounts.append(
                                            _RouterMount(
                                                file=file_path,
                                                line=line,
                                                owner_var=receiver_raw,
                                                prefix=route_path,
                                                target_expr=_node_text(last_arg, src),
                                                target_is_inline_require=False,
                                                middleware=handlers[:-1],
                                                handlers=handlers,
                                                framework="express",
                                            )
                                        )
                            elif first_str is not None:
                                h_nodes = arg_nodes[1:]
                                handlers = [_extract_js_handler_name(a, src) for a in h_nodes]
                                middleware = handlers[:-1] if len(handlers) > 1 else []
                                for h_node in h_nodes:
                                    if h_node.type in ("arrow_function", "function_expression"):
                                        _add_symbol(
                                            h_node,
                                            f"<inline {method.upper()} {first_str}>",
                                            "function",
                                            h_node.child_by_field_name("parameters"),
                                            node,
                                        )
                                _record_express_route(
                                    receiver_raw,
                                    method.upper(),
                                    first_str,
                                    line,
                                    handlers,
                                    middleware,
                                    inline_ranges=_extract_js_inline_ranges(h_nodes),
                                )

        for child in node.named_children:
            _walk(child, parent_class=parent_class)

    _walk(tree.root_node)
    return has_error, bindings


def _extract_py_keyword_str(args_node: Node | None, kw_name: str, src: bytes) -> str | None:
    if args_node is None:
        return None
    for arg in args_node.named_children:
        if arg.type == "keyword_argument":
            key_node = arg.child_by_field_name("name")
            val_node = arg.child_by_field_name("value")
            if (
                key_node is not None
                and val_node is not None
                and _node_text(key_node, src) == kw_name
                and val_node.type == "string"
            ):
                return _strip_quotes(_node_text(val_node, src))
    return None


def _extract_py_decorator_routes(
    decorators: list[Node],
    func_name: str,
    file_path: str,
    src: bytes,
    raw_routes: list[_RawRoute],
    py_receivers: set[str],
) -> None:
    for dec in decorators:
        expr = dec.named_children[0] if dec.named_children else None
        if expr is None or expr.type != "call":
            continue
        fn_node = expr.child_by_field_name("function")
        args_node = expr.child_by_field_name("arguments")
        if fn_node is None or args_node is None or fn_node.type != "attribute":
            continue
        obj_node = fn_node.child_by_field_name("object")
        attr_node = fn_node.child_by_field_name("attribute")
        if obj_node is None or attr_node is None:
            continue
        receiver_raw = _node_text(obj_node, src)
        attr = _node_text(attr_node, src).lower()
        if receiver_raw not in py_receivers and receiver_raw.lower() not in _DEFAULT_PY_RECEIVERS:
            continue
        pos_args = [c for c in args_node.named_children if c.type != "keyword_argument"]
        if not pos_args or pos_args[0].type != "string":
            continue
        route_path = _strip_quotes(_node_text(pos_args[0], src))
        line = dec.start_point[0] + 1

        if attr in _PY_HTTP_METHODS:
            raw_routes.append(
                _RawRoute(
                    route=RouteEntry(
                        method=attr.upper(),
                        path=route_path,
                        route_path=route_path,
                        full_path=route_path,
                        resolved=True,
                        file=file_path,
                        line=line,
                        handlers=[func_name],
                        middleware=[],
                        framework="fastapi",
                    ),
                    owner_var=receiver_raw,
                )
            )
        elif attr == "route":
            methods: list[str] = ["GET"]
            for arg in args_node.named_children:
                if arg.type == "keyword_argument":
                    key_node = arg.child_by_field_name("name")
                    val_node = arg.child_by_field_name("value")
                    if (
                        key_node is not None
                        and val_node is not None
                        and _node_text(key_node, src) == "methods"
                        and val_node.type in ("list", "tuple")
                    ):
                        parsed_methods = [
                            _strip_quotes(_node_text(m, src)).upper()
                            for m in val_node.named_children
                            if m.type == "string"
                        ]
                        if parsed_methods:
                            methods = parsed_methods
            for method in methods:
                raw_routes.append(
                    _RawRoute(
                        route=RouteEntry(
                            method=method,
                            path=route_path,
                            route_path=route_path,
                            full_path=route_path,
                            resolved=True,
                            file=file_path,
                            line=line,
                            handlers=[func_name],
                            middleware=[],
                            framework="flask",
                        ),
                        owner_var=receiver_raw,
                    )
                )


def _index_python_file(
    file_path: str,
    text: str,
    symbols: list[SymbolEntry],
    raw_routes: list[_RawRoute],
    imports: list[ImportEntry],
    env_vars: list[EnvVarRef],
    call_sites: list[CallSite],
    seen_env: set[tuple[str, str, int]],
) -> tuple[bool, _FileBindingInfo]:
    parser = Parser(_PY_LANG)
    src = text.encode("utf-8")
    tree = parser.parse(src)
    has_error = tree.root_node.has_error
    bindings = _FileBindingInfo(language="python")
    py_receivers: set[str] = set(_DEFAULT_PY_RECEIVERS)

    def _add_env(name: str, line: int) -> None:
        if not name or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            return
        key = (name, file_path, line)
        if key not in seen_env:
            seen_env.add(key)
            env_vars.append(EnvVarRef(name=name, file=file_path, line=line))

    def _add_py_symbol(
        node: Node,
        name: str,
        kind: SymbolKind,
        params_node: Node | None,
        comment_anchor: Node,
    ) -> None:
        body = node.child_by_field_name("body")
        comment = _py_docstring(body, src) or _leading_comment(comment_anchor, src)
        symbols.append(
            SymbolEntry(
                name=name,
                kind=kind,
                file=file_path,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                params=_py_extract_params(params_node, src),
                comment=comment,
                snippet=_truncate_snippet(_node_text(node, src)),
            )
        )

    def _walk(
        node: Node,
        parent_class: str | None = None,
        decorators: list[Node] | None = None,
    ) -> None:
        ntype = node.type
        active_decs = decorators or []

        if ntype == "decorated_definition":
            decs = [c for c in node.named_children if c.type == "decorator"]
            defn = node.child_by_field_name("definition")
            if defn is not None:
                _walk(defn, parent_class=parent_class, decorators=decs)
            return

        if ntype == "import_statement":
            for child in node.named_children:
                if child.type == "dotted_name":
                    mod = _node_text(child, src)
                    imports.append(
                        ImportEntry(
                            file=file_path,
                            line=node.start_point[0] + 1,
                            module=mod,
                            is_relative=False,
                        )
                    )
                    bindings.py_var_imports[mod] = (mod, False, None)
                    bindings.py_var_imports[mod.split(".", 1)[0]] = (
                        mod.split(".", 1)[0],
                        False,
                        None,
                    )
                elif child.type == "aliased_import":
                    name_n = child.child_by_field_name("name")
                    alias_n = child.child_by_field_name("alias")
                    if name_n is not None:
                        mod = _node_text(name_n, src)
                        imports.append(
                            ImportEntry(
                                file=file_path,
                                line=node.start_point[0] + 1,
                                module=mod,
                                is_relative=False,
                            )
                        )
                        local = _node_text(alias_n, src) if alias_n is not None else mod
                        bindings.py_var_imports[local] = (mod, False, None)
            return

        if ntype == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            if mod_node is not None:
                mod = _node_text(mod_node, src)
                is_rel = mod.startswith(".")
                imports.append(
                    ImportEntry(
                        file=file_path,
                        line=node.start_point[0] + 1,
                        module=mod,
                        is_relative=is_rel,
                    )
                )
                for child in node.named_children:
                    if child == mod_node:
                        continue
                    if child.type == "dotted_name":
                        imported = _node_text(child, src)
                        bindings.py_var_imports[imported] = (mod, is_rel, imported)
                    elif child.type == "aliased_import":
                        name_n = child.child_by_field_name("name")
                        alias_n = child.child_by_field_name("alias")
                        if name_n is not None:
                            imported = _node_text(name_n, src)
                            local = _node_text(alias_n, src) if alias_n is not None else imported
                            bindings.py_var_imports[local] = (mod, is_rel, imported)
            return

        if ntype == "assignment":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            if (
                left is not None
                and left.type == "identifier"
                and right is not None
                and right.type == "call"
            ):
                var_name = _node_text(left, src)
                fn_node = right.child_by_field_name("function")
                args_node = right.child_by_field_name("arguments")
                if fn_node is not None:
                    fn_short = _node_text(fn_node, src).rsplit(".", 1)[-1]
                    if fn_short in ("FastAPI", "Flask"):
                        bindings.app_vars.add(var_name)
                        py_receivers.add(var_name)
                    elif fn_short == "APIRouter":
                        bindings.router_vars.add(var_name)
                        py_receivers.add(var_name)
                        pref = _extract_py_keyword_str(args_node, "prefix", src)
                        if pref:
                            bindings.router_prefixes[var_name] = pref
                    elif fn_short == "Blueprint":
                        bindings.router_vars.add(var_name)
                        py_receivers.add(var_name)
                        pref = _extract_py_keyword_str(args_node, "url_prefix", src)
                        if pref:
                            bindings.router_prefixes[var_name] = pref

        if ntype == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                cls_name = _node_text(name_node, src)
                anchor = node.parent if active_decs and node.parent is not None else node
                _add_py_symbol(node, cls_name, "class", None, anchor)
                body = node.child_by_field_name("body")
                if body is not None:
                    for child in body.named_children:
                        _walk(child, parent_class=cls_name)
                return

        if ntype == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                fn_name = _node_text(name_node, src)
                display = f"{parent_class}.{fn_name}" if parent_class else fn_name
                kind: SymbolKind = "method" if parent_class else "function"
                anchor = node.parent if active_decs and node.parent is not None else node
                _add_py_symbol(
                    node,
                    display,
                    kind,
                    node.child_by_field_name("parameters"),
                    anchor,
                )
                if active_decs:
                    _extract_py_decorator_routes(
                        active_decs, display, file_path, src, raw_routes, py_receivers
                    )

        if ntype == "subscript":
            val_node = node.child_by_field_name("value")
            sub_node = node.child_by_field_name("subscript")
            if (
                val_node is not None
                and sub_node is not None
                and _node_text(val_node, src) == "os.environ"
                and sub_node.type == "string"
            ):
                _add_env(_strip_quotes(_node_text(sub_node, src)), node.start_point[0] + 1)

        if ntype == "call":
            fn_node = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")
            if fn_node is not None:
                fn_text = _node_text(fn_node, src)
                line = node.start_point[0] + 1
                call_sites.append(CallSite(name=fn_text, file=file_path, line=line))
                if (
                    fn_text in ("os.getenv", "os.environ.get")
                    and args_node is not None
                    and args_node.named_children
                ):
                    first = args_node.named_children[0]
                    if first.type == "string":
                        _add_env(_strip_quotes(_node_text(first, src)), line)

                if fn_node.type == "attribute" and args_node is not None:
                    obj_node = fn_node.child_by_field_name("object")
                    attr_node = fn_node.child_by_field_name("attribute")
                    if obj_node is not None and attr_node is not None:
                        owner_var = _node_text(obj_node, src)
                        attr = _node_text(attr_node, src)
                        if attr in ("include_router", "register_blueprint"):
                            pos_args = [
                                c for c in args_node.named_children if c.type != "keyword_argument"
                            ]
                            if pos_args:
                                target_expr = _node_text(pos_args[0], src)
                                kw_name = "prefix" if attr == "include_router" else "url_prefix"
                                prefix = _extract_py_keyword_str(args_node, kw_name, src) or ""
                                fw: FrameworkKind = (
                                    "fastapi" if attr == "include_router" else "flask"
                                )
                                bindings.mounts.append(
                                    _RouterMount(
                                        file=file_path,
                                        line=line,
                                        owner_var=owner_var,
                                        prefix=prefix,
                                        target_expr=target_expr,
                                        target_is_inline_require=False,
                                        middleware=[],
                                        handlers=[target_expr],
                                        framework=fw,
                                    )
                                )

        for child in node.named_children:
            _walk(child, parent_class=parent_class)

    _walk(tree.root_node)
    return has_error, bindings


def _resolve_mount_target(
    mount: _RouterMount,
    bindings_by_file: dict[str, _FileBindingInfo],
    indexed_files: set[str],
) -> str | None:
    file_info = bindings_by_file.get(mount.file)
    if file_info is None:
        return None
    if mount.framework == "express":
        if mount.target_is_inline_require:
            return _resolve_js_module(mount.file, mount.target_expr, indexed_files)
        if mount.target_expr in file_info.router_vars:
            return mount.file
        spec = file_info.js_var_imports.get(mount.target_expr)
        if spec is None and "." in mount.target_expr:
            base_var = mount.target_expr.split(".", 1)[0]
            spec = file_info.js_var_imports.get(base_var)
        if spec is None:
            return None
        return _resolve_js_module(mount.file, spec, indexed_files)

    # FastAPI / Flask
    if mount.target_expr in file_info.router_vars:
        return mount.file
    lookup = file_info.py_var_imports.get(mount.target_expr)
    if lookup is None and "." in mount.target_expr:
        base_var = mount.target_expr.split(".", 1)[0]
        lookup = file_info.py_var_imports.get(base_var)
    if lookup is None:
        return None
    mod, is_rel, imported_name = lookup
    return _resolve_py_module(mount.file, mod, is_rel, imported_name, indexed_files)


def _resolve_single_handler(
    name: str,
    role: Literal["middleware", "handler"],
    from_file: str,
    bindings_by_file: dict[str, _FileBindingInfo],
    symbols_by_file: dict[str, dict[str, SymbolEntry]],
    indexed_files: set[str],
    inline_range: tuple[int, int] | None = None,
) -> ResolvedHandler:
    if name == "<inline>" and inline_range is not None:
        return ResolvedHandler(
            name="<inline>",
            role=role,
            file=from_file,
            line=inline_range[0],
            end_line=inline_range[1],
            symbol="<inline>",
            resolved=True,
        )

    local_sym = symbols_by_file.get(from_file, {}).get(name)
    if local_sym is not None:
        return ResolvedHandler(
            name=name,
            role=role,
            file=from_file,
            line=local_sym.start_line,
            end_line=local_sym.end_line,
            symbol=local_sym.name,
            resolved=True,
        )

    info = bindings_by_file.get(from_file)
    if info is None:
        return ResolvedHandler(name=name, role=role, resolved=False)

    if info.language in ("javascript", "typescript"):
        origin = info.js_var_import_origins.get(name)
        if origin is None and "." in name:
            base_var, prop_name = name.split(".", 1)
            base_origin = info.js_var_import_origins.get(base_var)
            if base_origin is not None:
                origin = (base_origin[0], prop_name)
        if origin is not None:
            spec, orig_name = origin
            target_file = _resolve_js_module(from_file, spec, indexed_files)
            if target_file is not None:
                target_syms = symbols_by_file.get(target_file, {})
                target_info = bindings_by_file.get(target_file)
                lookup_names: list[str] = []
                if orig_name:
                    mapped = (
                        target_info.named_exports.get(orig_name, orig_name)
                        if target_info is not None
                        else orig_name
                    )
                    lookup_names.extend([mapped, orig_name])
                else:
                    if target_info is not None and target_info.default_export_symbol:
                        lookup_names.append(target_info.default_export_symbol)
                    lookup_names.extend([name, "default"])
                for cand in lookup_names:
                    sym = target_syms.get(cand)
                    if sym is not None:
                        return ResolvedHandler(
                            name=name,
                            role=role,
                            file=target_file,
                            line=sym.start_line,
                            end_line=sym.end_line,
                            symbol=sym.name,
                            resolved=True,
                        )
    else:
        py_lookup = info.py_var_imports.get(name)
        if py_lookup is not None:
            mod, is_rel, imported_name = py_lookup
            target_file = _resolve_py_module(from_file, mod, is_rel, imported_name, indexed_files)
            if target_file is not None:
                target_syms = symbols_by_file.get(target_file, {})
                sym = target_syms.get(imported_name or name)
                if sym is not None:
                    return ResolvedHandler(
                        name=name,
                        role=role,
                        file=target_file,
                        line=sym.start_line,
                        end_line=sym.end_line,
                        symbol=sym.name,
                        resolved=True,
                    )

    return ResolvedHandler(name=name, role=role, resolved=False)


def _resolve_route_handlers(
    rr: _RawRoute,
    mount_mw_sources: list[tuple[str, str]],
    bindings_by_file: dict[str, _FileBindingInfo],
    symbols_by_file: dict[str, dict[str, SymbolEntry]],
    indexed_files: set[str],
) -> list[ResolvedHandler]:
    out: list[ResolvedHandler] = []
    for mw_name, mw_file in mount_mw_sources:
        out.append(
            _resolve_single_handler(
                mw_name,
                "middleware",
                mw_file,
                bindings_by_file,
                symbols_by_file,
                indexed_files,
            )
        )
    own_mw_count = len(rr.route.middleware)
    for idx, h_name in enumerate(rr.route.handlers):
        role: Literal["middleware", "handler"] = "middleware" if idx < own_mw_count else "handler"
        out.append(
            _resolve_single_handler(
                h_name,
                role,
                rr.route.file,
                bindings_by_file,
                symbols_by_file,
                indexed_files,
                inline_range=rr.inline_ranges.get(idx),
            )
        )
    return out


def _resolve_all_routes(
    raw_routes: list[_RawRoute],
    bindings_by_file: dict[str, _FileBindingInfo],
    indexed_files: set[str],
    symbols: list[SymbolEntry],
) -> list[RouteEntry]:
    """Resolve router mount prefixes and handler imports across JS/TS and Python files."""
    symbols_by_file: dict[str, dict[str, SymbolEntry]] = defaultdict(dict)
    for sym in symbols:
        symbols_by_file[sym.file].setdefault(sym.name, sym)

    routes_by_file: dict[str, list[_RawRoute]] = defaultdict(list)
    for rr in raw_routes:
        routes_by_file[rr.route.file].append(rr)

    # Map file -> resolved child mounts (target_file, mount)
    resolved_children: dict[str, list[tuple[str, _RouterMount]]] = defaultdict(list)
    unresolved_entries: list[RouteEntry] = []
    mounted_target_files: set[str] = set()
    same_file_mounted: set[tuple[str, str]] = set()

    for file_path, info in bindings_by_file.items():
        for mount in info.mounts:
            target_file = _resolve_mount_target(mount, bindings_by_file, indexed_files)
            if target_file is None:
                unresolved_entries.append(
                    RouteEntry(
                        method="USE",
                        path=mount.prefix or "/",
                        route_path=mount.prefix or "/",
                        full_path=mount.prefix or "/",
                        resolved=False,
                        file=mount.file,
                        line=mount.line,
                        handlers=mount.handlers,
                        middleware=mount.middleware,
                        framework=mount.framework,
                    )
                )
            elif target_file == file_path:
                # Same-file mount (e.g., app.include_router(sub_router, prefix="/v1")).
                target_own_prefix = info.router_prefixes.get(mount.target_expr, "")
                combined = _join_paths(mount.prefix, target_own_prefix)
                info.router_prefixes[mount.target_expr] = combined
                same_file_mounted.add((file_path, mount.target_expr))
            else:
                resolved_children[file_path].append((target_file, mount))
                mounted_target_files.add(target_file)

    resolved_routes: list[RouteEntry] = []
    emitted_from_mount: set[str] = set()

    def _emit_subtree(
        cur_file: str,
        accum_prefix: str,
        accum_mw_sources: list[tuple[str, str]],
        stack: frozenset[str],
    ) -> None:
        if cur_file in stack:
            return
        cur_info = bindings_by_file.get(cur_file)
        next_stack = stack | {cur_file}
        accum_middleware = [m for m, _ in accum_mw_sources]
        for rr in routes_by_file.get(cur_file, ()):
            own_prefix = (
                cur_info.router_prefixes.get(rr.owner_var, "") if cur_info is not None else ""
            )
            full_prefix = _join_paths(accum_prefix, own_prefix)
            full_path = _join_paths(full_prefix, rr.route.route_path)
            resolved_h = _resolve_route_handlers(
                rr, accum_mw_sources, bindings_by_file, symbols_by_file, indexed_files
            )
            resolved_routes.append(
                RouteEntry(
                    method=rr.route.method,
                    path=full_path,
                    route_path=rr.route.route_path,
                    full_path=full_path,
                    resolved=True,
                    file=rr.route.file,
                    line=rr.route.line,
                    handlers=rr.route.handlers,
                    middleware=accum_middleware + rr.route.middleware,
                    resolved_handlers=resolved_h,
                    framework=rr.route.framework,
                )
            )
            emitted_from_mount.add(cur_file)
        for target_file, mount in resolved_children.get(cur_file, ()):
            next_prefix = _join_paths(accum_prefix, mount.prefix)
            next_mw = accum_mw_sources + [(m, mount.file) for m in mount.middleware]
            _emit_subtree(target_file, next_prefix, next_mw, next_stack)

    # Walk from every root file (not itself mounted as a sub-router).
    for file_path in sorted(bindings_by_file):
        if file_path in mounted_target_files:
            continue
        if resolved_children.get(file_path):
            _emit_subtree(file_path, "", [], frozenset())

    # Emit routes belonging to files not reached by any mount walk.
    for rr in raw_routes:
        if rr.route.file in emitted_from_mount:
            continue
        info = bindings_by_file.get(rr.route.file)
        own_prefix = info.router_prefixes.get(rr.owner_var, "") if info is not None else ""
        full_path = (
            _join_paths(own_prefix, rr.route.route_path)
            if own_prefix
            else rr.route.route_path
        )
        is_root_app = (
            info is not None and rr.owner_var in info.app_vars
        ) or rr.owner_var.lower() == "app"
        is_unmounted_router = (
            info is not None
            and rr.owner_var in info.router_vars
            and not is_root_app
            and rr.route.file not in mounted_target_files
            and (rr.route.file, rr.owner_var) not in same_file_mounted
        )
        resolved_h = _resolve_route_handlers(
            rr, [], bindings_by_file, symbols_by_file, indexed_files
        )
        resolved_routes.append(
            RouteEntry(
                method=rr.route.method,
                path=full_path,
                route_path=rr.route.route_path,
                full_path=full_path,
                resolved=not is_unmounted_router,
                file=rr.route.file,
                line=rr.route.line,
                handlers=rr.route.handlers,
                middleware=rr.route.middleware,
                resolved_handlers=resolved_h,
                framework=rr.route.framework,
            )
        )

    # Emit resolved USE mount markers for mounted target files that had zero extracted routes.
    for file_path, children in resolved_children.items():
        for target_file, mount in children:
            if target_file not in emitted_from_mount:
                resolved_routes.append(
                    RouteEntry(
                        method="USE",
                        path=mount.prefix or "/",
                        route_path=mount.prefix or "/",
                        full_path=mount.prefix or "/",
                        resolved=True,
                        file=file_path,
                        line=mount.line,
                        handlers=mount.handlers,
                        middleware=mount.middleware,
                        framework=mount.framework,
                    )
                )

    all_routes = resolved_routes + unresolved_entries
    all_routes.sort(key=lambda r: (r.file, r.line, r.method, r.full_path))
    return all_routes


def _parse_package_json(
    file_path: str,
    text: str,
    dependencies: list[DependencyEntry],
) -> None:
    try:
        raw = cast(object, json.loads(text))
    except json.JSONDecodeError:
        return
    if not isinstance(raw, dict):
        return
    data = cast(dict[str, object], raw)
    for section in ("dependencies", "devDependencies", "scripts"):
        block = data.get(section)
        if not isinstance(block, dict):
            continue
        for name in cast(dict[str, object], block):
            if name.strip():
                dependencies.append(
                    DependencyEntry(
                        name=name.strip(),
                        source="package.json",
                        manifest_file=file_path,
                        section=section,
                    )
                )


def _parse_requirements_txt(
    file_path: str,
    text: str,
    dependencies: list[DependencyEntry],
) -> None:
    for line in text.splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if not cleaned or cleaned.startswith(("-", "git+", "http://", "https://")):
            continue
        pkg = _REQ_SPLIT_RE.split(cleaned, maxsplit=1)[0].strip()
        if pkg:
            dependencies.append(
                DependencyEntry(
                    name=pkg,
                    source="requirements.txt",
                    manifest_file=file_path,
                    section="dependencies",
                )
            )


def _parse_pyproject_toml(
    file_path: str,
    text: str,
    dependencies: list[DependencyEntry],
) -> None:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return
    project = data.get("project")
    if isinstance(project, dict):
        proj_dict = cast(dict[str, object], project)
        deps_obj = proj_dict.get("dependencies")
        if isinstance(deps_obj, list):
            for entry in cast(list[object], deps_obj):
                if isinstance(entry, str):
                    m = _PYPROJECT_DEP_RE.match(entry.strip())
                    if m is not None:
                        dependencies.append(
                            DependencyEntry(
                                name=m.group(0),
                                source="pyproject.toml",
                                manifest_file=file_path,
                                section="project",
                            )
                        )
        opt_deps = proj_dict.get("optional-dependencies")
        if isinstance(opt_deps, dict):
            for group_name, group_val in cast(dict[str, object], opt_deps).items():
                if isinstance(group_val, list):
                    for entry in cast(list[object], group_val):
                        if isinstance(entry, str):
                            m = _PYPROJECT_DEP_RE.match(entry.strip())
                            if m is not None:
                                dependencies.append(
                                    DependencyEntry(
                                        name=m.group(0),
                                        source="pyproject.toml",
                                        manifest_file=file_path,
                                        section=f"optional:{group_name}",
                                    )
                                )


def build_code_index(snapshot: RepoSnapshot) -> CodeIndex:
    """Build an in-memory Tree-sitter CodeIndex from a sanitized RepoSnapshot."""
    t0 = time.monotonic()
    symbols: list[SymbolEntry] = []
    raw_routes: list[_RawRoute] = []
    global_middleware: list[MiddlewareEntry] = []
    imports: list[ImportEntry] = []
    dependencies: list[DependencyEntry] = []
    env_vars: list[EnvVarRef] = []
    call_sites: list[CallSite] = []
    seen_env: set[tuple[str, str, int]] = set()
    file_languages: list[tuple[str, str]] = []
    lang_counts: Counter[str] = Counter()
    bindings_by_file: dict[str, _FileBindingInfo] = {}
    indexed_files: set[str] = set()
    dropped_skipped = 0
    syntax_error_files = 0
    manifest_count = 0

    for snap_file in snapshot.files:
        file_languages.append((snap_file.path, snap_file.language))
        lang_counts[snap_file.language] += 1

        if snap_file.dropped or snap_file.text is None:
            dropped_skipped += 1
            continue

        indexed_files.add(snap_file.path)
        lower_name = snap_file.path.rsplit("/", 1)[-1].lower()
        if lower_name == "package.json":
            manifest_count += 1
            _parse_package_json(snap_file.path, snap_file.text, dependencies)
        elif snap_file.language == "requirements":
            manifest_count += 1
            _parse_requirements_txt(snap_file.path, snap_file.text, dependencies)
        elif lower_name == "pyproject.toml":
            manifest_count += 1
            _parse_pyproject_toml(snap_file.path, snap_file.text, dependencies)
        elif snap_file.language in ("javascript", "typescript"):
            has_err, bindings = _index_js_ts_file(
                snap_file.path,
                snap_file.text,
                symbols,
                raw_routes,
                global_middleware,
                imports,
                env_vars,
                call_sites,
                seen_env,
            )
            bindings_by_file[snap_file.path] = bindings
            if has_err:
                syntax_error_files += 1
        elif snap_file.language == "python":
            has_err, bindings = _index_python_file(
                snap_file.path,
                snap_file.text,
                symbols,
                raw_routes,
                imports,
                env_vars,
                call_sites,
                seen_env,
            )
            bindings_by_file[snap_file.path] = bindings
            if has_err:
                syntax_error_files += 1

    routes = _resolve_all_routes(raw_routes, bindings_by_file, indexed_files, symbols)

    manifest_deps = [
        ManifestDep(name=dep.name, file=dep.manifest_file)
        for dep in dependencies
        if dep.section != "scripts"
    ]
    import_refs = [
        ImportRef(module=imp.module, file=imp.file, line=imp.line, is_relative=imp.is_relative)
        for imp in imports
    ]
    capabilities = detect_capabilities(
        dependencies=manifest_deps,
        imports=import_refs,
        calls=call_sites,
        file_languages=file_languages,
    )
    index_ms = round((time.monotonic() - t0) * 1000.0, 1)

    stats = IndexStats(
        files_indexed=len(snapshot.files),
        dropped_files_skipped=dropped_skipped,
        syntax_error_files=syntax_error_files,
        symbol_count=len(symbols),
        route_count=len(routes),
        global_middleware_count=len(global_middleware),
        import_count=len(imports),
        dependency_count=len(dependencies),
        manifest_count=manifest_count,
        env_var_count=len(env_vars),
        capability_count=len(capabilities),
        languages=dict(sorted(lang_counts.items())),
        index_ms=index_ms,
    )
    return CodeIndex(
        symbols=symbols,
        routes=routes,
        global_middleware=global_middleware,
        imports=imports,
        dependencies=dependencies,
        env_vars=env_vars,
        capabilities=capabilities,
        stats=stats,
    )
