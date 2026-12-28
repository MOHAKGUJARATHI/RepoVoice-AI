"""In-memory Tree-sitter code index for JS/TS/TSX/Python repositories.

Official API docs:
- py-tree-sitter: https://tree-sitter.github.io/py-tree-sitter/
- tree-sitter-javascript: https://github.com/tree-sitter/tree-sitter-javascript
- tree-sitter-typescript: https://github.com/tree-sitter/tree-sitter-typescript
- tree-sitter-python: https://github.com/tree-sitter/tree-sitter-python
"""

import json
import re
import time
import tomllib
from collections import Counter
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
_EXPRESS_RECEIVERS: frozenset[str] = frozenset({"app", "router"})
_PY_HTTP_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "patch", "delete", "options", "head"}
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
    snippet: str


class RouteEntry(BaseModel):
    """HTTP route extracted from Express/Koa or FastAPI/Flask."""

    method: str
    path: str
    file: str
    line: int
    handlers: list[str]
    middleware: list[str]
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
        # Stop if there is a blank line gap separating the comment from the symbol.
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
        # Accept template literals only when they contain zero ${...} substitutions.
        if any(c.type == "template_substitution" for c in node.children):
            return None
        return _strip_quotes(_node_text(node, source_bytes))
    return None


def _extract_js_handler_name(node: Node, source_bytes: bytes) -> str:
    if node.type in ("identifier", "member_expression"):
        return _node_text(node, source_bytes)
    if node.type in ("arrow_function", "function_expression"):
        return "<anonymous>"
    return _node_text(node, source_bytes)[:40]


def _pick_js_language(file_path: str) -> Language:
    lower = file_path.lower()
    if lower.endswith(".tsx"):
        return _TSX_LANG
    if lower.endswith(".ts"):
        return _TS_LANG
    return _JS_LANG


def _is_relative_js_import(module: str) -> bool:
    return module.startswith((".", "/"))


def _index_js_ts_file(
    file_path: str,
    text: str,
    symbols: list[SymbolEntry],
    routes: list[RouteEntry],
    global_middleware: list[MiddlewareEntry],
    imports: list[ImportEntry],
    env_vars: list[EnvVarRef],
    call_sites: list[CallSite],
    seen_env: set[tuple[str, str, int]],
) -> bool:
    lang = _pick_js_language(file_path)
    parser = Parser(lang)
    src = text.encode("utf-8")
    tree = parser.parse(src)
    has_error = tree.root_node.has_error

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
                snippet=snippet,
            )
        )

    def _walk(node: Node, parent_class: str | None = None) -> None:
        ntype = node.type

        if ntype == "import_statement":
            source_node = node.child_by_field_name("source")
            if source_node is not None:
                mod = _strip_quotes(_node_text(source_node, src))
                if mod:
                    imports.append(
                        ImportEntry(
                            file=file_path,
                            line=node.start_point[0] + 1,
                            module=mod,
                            is_relative=_is_relative_js_import(mod),
                        )
                    )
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
            if (
                name_node is not None
                and val_node is not None
                and val_node.type in ("arrow_function", "function_expression")
            ):
                anchor: Node = node
                if node.parent is not None and node.parent.type == "lexical_declaration":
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

        elif ntype == "export_statement":
            is_default = any(c.type == "default" for c in node.children)
            if is_default:
                value_node = node.child_by_field_name("value")
                decl_node = node.child_by_field_name("declaration")
                target = decl_node or value_node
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
            # Detect process.env.X
            obj = node.child_by_field_name("object")
            prop = node.child_by_field_name("property")
            if obj is not None and prop is not None and _node_text(obj, src) == "process.env":
                _add_env(_node_text(prop, src), node.start_point[0] + 1)

        elif ntype == "subscript_expression":
            # Detect process.env["X"]
            obj = node.child_by_field_name("object")
            idx = node.child_by_field_name("index")
            if obj is not None and idx is not None and _node_text(obj, src) == "process.env":
                _add_env(_strip_quotes(_node_text(idx, src)), node.start_point[0] + 1)

        elif ntype == "call_expression":
            fn_node = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")
            if fn_node is not None:
                fn_text = _node_text(fn_node, src)
                line = node.start_point[0] + 1
                call_sites.append(CallSite(name=fn_text, file=file_path, line=line))

                if fn_text == "require" and args_node is not None and args_node.named_children:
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

                if fn_node.type == "member_expression" and args_node is not None:
                    obj_node = fn_node.child_by_field_name("object")
                    prop_node = fn_node.child_by_field_name("property")
                    if obj_node is not None and prop_node is not None:
                        receiver = _node_text(obj_node, src).lower()
                        method = _node_text(prop_node, src).lower()
                        if receiver in _EXPRESS_RECEIVERS and method in _EXPRESS_METHODS:
                            arg_nodes = args_node.named_children
                            if arg_nodes:
                                first_str = _is_static_js_string(arg_nodes[0], src)
                                if method == "use":
                                    if first_str is not None:
                                        handlers = [
                                            _extract_js_handler_name(a, src) for a in arg_nodes[1:]
                                        ]
                                        route_path: str | None = first_str
                                    else:
                                        handlers = [
                                            _extract_js_handler_name(a, src) for a in arg_nodes
                                        ]
                                        route_path = None
                                    global_middleware.append(
                                        MiddlewareEntry(
                                            file=file_path,
                                            line=line,
                                            path=route_path,
                                            handlers=handlers,
                                        )
                                    )
                                    if route_path is not None:
                                        routes.append(
                                            RouteEntry(
                                                method="USE",
                                                path=route_path,
                                                file=file_path,
                                                line=line,
                                                handlers=handlers,
                                                middleware=[],
                                                framework="express",
                                            )
                                        )
                                elif first_str is not None:
                                    handlers = [
                                        _extract_js_handler_name(a, src) for a in arg_nodes[1:]
                                    ]
                                    middleware = handlers[:-1] if len(handlers) > 1 else []
                                    routes.append(
                                        RouteEntry(
                                            method=method.upper(),
                                            path=first_str,
                                            file=file_path,
                                            line=line,
                                            handlers=handlers,
                                            middleware=middleware,
                                            framework="express",
                                        )
                                    )

        for child in node.named_children:
            _walk(child, parent_class=parent_class)

    _walk(tree.root_node)
    return has_error


def _extract_py_decorator_routes(
    decorators: list[Node],
    func_name: str,
    file_path: str,
    src: bytes,
    routes: list[RouteEntry],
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
        receiver = _node_text(obj_node, src).lower()
        attr = _node_text(attr_node, src).lower()
        if receiver not in ("app", "router", "bp", "blueprint", "api"):
            continue
        pos_args = [c for c in args_node.named_children if c.type != "keyword_argument"]
        if not pos_args or pos_args[0].type != "string":
            continue
        route_path = _strip_quotes(_node_text(pos_args[0], src))
        line = dec.start_point[0] + 1

        if attr in _PY_HTTP_METHODS:
            routes.append(
                RouteEntry(
                    method=attr.upper(),
                    path=route_path,
                    file=file_path,
                    line=line,
                    handlers=[func_name],
                    middleware=[],
                    framework="fastapi",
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
                routes.append(
                    RouteEntry(
                        method=method,
                        path=route_path,
                        file=file_path,
                        line=line,
                        handlers=[func_name],
                        middleware=[],
                        framework="flask",
                    )
                )


def _index_python_file(
    file_path: str,
    text: str,
    symbols: list[SymbolEntry],
    routes: list[RouteEntry],
    imports: list[ImportEntry],
    env_vars: list[EnvVarRef],
    call_sites: list[CallSite],
    seen_env: set[tuple[str, str, int]],
) -> bool:
    parser = Parser(_PY_LANG)
    src = text.encode("utf-8")
    tree = parser.parse(src)
    has_error = tree.root_node.has_error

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
                    imports.append(
                        ImportEntry(
                            file=file_path,
                            line=node.start_point[0] + 1,
                            module=_node_text(child, src),
                            is_relative=False,
                        )
                    )
                elif child.type == "aliased_import":
                    name_n = child.child_by_field_name("name")
                    if name_n is not None:
                        imports.append(
                            ImportEntry(
                                file=file_path,
                                line=node.start_point[0] + 1,
                                module=_node_text(name_n, src),
                                is_relative=False,
                            )
                        )
            return

        if ntype == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            if mod_node is not None:
                mod = _node_text(mod_node, src)
                imports.append(
                    ImportEntry(
                        file=file_path,
                        line=node.start_point[0] + 1,
                        module=mod,
                        is_relative=mod.startswith("."),
                    )
                )
            return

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
                    _extract_py_decorator_routes(active_decs, display, file_path, src, routes)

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

        for child in node.named_children:
            _walk(child, parent_class=parent_class)

    _walk(tree.root_node)
    return has_error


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
    routes: list[RouteEntry] = []
    global_middleware: list[MiddlewareEntry] = []
    imports: list[ImportEntry] = []
    dependencies: list[DependencyEntry] = []
    env_vars: list[EnvVarRef] = []
    call_sites: list[CallSite] = []
    seen_env: set[tuple[str, str, int]] = set()
    file_languages: list[tuple[str, str]] = []
    lang_counts: Counter[str] = Counter()
    dropped_skipped = 0
    syntax_error_files = 0
    manifest_count = 0

    for snap_file in snapshot.files:
        file_languages.append((snap_file.path, snap_file.language))
        lang_counts[snap_file.language] += 1

        if snap_file.dropped or snap_file.text is None:
            dropped_skipped += 1
            continue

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
            if _index_js_ts_file(
                snap_file.path,
                snap_file.text,
                symbols,
                routes,
                global_middleware,
                imports,
                env_vars,
                call_sites,
                seen_env,
            ):
                syntax_error_files += 1
        elif snap_file.language == "python" and _index_python_file(
            snap_file.path,
            snap_file.text,
            symbols,
            routes,
            imports,
            env_vars,
            call_sites,
            seen_env,
        ):
            syntax_error_files += 1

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
