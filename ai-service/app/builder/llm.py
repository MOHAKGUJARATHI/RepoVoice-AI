"""Non-streaming structured JSON LLM client for offline Question Graph building.

Official API docs:
- Gemini generateContent & structured outputs:
  https://ai.google.dev/gemini-api/docs/structured-output
  https://ai.google.dev/api/generate-content#method:-models.generatecontent
  https://ai.google.dev/gemini-api/docs/thinking
- Groq chat completions & JSON mode:
  https://console.groq.com/docs/api-reference#chat-create
  https://console.groq.com/docs/structured-outputs
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings
from app.providers import parse_retry_after

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_RETRY_AFTER_WAIT_S = 20.0
ErrorCategory = Literal[
    "timeout",
    "connect",
    "http_4xx",
    "http_5xx",
    "invalid_json",
    "schema_rejected",
    "safety_blocked",
    "empty_candidate",
    "parse_error",
]
_JSON_TYPE_MAP: dict[str, str] = {
    "string": "STRING",
    "number": "NUMBER",
    "integer": "INTEGER",
    "boolean": "BOOLEAN",
    "array": "ARRAY",
    "object": "OBJECT",
}
_SAFETY_FINISH_REASONS: frozenset[str] = frozenset(
    {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION", "SPII"}
)


class BudgetExceededError(RuntimeError):
    """Raised when an offline build exceeds its configured LLM call budget."""


class BuilderLlmError(RuntimeError):
    """Non-secret error raised when builder LLM calls fail or return invalid JSON."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "unknown",
        category: ErrorCategory = "parse_error",
        status_code: int | None = None,
        exc_class: str = "BuilderLlmError",
        retry_after_seconds: float | None = None,
        invalid_json: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.category = category
        self.status_code = status_code
        self.exc_class = exc_class
        self.retry_after_seconds = retry_after_seconds
        self.invalid_json = invalid_json or category == "invalid_json"


class LlmUsage(BaseModel):
    """Non-secret token usage counts from a builder LLM response."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class BuilderResult[T: BaseModel]:
    """Validated structured JSON response plus non-secret call metadata."""

    parsed: T
    usage: LlmUsage
    provider: str
    model: str
    latency_ms: float


class BuildBudget:
    """Thread/task-safe call counter enforcing GRAPH_MAX_LLM_CALLS."""

    def __init__(self, max_calls: int) -> None:
        if max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        self.max_calls = max_calls
        self.calls_used = 0

    def consume(self) -> None:
        """Reserve one LLM call or raise BudgetExceededError."""
        if self.calls_used >= self.max_calls:
            raise BudgetExceededError(
                f"Builder LLM budget exhausted ({self.calls_used}/{self.max_calls})"
            )
        self.calls_used += 1


class BuilderLlm(Protocol):
    """Protocol for structured JSON generation used by the graph builder."""

    async def generate_json(
        self,
        system: str,
        user: str,
        schema_model: type[T],
    ) -> BuilderResult[T]: ...


class _GeminiPart(BaseModel):
    model_config = ConfigDict(extra="ignore")
    text: str | None = None
    thought: bool = False


class _GeminiContent(BaseModel):
    model_config = ConfigDict(extra="ignore")
    parts: list[_GeminiPart] = []


class _GeminiCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    content: _GeminiContent = _GeminiContent()
    finish_reason: str | None = Field(default=None, alias="finishReason")


class _GeminiPromptFeedback(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    block_reason: str | None = Field(default=None, alias="blockReason")


class _GeminiUsage(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    prompt_token_count: int | None = Field(default=None, alias="promptTokenCount")
    candidates_token_count: int | None = Field(default=None, alias="candidatesTokenCount")


class _GeminiResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    candidates: list[_GeminiCandidate] = []
    prompt_feedback: _GeminiPromptFeedback | None = Field(default=None, alias="promptFeedback")
    usage_metadata: _GeminiUsage | None = Field(default=None, alias="usageMetadata")


class _GroqMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    content: str | None = None


class _GroqChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    message: _GroqMessage = _GroqMessage()


class _GroqUsage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class _GroqResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    choices: list[_GroqChoice] = []
    usage: _GroqUsage | None = None


def _strip_json_fences(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _classify_http_status(status_code: int, body_text: str) -> ErrorCategory:
    if status_code >= 500:
        return "http_5xx"
    if status_code == 400:
        # Inspect response body only to classify schema rejection; never log or echo body text.
        lower = body_text.lower()
        if any(marker in lower for marker in ("responseschema", "response_schema", "schema")):
            return "schema_rejected"
    return "http_4xx"


def _deref_schema(
    node: dict[str, Any],
    defs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        ref_name = ref.removeprefix("#/$defs/")
        target = defs.get(ref_name, {})
        merged = dict(target)
        for k, v in node.items():
            if k != "$ref":
                merged[k] = v
        return _deref_schema(merged, defs)
    return node


def _convert_gemini_schema_node(
    raw_node: dict[str, Any],
    defs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    node = _deref_schema(raw_node, defs)
    out: dict[str, Any] = {}

    if "anyOf" in node and isinstance(node["anyOf"], list):
        raw_variants = cast(list[object], node["anyOf"])
        variants: list[dict[str, Any]] = [
            cast(dict[str, Any], v) for v in raw_variants if isinstance(v, dict)
        ]
        non_null = [v for v in variants if v.get("type") != "null"]
        has_null = len(non_null) < len(variants)
        if non_null:
            out = _convert_gemini_schema_node(non_null[0], defs)
            if has_null:
                out["nullable"] = True
            return out

    raw_type = node.get("type")
    if isinstance(raw_type, str) and raw_type in _JSON_TYPE_MAP:
        out["type"] = _JSON_TYPE_MAP[raw_type]

    if "description" in node and isinstance(node["description"], str):
        out["description"] = node["description"]

    if "enum" in node and isinstance(node["enum"], list):
        out["enum"] = node["enum"]

    if out.get("type") == "ARRAY" and isinstance(node.get("items"), dict):
        out["items"] = _convert_gemini_schema_node(cast(dict[str, Any], node["items"]), defs)

    if out.get("type") == "OBJECT" and isinstance(node.get("properties"), dict):
        props_out: dict[str, object] = {}
        raw_props = cast(dict[str, Any], node["properties"])
        for prop_name, prop_schema in raw_props.items():
            if isinstance(prop_schema, dict):
                props_out[prop_name] = _convert_gemini_schema_node(
                    cast(dict[str, Any], prop_schema), defs
                )
        out["properties"] = props_out
        if isinstance(node.get("required"), list):
            out["required"] = [
                r for r in cast(list[object], node["required"]) if isinstance(r, str)
            ]

    return out


def to_gemini_response_schema(schema_model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model into Gemini REST OpenAPI responseSchema subset.

    Official docs: https://ai.google.dev/gemini-api/docs/structured-output
    """
    raw = schema_model.model_json_schema()
    defs_obj = raw.get("$defs", {})
    defs: dict[str, dict[str, Any]] = {}
    if isinstance(defs_obj, dict):
        for k, v in cast(dict[str, Any], defs_obj).items():
            if isinstance(v, dict):
                defs[k] = cast(dict[str, Any], v)
    return _convert_gemini_schema_node(raw, defs)


def schema_field_paths(schema_model: type[BaseModel]) -> list[str]:
    """Return flat dotted field paths only (never values) for safe JSON repair prompts."""
    raw = schema_model.model_json_schema()
    defs_obj = raw.get("$defs", {})
    defs: dict[str, dict[str, Any]] = {}
    if isinstance(defs_obj, dict):
        for k, v in cast(dict[str, Any], defs_obj).items():
            if isinstance(v, dict):
                defs[k] = cast(dict[str, Any], v)

    paths: list[str] = []

    def _collect(node_raw: dict[str, Any], prefix: str, seen: frozenset[str]) -> None:
        node = _deref_schema(node_raw, defs)
        if "anyOf" in node and isinstance(node["anyOf"], list):
            for v in cast(list[object], node["anyOf"]):
                if isinstance(v, dict):
                    v_dict = cast(dict[str, Any], v)
                    if v_dict.get("type") != "null":
                        _collect(v_dict, prefix, seen)
                        return
        ntype = node.get("type")
        if ntype == "array" and isinstance(node.get("items"), dict):
            arr_prefix = f"{prefix}[]" if prefix else "[]"
            _collect(cast(dict[str, Any], node["items"]), arr_prefix, seen)
            return
        if ntype == "object" and isinstance(node.get("properties"), dict):
            raw_props = cast(dict[str, Any], node["properties"])
            for prop_name, prop_schema in raw_props.items():
                if not isinstance(prop_schema, dict):
                    continue
                path = f"{prefix}.{prop_name}" if prefix else prop_name
                if path in seen:
                    continue
                paths.append(path)
                _collect(cast(dict[str, Any], prop_schema), path, seen | {path})

    _collect(raw, "", frozenset())
    return paths


def _build_repair_prompt(schema_model: type[BaseModel]) -> str:
    """Build a repair instruction referencing schema field paths only (no data/values)."""
    paths = ", ".join(schema_field_paths(schema_model))
    return (
        "Your previous output was not valid JSON matching the required schema. "
        "Return valid JSON only with no extra keys or markdown fences. "
        f"Allowed schema field paths: {paths}."
    )


class _SingleProviderLlm:
    provider: str
    model: str

    async def _call_once(
        self,
        system: str,
        user: str,
        schema_model: type[T],
    ) -> tuple[str, LlmUsage, float]:
        raise NotImplementedError

    async def generate_json(
        self,
        system: str,
        user: str,
        schema_model: type[T],
    ) -> BuilderResult[T]:
        raw_text, usage, latency_ms = await self._call_once(system, user, schema_model)
        try:
            parsed = schema_model.model_validate_json(_strip_json_fences(raw_text))
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            raise BuilderLlmError(
                f"Invalid JSON from provider={self.provider} model={self.model}",
                provider=self.provider,
                category="invalid_json",
                exc_class=type(exc).__name__,
                invalid_json=True,
            ) from exc
        return BuilderResult(
            parsed=parsed,
            usage=usage,
            provider=self.provider,
            model=self.model,
            latency_ms=latency_ms,
        )


class GeminiBuilderLlm(_SingleProviderLlm):
    """Non-streaming Gemini generateContent client with structured JSON output.

    Official docs:
    - https://ai.google.dev/api/generate-content#method:-models.generatecontent
    - https://ai.google.dev/gemini-api/docs/structured-output
    - https://ai.google.dev/gemini-api/docs/thinking
    """

    provider = "gemini"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 60.0,
        thinking_level: str | None = None,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self.model = model.removeprefix("models/")
        self._timeout_s = timeout_s
        self._thinking_level = thinking_level

    async def _call_once(
        self,
        system: str,
        user: str,
        schema_model: type[T],
    ) -> tuple[str, LlmUsage, float]:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        gen_cfg: dict[str, object] = {
            "responseMimeType": "application/json",
            "responseSchema": to_gemini_response_schema(schema_model),
        }
        if self._thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self._thinking_level}

        payload: dict[str, object] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
        t0 = time.monotonic()
        try:
            resp = await self._client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self._timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise BuilderLlmError(
                f"Gemini request timed out model={self.model}",
                provider=self.provider,
                category="timeout",
                exc_class=type(exc).__name__,
            ) from exc
        except httpx.TransportError as exc:
            raise BuilderLlmError(
                f"Gemini transport error model={self.model}",
                provider=self.provider,
                category="connect",
                exc_class=type(exc).__name__,
            ) from exc

        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if resp.status_code >= 400:
            category = _classify_http_status(resp.status_code, resp.text)
            raise BuilderLlmError(
                f"Gemini HTTP {resp.status_code} category={category} model={self.model}",
                provider=self.provider,
                category=category,
                status_code=resp.status_code,
                exc_class="HTTPStatusError",
                retry_after_seconds=parse_retry_after(resp.headers.get("retry-after")),
            )

        try:
            body = _GeminiResponse.model_validate_json(resp.text)
        except (ValidationError, ValueError) as exc:
            raise BuilderLlmError(
                f"Gemini returned unparseable envelope model={self.model}",
                provider=self.provider,
                category="parse_error",
                status_code=resp.status_code,
                exc_class=type(exc).__name__,
            ) from exc

        if body.prompt_feedback is not None and body.prompt_feedback.block_reason:
            raise BuilderLlmError(
                f"Gemini safety blocked model={self.model}",
                provider=self.provider,
                category="safety_blocked",
                status_code=resp.status_code,
                exc_class="SafetyBlockError",
            )
        if not body.candidates:
            raise BuilderLlmError(
                f"Gemini returned empty candidates model={self.model}",
                provider=self.provider,
                category="empty_candidate",
                status_code=resp.status_code,
                exc_class="EmptyCandidateError",
            )
        cand0 = body.candidates[0]
        if cand0.finish_reason and cand0.finish_reason.upper() in _SAFETY_FINISH_REASONS:
            raise BuilderLlmError(
                f"Gemini safety finish_reason={cand0.finish_reason} model={self.model}",
                provider=self.provider,
                category="safety_blocked",
                status_code=resp.status_code,
                exc_class="SafetyBlockError",
            )

        texts = [p.text for p in cand0.content.parts if p.text and not p.thought]
        if not texts:
            raise BuilderLlmError(
                f"Gemini candidate contained no text model={self.model}",
                provider=self.provider,
                category="empty_candidate",
                status_code=resp.status_code,
                exc_class="EmptyCandidateError",
            )

        usage = LlmUsage(
            prompt_tokens=body.usage_metadata.prompt_token_count if body.usage_metadata else None,
            completion_tokens=(
                body.usage_metadata.candidates_token_count if body.usage_metadata else None
            ),
        )
        logger.info(
            "builder_llm_call provider=%s model=%s status=%d prompt_tokens=%s "
            "completion_tokens=%s latency_ms=%.1f",
            self.provider,
            self.model,
            resp.status_code,
            usage.prompt_tokens,
            usage.completion_tokens,
            latency_ms,
        )
        return "".join(texts), usage, latency_ms


class GroqBuilderLlm(_SingleProviderLlm):
    """Non-streaming Groq chat completions client using JSON mode.

    Official docs:
    - https://console.groq.com/docs/api-reference#chat-create
    - https://console.groq.com/docs/structured-outputs
    """

    provider = "groq"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 60.0,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self.model = model
        self._timeout_s = timeout_s

    async def _call_once(
        self,
        system: str,
        user: str,
        schema_model: type[T],
    ) -> tuple[str, LlmUsage, float]:
        del schema_model
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        t0 = time.monotonic()
        try:
            resp = await self._client.post(
                GROQ_CHAT_URL,
                headers=headers,
                json=payload,
                timeout=self._timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise BuilderLlmError(
                f"Groq request timed out model={self.model}",
                provider=self.provider,
                category="timeout",
                exc_class=type(exc).__name__,
            ) from exc
        except httpx.TransportError as exc:
            raise BuilderLlmError(
                f"Groq transport error model={self.model}",
                provider=self.provider,
                category="connect",
                exc_class=type(exc).__name__,
            ) from exc

        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if resp.status_code >= 400:
            category = _classify_http_status(resp.status_code, resp.text)
            raise BuilderLlmError(
                f"Groq HTTP {resp.status_code} category={category} model={self.model}",
                provider=self.provider,
                category=category,
                status_code=resp.status_code,
                exc_class="HTTPStatusError",
                retry_after_seconds=parse_retry_after(resp.headers.get("retry-after")),
            )

        try:
            body = _GroqResponse.model_validate_json(resp.text)
        except (ValidationError, ValueError) as exc:
            raise BuilderLlmError(
                f"Groq returned unparseable envelope model={self.model}",
                provider=self.provider,
                category="parse_error",
                status_code=resp.status_code,
                exc_class=type(exc).__name__,
            ) from exc

        content = body.choices[0].message.content if body.choices else None
        if not content:
            raise BuilderLlmError(
                f"Groq returned empty choice content model={self.model}",
                provider=self.provider,
                category="empty_candidate",
                status_code=resp.status_code,
                exc_class="EmptyCandidateError",
            )

        usage = LlmUsage(
            prompt_tokens=body.usage.prompt_tokens if body.usage else None,
            completion_tokens=body.usage.completion_tokens if body.usage else None,
        )
        logger.info(
            "builder_llm_call provider=%s model=%s status=%d prompt_tokens=%s "
            "completion_tokens=%s latency_ms=%.1f",
            self.provider,
            self.model,
            resp.status_code,
            usage.prompt_tokens,
            usage.completion_tokens,
            latency_ms,
        )
        return content, usage, latency_ms


class BuilderLlmChain:
    """Primary -> fallback structured JSON chain with budget, semaphore, 429 wait, and repair."""

    def __init__(
        self,
        entries: list[_SingleProviderLlm],
        *,
        budget: BuildBudget,
        concurrency: int = 2,
        max_retry_wait_s: float = MAX_RETRY_AFTER_WAIT_S,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not entries:
            raise ValueError("BuilderLlmChain requires at least one configured provider")
        self._entries = entries
        self.budget = budget
        self._sem = asyncio.Semaphore(max(1, concurrency))
        self._max_retry_wait_s = max_retry_wait_s
        self._sleep = sleep_fn

    async def generate_json(
        self,
        system: str,
        user: str,
        schema_model: type[T],
    ) -> BuilderResult[T]:
        last_err: BuilderLlmError | None = None

        async with self._sem:
            for entry in self._entries:
                waited_429 = False
                repaired = False
                cur_system = system

                while True:
                    self.budget.consume()
                    try:
                        return await entry.generate_json(cur_system, user, schema_model)
                    except BuilderLlmError as exc:
                        last_err = exc
                        if exc.status_code == 429 and not waited_429:
                            waited_429 = True
                            wait_s = min(
                                max(exc.retry_after_seconds or 1.0, 0.0),
                                self._max_retry_wait_s,
                            )
                            logger.warning(
                                "builder_llm_retry_429 provider=%s model=%s wait_s=%.1f",
                                entry.provider,
                                entry.model,
                                wait_s,
                            )
                            await self._sleep(wait_s)
                            continue
                        if exc.invalid_json and not repaired:
                            repaired = True
                            logger.warning(
                                "builder_llm_repair_json provider=%s model=%s",
                                entry.provider,
                                entry.model,
                            )
                            cur_system = f"{system}\n\n{_build_repair_prompt(schema_model)}"
                            continue
                        logger.warning(
                            "builder_llm_failover provider=%s model=%s category=%s status=%s "
                            "exc=%s invalid_json=%s",
                            entry.provider,
                            entry.model,
                            exc.category,
                            exc.status_code,
                            exc.exc_class,
                            exc.invalid_json,
                        )
                        break

        raise last_err or BuilderLlmError("All builder LLM providers failed")


def _make_provider(
    client: httpx.AsyncClient,
    provider: str,
    model: str,
    settings: Settings,
) -> _SingleProviderLlm | None:
    if provider == "gemini":
        if settings.gemini_api_key is None:
            return None
        return GeminiBuilderLlm(
            client=client,
            api_key=settings.gemini_api_key.get_secret_value(),
            model=model,
            timeout_s=settings.graph_llm_timeout_s,
            thinking_level=settings.graph_thinking_level,
        )
    if provider == "groq":
        if settings.groq_api_key is None:
            return None
        return GroqBuilderLlm(
            client=client,
            api_key=settings.groq_api_key.get_secret_value(),
            model=model,
            timeout_s=settings.graph_llm_timeout_s,
        )
    return None


def build_llm_chain(
    client: httpx.AsyncClient,
    settings: Settings,
    *,
    budget: BuildBudget | None = None,
) -> BuilderLlmChain:
    """Create the configured primary -> fallback BuilderLlmChain from settings."""
    entries: list[_SingleProviderLlm] = []
    if settings.graph_builder_model:
        primary = _make_provider(
            client,
            settings.graph_builder_provider,
            settings.graph_builder_model,
            settings,
        )
        if primary is not None:
            entries.append(primary)
    if settings.graph_builder_fallback_provider and settings.graph_builder_fallback_model:
        fallback = _make_provider(
            client,
            settings.graph_builder_fallback_provider,
            settings.graph_builder_fallback_model,
            settings,
        )
        if fallback is not None:
            entries.append(fallback)
    return BuilderLlmChain(
        entries,
        budget=budget or BuildBudget(settings.graph_max_llm_calls),
        concurrency=settings.graph_llm_concurrency,
    )
