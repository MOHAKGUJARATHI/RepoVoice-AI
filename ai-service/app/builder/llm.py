"""Non-streaming structured JSON LLM client for offline Question Graph building.

Official API docs:
- Gemini generateContent & structured outputs:
  https://ai.google.dev/gemini-api/docs/structured-output
  https://ai.google.dev/api/generate-content#method:-models.generatecontent
  https://ai.google.dev/gemini-api/docs/thinking
- Groq chat completions, JSON mode, reasoning_effort, and rate-limit headers:
  https://console.groq.com/docs/api-reference#chat-create
  https://console.groq.com/docs/structured-outputs
  https://console.groq.com/docs/rate-limits
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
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
MAX_RETRY_AFTER_WAIT_S = 30.0
MAX_PRIMARY_ATTEMPTS = 3
MAX_LENGTH_COMPLETION_TOKENS = 6000
CLAIMS_MAX_COMPLETION_TOKENS = 3500
NODE_DRAFT_MAX_COMPLETION_TOKENS = 1500
PACE_WINDOW_S = 60.0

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
    "length_truncated",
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
_RESET_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")


class BudgetExceededError(RuntimeError):
    """Raised when an offline build exceeds its configured LLM call budget."""


class QuotaLowError(RuntimeError):
    """Raised when remaining daily requests drop below GRAPH_MIN_DAILY_REQUESTS."""

    def __init__(self, remaining_requests: int, min_required: int) -> None:
        super().__init__(
            f"Daily request quota low ({remaining_requests} remaining < {min_required} required)"
        )
        self.remaining_requests = remaining_requests
        self.min_required = min_required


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
    remaining_requests: int | None = None
    remaining_tokens: int | None = None


@dataclass(frozen=True)
class BuilderResult[T: BaseModel]:
    """Validated structured JSON response plus non-secret call metadata."""

    parsed: T
    usage: LlmUsage
    provider: str
    model: str
    latency_ms: float


class BuildBudget:
    """Call counter enforcing GRAPH_MAX_LLM_CALLS."""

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


def parse_reset_duration_s(raw: str | None) -> float | None:
    """Parse Groq x-ratelimit-reset-* durations such as '1m2.5s', '6s', or '500ms'."""
    if not raw:
        return None
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    total = 0.0
    matched = False
    for num_str, unit in _RESET_PART_RE.findall(cleaned):
        matched = True
        val = float(num_str)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "s":
            total += val
        elif unit == "m":
            total += val * 60.0
        elif unit == "h":
            total += val * 3600.0
    if matched:
        return total
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_int_header(raw: str | None) -> int | None:
    if raw is None:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


class GroqTokenPacer:
    """Sliding 60 s TPM pacer per Groq model with header correction."""

    def __init__(
        self,
        tpm_limit: int,
        *,
        window_s: float = PACE_WINDOW_S,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.tpm_limit = max(1, tpm_limit)
        self.window_s = window_s
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._windows: dict[str, list[list[float]]] = {}
        self._header_blocks: dict[str, tuple[int, float]] = {}
        self.total_pace_wait_ms: float = 0.0

    def _prune(self, model: str, now: float) -> list[list[float]]:
        entries = self._windows.setdefault(model, [])
        cutoff = now - self.window_s
        pruned = [e for e in entries if e[0] > cutoff]
        self._windows[model] = pruned
        return pruned

    def estimate_tokens(self, system: str, user: str, max_completion_tokens: int) -> int:
        """Conservative token estimate: prompt chars / 4 + max_completion_tokens."""
        prompt_est = max(1, (len(system) + len(user)) // 4)
        return prompt_est + max_completion_tokens

    async def acquire(self, model: str, estimated_tokens: int) -> tuple[float, int]:
        """Wait if sending estimated_tokens would exceed the 60 s window; return (wait_ms, idx)."""
        needed = min(estimated_tokens, self.tpm_limit)
        wait_total_s = 0.0

        while True:
            now = self._clock()
            entries = self._prune(model, now)
            header_info = self._header_blocks.get(model)
            if header_info is not None:
                rem_tokens, reset_at = header_info
                if now >= reset_at:
                    del self._header_blocks[model]
                elif rem_tokens < needed:
                    wait_s = max(0.05, reset_at - now)
                    await self._sleep(wait_s)
                    wait_total_s += wait_s
                    continue

            used = sum(e[1] for e in entries)
            if used + needed <= self.tpm_limit or not entries:
                entry = [now, float(estimated_tokens)]
                entries.append(entry)
                wait_ms = round(wait_total_s * 1000.0, 1)
                self.total_pace_wait_ms = round(self.total_pace_wait_ms + wait_ms, 1)
                return wait_ms, id(entry)

            # Sleep until enough oldest entries expire.
            excess = (used + needed) - self.tpm_limit
            freed = 0.0
            wait_until = entries[0][0] + self.window_s
            for ts, toks in sorted(entries, key=lambda e: e[0]):
                freed += toks
                wait_until = ts + self.window_s
                if freed >= excess:
                    break
            wait_s = max(0.05, wait_until - now)
            await self._sleep(wait_s)
            wait_total_s += wait_s

    def reconcile(
        self,
        model: str,
        reservation_id: int,
        actual_tokens: int | None,
        *,
        remaining_tokens: int | None = None,
        reset_seconds: float | None = None,
    ) -> None:
        """Replace reserved estimate with actual token usage and record header limits."""
        now = self._clock()
        entries = self._prune(model, now)
        if actual_tokens is not None:
            for entry in entries:
                if id(entry) == reservation_id:
                    entry[1] = float(max(0, actual_tokens))
                    break
        if remaining_tokens is not None and reset_seconds is not None and reset_seconds > 0:
            self._header_blocks[model] = (remaining_tokens, now + reset_seconds)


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
    finish_reason: str | None = None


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
        *,
        max_completion_tokens: int | None = None,
    ) -> tuple[str, LlmUsage, float]:
        raise NotImplementedError

    async def generate_json(
        self,
        system: str,
        user: str,
        schema_model: type[T],
        *,
        max_completion_tokens: int | None = None,
    ) -> BuilderResult[T]:
        raw_text, usage, latency_ms = await self._call_once(
            system,
            user,
            schema_model,
            max_completion_tokens=max_completion_tokens,
        )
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
        *,
        max_completion_tokens: int | None = None,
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
        if max_completion_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_completion_tokens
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
    """Non-streaming Groq chat completions client with JSON mode, reasoning_effort, and pacing.

    Official docs:
    - https://console.groq.com/docs/api-reference#chat-create
    - https://console.groq.com/docs/structured-outputs
    - https://console.groq.com/docs/rate-limits
    """

    provider = "groq"

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 60.0,
        reasoning_effort: str = "low",
        max_completion_tokens: int = NODE_DRAFT_MAX_COMPLETION_TOKENS,
        pacer: GroqTokenPacer | None = None,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self.model = model
        self._timeout_s = timeout_s
        self._reasoning_effort = reasoning_effort
        self._default_max_completion_tokens = max_completion_tokens
        self.pacer = pacer

    async def _call_once(
        self,
        system: str,
        user: str,
        schema_model: type[T],
        *,
        max_completion_tokens: int | None = None,
    ) -> tuple[str, LlmUsage, float]:
        del schema_model
        cap = max_completion_tokens or self._default_max_completion_tokens
        res_id: int | None = None
        if self.pacer is not None:
            est = self.pacer.estimate_tokens(system, user, cap)
            _wait_ms, res_id = await self.pacer.acquire(self.model, est)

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
            "reasoning_effort": self._reasoning_effort,
            "max_completion_tokens": cap,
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
            if self.pacer is not None and res_id is not None:
                self.pacer.reconcile(self.model, res_id, 0)
            raise BuilderLlmError(
                f"Groq request timed out model={self.model}",
                provider=self.provider,
                category="timeout",
                exc_class=type(exc).__name__,
            ) from exc
        except httpx.TransportError as exc:
            if self.pacer is not None and res_id is not None:
                self.pacer.reconcile(self.model, res_id, 0)
            raise BuilderLlmError(
                f"Groq transport error model={self.model}",
                provider=self.provider,
                category="connect",
                exc_class=type(exc).__name__,
            ) from exc

        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        rem_reqs = _parse_int_header(resp.headers.get("x-ratelimit-remaining-requests"))
        rem_toks = _parse_int_header(resp.headers.get("x-ratelimit-remaining-tokens"))
        reset_toks = parse_reset_duration_s(resp.headers.get("x-ratelimit-reset-tokens"))

        if resp.status_code >= 400:
            if self.pacer is not None and res_id is not None:
                self.pacer.reconcile(
                    self.model,
                    res_id,
                    0,
                    remaining_tokens=rem_toks,
                    reset_seconds=reset_toks,
                )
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
            if self.pacer is not None and res_id is not None:
                self.pacer.reconcile(self.model, res_id, None)
            raise BuilderLlmError(
                f"Groq returned unparseable envelope model={self.model}",
                provider=self.provider,
                category="parse_error",
                status_code=resp.status_code,
                exc_class=type(exc).__name__,
            ) from exc

        prompt_toks = body.usage.prompt_tokens if body.usage else None
        comp_toks = body.usage.completion_tokens if body.usage else None
        actual_total = (
            (prompt_toks or 0) + (comp_toks or 0)
            if (prompt_toks is not None or comp_toks is not None)
            else None
        )
        if self.pacer is not None and res_id is not None:
            self.pacer.reconcile(
                self.model,
                res_id,
                actual_total,
                remaining_tokens=rem_toks,
                reset_seconds=reset_toks,
            )

        finish_reason = body.choices[0].finish_reason if body.choices else None
        if finish_reason == "length":
            raise BuilderLlmError(
                f"Groq output truncated at max_completion_tokens={cap} model={self.model}",
                provider=self.provider,
                category="length_truncated",
                status_code=resp.status_code,
                exc_class="LengthTruncatedError",
            )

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
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            remaining_requests=rem_reqs,
            remaining_tokens=rem_toks,
        )
        logger.info(
            "builder_llm_call provider=%s model=%s status=%d prompt_tokens=%s "
            "completion_tokens=%s rem_reqs=%s latency_ms=%.1f",
            self.provider,
            self.model,
            resp.status_code,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.remaining_requests,
            latency_ms,
        )
        return content, usage, latency_ms


class BuilderLlmChain:
    """Primary -> fallback structured JSON chain with budget, pacing, 429 retry, and quota."""

    def __init__(
        self,
        entries: list[_SingleProviderLlm],
        *,
        budget: BuildBudget,
        concurrency: int = 1,
        max_retry_wait_s: float = MAX_RETRY_AFTER_WAIT_S,
        max_primary_attempts: int = MAX_PRIMARY_ATTEMPTS,
        min_daily_requests: int = 15,
        force: bool = False,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not entries:
            raise ValueError("BuilderLlmChain requires at least one configured provider")
        self._entries = entries
        self.budget = budget
        self._sem = asyncio.Semaphore(max(1, concurrency))
        self._max_retry_wait_s = max_retry_wait_s
        self._max_primary_attempts = max(1, max_primary_attempts)
        self._min_daily_requests = min_daily_requests
        self._force = force
        self._sleep = sleep_fn

        # Non-secret build telemetry
        self.calls_made: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.models_used: list[str] = []
        self.providers_used: list[str] = []
        self.remaining_daily_requests: int | None = None
        self.total_latency_ms: float = 0.0

    @property
    def pace_wait_ms(self) -> float:
        total = 0.0
        seen: set[int] = set()
        for entry in self._entries:
            if isinstance(entry, GroqBuilderLlm) and entry.pacer is not None:
                pid = id(entry.pacer)
                if pid not in seen:
                    seen.add(pid)
                    total += entry.pacer.total_pace_wait_ms
        return round(total, 1)

    def check_quota(self) -> None:
        """Raise QuotaLowError if daily requests are below threshold and --force is unset."""
        if (
            not self._force
            and self.remaining_daily_requests is not None
            and self.remaining_daily_requests < self._min_daily_requests
        ):
            raise QuotaLowError(self.remaining_daily_requests, self._min_daily_requests)

    def _record_result(self, result: BuilderResult[Any]) -> None:
        self.calls_made += 1
        self.prompt_tokens += result.usage.prompt_tokens or 0
        self.completion_tokens += result.usage.completion_tokens or 0
        self.total_latency_ms = round(self.total_latency_ms + result.latency_ms, 1)
        if result.model not in self.models_used:
            self.models_used.append(result.model)
        if result.provider not in self.providers_used:
            self.providers_used.append(result.provider)
        if result.usage.remaining_requests is not None:
            self.remaining_daily_requests = result.usage.remaining_requests

    async def generate_json(
        self,
        system: str,
        user: str,
        schema_model: type[T],
        *,
        max_completion_tokens: int | None = None,
    ) -> BuilderResult[T]:
        last_err: BuilderLlmError | None = None

        async with self._sem:
            for entry_idx, entry in enumerate(self._entries):
                attempts_allowed = self._max_primary_attempts if entry_idx == 0 else 2
                attempts = 0
                repaired = False
                length_retried = False
                cur_system = system
                cur_cap = max_completion_tokens or (
                    entry._default_max_completion_tokens  # type: ignore[reportPrivateUsage]
                    if isinstance(entry, GroqBuilderLlm)
                    else None
                )

                while attempts < attempts_allowed:
                    self.budget.consume()
                    attempts += 1
                    try:
                        res = await entry.generate_json(
                            cur_system,
                            user,
                            schema_model,
                            max_completion_tokens=cur_cap,
                        )
                        self._record_result(res)
                        return res
                    except BuilderLlmError as exc:
                        last_err = exc
                        if exc.status_code == 429 and attempts < attempts_allowed:
                            wait_s = min(
                                max(exc.retry_after_seconds or 2.0, 0.0),
                                self._max_retry_wait_s,
                            )
                            logger.warning(
                                "builder_llm_retry_429 provider=%s model=%s attempt=%d wait_s=%.1f",
                                entry.provider,
                                entry.model,
                                attempts,
                                wait_s,
                            )
                            await self._sleep(wait_s)
                            continue
                        if exc.category == "length_truncated" and not length_retried:
                            length_retried = True
                            base = cur_cap or NODE_DRAFT_MAX_COMPLETION_TOKENS
                            cur_cap = min(base * 2, MAX_LENGTH_COMPLETION_TOKENS)
                            attempts_allowed += 1
                            logger.warning(
                                "builder_llm_retry_length provider=%s model=%s new_cap=%d",
                                entry.provider,
                                entry.model,
                                cur_cap,
                            )
                            continue
                        if exc.invalid_json and not repaired:
                            repaired = True
                            attempts_allowed += 1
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
    pacer: GroqTokenPacer,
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
            reasoning_effort=settings.graph_groq_reasoning_effort,
            max_completion_tokens=NODE_DRAFT_MAX_COMPLETION_TOKENS,
            pacer=pacer,
        )
    return None


def build_llm_chain(
    client: httpx.AsyncClient,
    settings: Settings,
    *,
    budget: BuildBudget | None = None,
    force: bool = False,
    pacer: GroqTokenPacer | None = None,
) -> BuilderLlmChain:
    """Create the configured primary -> fallback BuilderLlmChain from settings."""
    shared_pacer = pacer or GroqTokenPacer(settings.graph_groq_tpm)
    entries: list[_SingleProviderLlm] = []
    if settings.graph_builder_model:
        primary = _make_provider(
            client,
            settings.graph_builder_provider,
            settings.graph_builder_model,
            settings,
            shared_pacer,
        )
        if primary is not None:
            entries.append(primary)
    if settings.graph_builder_fallback_provider and settings.graph_builder_fallback_model:
        fallback = _make_provider(
            client,
            settings.graph_builder_fallback_provider,
            settings.graph_builder_fallback_model,
            settings,
            shared_pacer,
        )
        if fallback is not None:
            entries.append(fallback)
    return BuilderLlmChain(
        entries,
        budget=budget or BuildBudget(settings.graph_max_llm_calls),
        concurrency=settings.graph_llm_concurrency,
        min_daily_requests=settings.graph_min_daily_requests,
        force=force,
    )
