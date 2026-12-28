import json
import logging
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from app.builder.llm import (
    BudgetExceededError,
    BuildBudget,
    BuilderLlmChain,
    BuilderLlmError,
    GeminiBuilderLlm,
    GroqBuilderLlm,
    schema_field_paths,
    to_gemini_response_schema,
)


class _Inner(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    score: int | None = None


class _Sample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[_Inner]


def test_gemini_schema_converter_and_field_paths() -> None:
    """Dereferences $defs, uppercases types, handles nullable, and omits data."""
    schema = to_gemini_response_schema(_Sample)
    assert schema["type"] == "OBJECT"
    assert schema["properties"]["items"]["type"] == "ARRAY"
    item_props = schema["properties"]["items"]["items"]["properties"]
    assert item_props["name"]["type"] == "STRING"
    assert item_props["score"]["type"] == "INTEGER"
    assert item_props["score"]["nullable"] is True
    assert "$defs" not in json.dumps(schema)

    paths = schema_field_paths(_Sample)
    assert "items" in paths
    assert "items[].name" in paths
    assert "items[].score" in paths


@pytest.mark.asyncio
async def test_gemini_429_wait_retry_and_thinking_level() -> None:
    """Honors Retry-After once (capped at 20s) and sends optional thinkingConfig."""
    seen_payloads: list[dict[str, Any]] = []
    waits: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        assert request.headers["x-goog-api-key"] == "FAKE-KEY"
        if calls == 1:
            return httpx.Response(429, headers={"retry-after": "99"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": '{"items":[{"name":"ok","score":1}]}'},
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8},
            },
        )

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        gem = GeminiBuilderLlm(
            client,
            "FAKE-KEY",
            "models/test-gemini",
            thinking_level="LOW",
        )
        chain = BuilderLlmChain([gem], budget=BuildBudget(4), sleep_fn=fake_sleep)
        res = await chain.generate_json("sys json", "user", _Sample)

    assert res.parsed.items[0].name == "ok"
    assert res.provider == "gemini"
    assert res.model == "test-gemini"
    assert res.usage.prompt_tokens == 12
    assert res.usage.completion_tokens == 8
    assert waits == [20.0]
    assert seen_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}


@pytest.mark.asyncio
async def test_invalid_json_repair_retry_uses_paths_only_and_never_logs_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Repairs invalid JSON once using schema field paths only; logs no prompts/keys/data."""
    systems: list[str] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        systems.append(body["messages"][0]["content"])
        if calls == 1:
            content = '{"items":[{"name":"bad","extra":"nope"}]}'
        else:
            content = '{"items":[{"name":"fixed"}]}'
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    caplog.set_level(logging.INFO)
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        groq = GroqBuilderLlm(client, "TOP-SECRET-KEY", "test-groq")
        chain = BuilderLlmChain([groq], budget=BuildBudget(4))
        res = await chain.generate_json("Return JSON", "PRIVATE-RESUME-TEXT", _Sample)

    assert res.parsed.items[0].name == "fixed"
    assert "items[].name" in systems[1]
    assert "PRIVATE-RESUME-TEXT" not in systems[1]
    assert "bad" not in systems[1]
    logs = caplog.text
    assert "TOP-SECRET-KEY" not in logs
    assert "PRIVATE-RESUME-TEXT" not in logs
    assert "fixed" not in logs


@pytest.mark.asyncio
async def test_failover_on_5xx_and_timeout_plus_budget_exceeded() -> None:
    """Falls back primary -> secondary on 5xx/timeout and enforces BuildBudget."""
    order: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "googleapis" in str(request.url):
            order.append("gemini")
            return httpx.Response(503)
        order.append("groq")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"items":[{"name":"fb"}]}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        gem = GeminiBuilderLlm(client, "k1", "m1")
        groq = GroqBuilderLlm(client, "k2", "m2")
        chain = BuilderLlmChain([gem, groq], budget=BuildBudget(3))
        res = await chain.generate_json("sys json", "usr", _Sample)
        assert order == ["gemini", "groq"]
        assert res.provider == "groq"

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as client:
        gem = GeminiBuilderLlm(client, "k1", "m1")
        chain = BuilderLlmChain([gem], budget=BuildBudget(1))
        with pytest.raises(BuilderLlmError):
            await chain.generate_json("sys json", "usr", _Sample)
        with pytest.raises(BudgetExceededError):
            await chain.generate_json("sys json", "usr", _Sample)


@pytest.mark.asyncio
async def test_gemini_error_categories_and_no_body_in_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Classifies schema_rejected, safety_blocked, empty_candidate, http_4xx without body logs."""
    cases = [
        (httpx.Response(400, text="INVALID responseSchema SECRET_BODY"), "schema_rejected"),
        (httpx.Response(401, text="bad key SECRET_BODY"), "http_4xx"),
        (httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}), "safety_blocked"),
        (httpx.Response(200, json={"candidates": []}), "empty_candidate"),
        (httpx.Response(200, text="not-json-envelope"), "parse_error"),
    ]
    caplog.set_level(logging.WARNING)
    for resp, expected_cat in cases:
        def _handler(_req: httpx.Request, r: httpx.Response = resp) -> httpx.Response:
            return r

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            gem = GeminiBuilderLlm(client, "k", "m")
            chain = BuilderLlmChain([gem], budget=BuildBudget(2))
            with pytest.raises(BuilderLlmError) as exc_info:
                await chain.generate_json("sys json", "usr", _Sample)
            assert exc_info.value.category == expected_cat

    assert "SECRET_BODY" not in caplog.text
    assert "category=schema_rejected" in caplog.text
    assert "category=safety_blocked" in caplog.text
    assert "category=empty_candidate" in caplog.text
