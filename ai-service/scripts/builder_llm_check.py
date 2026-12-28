"""Diagnostic CLI to test a single builder LLM model with tiny or ResumeClaims schema."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.builder.claims import (  # noqa: E402
    CLAIM_EXTRACTION_SYSTEM_PROMPT,
    ResumeClaims,
    build_claim_extraction_user_prompt,
)
from app.builder.llm import (  # noqa: E402
    BuildBudget,
    BuilderLlmChain,
    BuilderLlmError,
    GeminiBuilderLlm,
    GroqBuilderLlm,
)
from app.config import get_settings  # noqa: E402

_SYNTHETIC_RESUME = (
    "DemoPay\n"
    "Technologies: Node.js, Express, MongoDB, JWT\n"
    "Implemented JWT authentication and Stripe webhook verification for payment events.\n"
    "Skills: Node.js, MongoDB, English, Teamwork\n"
)


class _TinyOk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    provider: str = args.provider
    model: str = args.model
    timeout_s = 20.0

    async with httpx.AsyncClient() as client:
        entry: GeminiBuilderLlm | GroqBuilderLlm
        if provider == "gemini":
            if settings.gemini_api_key is None:
                print(f"provider={provider} model={model} category=missing_key")
                return 1
            entry = GeminiBuilderLlm(
                client=client,
                api_key=settings.gemini_api_key.get_secret_value(),
                model=model,
                timeout_s=timeout_s,
                thinking_level=settings.graph_thinking_level,
            )
        else:
            if settings.groq_api_key is None:
                print(f"provider={provider} model={model} category=missing_key")
                return 1
            entry = GroqBuilderLlm(
                client=client,
                api_key=settings.groq_api_key.get_secret_value(),
                model=model,
                timeout_s=timeout_s,
            )

        if args.claims_schema:
            system = CLAIM_EXTRACTION_SYSTEM_PROMPT
            user = build_claim_extraction_user_prompt(_SYNTHETIC_RESUME)
            schema: type[BaseModel] = ResumeClaims
        else:
            system = "Return JSON"
            user = "ok"
            schema = _TinyOk

        t0 = time.monotonic()
        try:
            if args.no_fallback:
                res = await entry.generate_json(system, user, schema)
            else:
                chain = BuilderLlmChain([entry], budget=BuildBudget(2))
                res = await chain.generate_json(system, user, schema)
        except BuilderLlmError as exc:
            elapsed = round((time.monotonic() - t0) * 1000.0, 1)
            print(
                f"provider={provider} model={model} schema={schema.__name__} "
                f"result=ERROR category={exc.category} status={exc.status_code} "
                f"exc={exc.exc_class} latency_ms={elapsed}"
            )
            return 1

        print(
            f"provider={res.provider} model={res.model} schema={schema.__name__} "
            f"result=OK status=200 latency_ms={res.latency_ms} "
            f"prompt_tokens={res.usage.prompt_tokens} "
            f"completion_tokens={res.usage.completion_tokens}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a single builder LLM model.")
    parser.add_argument("--provider", choices=["gemini", "groq"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--claims-schema", action="store_true")
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
