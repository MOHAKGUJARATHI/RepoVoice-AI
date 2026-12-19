from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.llm_client import LlmChain, LlmUnavailableError, build_llm_chain_entries  # noqa: E402
from app.voice.prompts import build_messages  # noqa: E402
from app.voice.reply_parser import ClauseChunker, ReplyParser  # noqa: E402
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE  # noqa: E402
from app.voice.speakable import to_speakable  # noqa: E402

DEFAULT_DELAY_S = 4.0
RUNS_PER_ANSWER = 3

CANDIDATE_ANSWERS: tuple[tuple[str, str], ...] = (
    (
        "strong",
        "I mount express.raw on the webhook route before express.json, compute the HMAC-SHA256 "
        "over the raw Buffer, compare it with crypto.timingSafeEqual, verify the timestamp "
        "tolerance, and track processed event IDs for idempotency.",
    ),
    ("vague", "For security."),
    (
        "wrong",
        "JSON and raw are the same, so parsing with express.json first doesn't change the "
        "signature.",
    ),
    (
        "rambling",
        "Well, I basically set up Express and then added a bunch of middleware for logging and "
        "CORS and JSON parsing, and then in the webhook route I tried grabbing the body and "
        "checking a header, and sometimes it worked locally when I tested with curl but honestly "
        "I mostly copy-pasted the setup from a blog post and wrapped it in try-catch.",
    ),
    ("idk", "I don't know."),
    (
        "partial",
        "I verify the HMAC signature with the secret from the environment, though I haven't "
        "checked replay timestamps yet.",
    ),
    (
        "redis",
        "I store the processed Stripe event IDs in Redis so duplicate webhook retries are skipped "
        "safely.",
    ),
    ("yes", "yes"),
)

BANNED_PHRASES: tuple[str, ...] = (
    "great answer",
    "certainly",
    "delve",
    "as an ai",
    "that's a great point",
    "thats a great point",
)
_FORBIDDEN_OPENERS_RE = re.compile(r"^\s*(?:you said|you mentioned|you asked)\b", re.IGNORECASE)
_MARKDOWN_RE = re.compile(r"[*`#]|^\s*[-•]\s+", re.MULTILINE)
CHECK_NAMES: tuple[str, ...] = (
    "one_question_mark",
    "word_count_ok",
    "no_banned_phrases",
    "no_restating_opener",
    "no_path_separator",
    "no_markdown",
)


def evaluate_reply(text: str, max_words: int = 35) -> dict[str, bool]:
    """Run pure automated quality checks on one speakable interviewer reply."""
    lowered = text.lower()
    word_count = len(text.split())
    return {
        "one_question_mark": text.count("?") == 1,
        "word_count_ok": 0 < word_count <= max_words,
        "no_banned_phrases": not any(phrase in lowered for phrase in BANNED_PHRASES),
        "no_restating_opener": _FORBIDDEN_OPENERS_RE.search(text) is None,
        "no_path_separator": "/" not in text,
        "no_markdown": _MARKDOWN_RE.search(text) is None,
    }


def compute_pass_rates(results: list[dict[str, bool]]) -> dict[str, float]:
    """Compute fraction (0.0-1.0) passing for each check across a list of check dicts."""
    if not results:
        return {name: 0.0 for name in CHECK_NAMES}
    total = len(results)
    return {
        name: round(sum(1 for r in results if r.get(name, False)) / total, 3)
        for name in CHECK_NAMES
    }


async def _run_one(chain: LlmChain, answer: str, max_words: int) -> tuple[str, str]:
    messages = build_messages(
        node=SAMPLE_WEBHOOK_NODE,
        suggested_state="CLARIFY",
        history=[],
        candidate_answer=answer,
    )
    stream = await chain.start_stream(messages)
    parser = ReplyParser(suggested_state="CLARIFY")
    chunker = ClauseChunker(max_words=max_words)
    chunks: list[str] = []
    try:
        async for delta in stream.chunks():
            parsed = parser.feed(delta)
            if parsed:
                for chunk in chunker.feed(parsed):
                    speakable = to_speakable(chunk)
                    if speakable:
                        chunks.append(speakable)
            if chunker.reached_limit:
                await stream.aclose()
                break
        if not chunker.reached_limit:
            tail = parser.flush()
            if tail:
                for chunk in chunker.feed(tail):
                    speakable = to_speakable(chunk)
                    if speakable:
                        chunks.append(speakable)
            for chunk in chunker.flush():
                speakable = to_speakable(chunk)
                if speakable:
                    chunks.append(speakable)
    finally:
        await stream.aclose()
    return parser.state or "CLARIFY", " ".join(chunks)


async def run_eval(delay_s: float = DEFAULT_DELAY_S) -> None:
    """Evaluate every configured model across 8 candidate answers x 3 runs."""
    settings = get_settings()
    entries = build_llm_chain_entries(settings)
    if not entries:
        print("No LLM entries configured.")
        return

    max_words = settings.llm_max_reply_words
    for entry in entries:
        print(f"\n=== MODEL: {entry.model} ({entry.provider}) ===")
        chain = LlmChain(
            entries=[entry],
            first_token_timeout_ms=max(settings.llm_first_token_timeout_ms, 5000),
        )
        model_checks: list[dict[str, bool]] = []
        errors = 0
        call_num = 0
        try:
            for label, answer in CANDIDATE_ANSWERS:
                for run_idx in range(1, RUNS_PER_ANSWER + 1):
                    if call_num > 0 and delay_s > 0:
                        await asyncio.sleep(delay_s)
                    call_num += 1
                    try:
                        state, reply = await _run_one(chain, answer, max_words)
                    except (LlmUnavailableError, Exception) as exc:
                        errors += 1
                        print(f"[{label} #{run_idx}] ERROR: {type(exc).__name__}")
                        continue
                    checks = evaluate_reply(reply, max_words=max_words)
                    model_checks.append(checks)
                    failed = [k for k, ok in checks.items() if not ok]
                    status = "PASS" if not failed else f"FAIL({','.join(failed)})"
                    print(f"[{label} #{run_idx}] {state} | {status} | {reply}")
        finally:
            await chain.aclose()

        rates = compute_pass_rates(model_checks)
        all_pass = sum(1 for c in model_checks if all(c.values()))
        completed = len(model_checks)
        overall_rate = round(all_pass / completed, 3) if completed else 0.0
        print(
            f"--- Pass rates for {entry.model} "
            f"(completed={completed}, errors={errors}, all_checks={all_pass}/{completed} "
            f"= {overall_rate * 100:.1f}%) ---"
        )
        for name in CHECK_NAMES:
            print(f"  {name}: {rates[name] * 100:.1f}%")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate live LLM reply quality.")
    parser.add_argument(
        "--delay-s",
        type=float,
        default=DEFAULT_DELAY_S,
        help="Seconds to pause between requests per model to avoid burst rate limits.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for live LLM reply quality evaluation."""
    args = _parse_args()
    asyncio.run(run_eval(delay_s=args.delay_s))


if __name__ == "__main__":
    main()
