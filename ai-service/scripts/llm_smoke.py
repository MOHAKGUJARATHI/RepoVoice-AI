from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.voice.answer_kind import is_non_answer  # noqa: E402
from app.voice.llm_client import LlmChain, LlmUnavailableError, build_llm_chain_entries  # noqa: E402
from app.voice.openers import choose_opener  # noqa: E402
from app.voice.prompts import build_messages  # noqa: E402
from app.voice.reply_parser import ClauseChunker, ReplyParser  # noqa: E402
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE  # noqa: E402
from app.voice.speakable import to_speakable  # noqa: E402

SAMPLE_CANDIDATE_ANSWER = (
    "I parse the JSON body first with express.json and then run HMAC verification on the result."
)


async def run_smoke(*, model_index: int | None, simulate_429: bool) -> None:
    """Run one streaming LLM reply turn against the sample node and print timings/chunks."""
    settings = get_settings()
    entries = build_llm_chain_entries(settings, force_index=model_index)
    if not entries:
        print(f"skipped: no configured LLM entry for model_index={model_index}")
        return

    simulate_set = {0} if simulate_429 else None
    chain = LlmChain(
        entries=entries,
        first_token_timeout_ms=settings.llm_first_token_timeout_ms,
        simulate_429_indices=simulate_set,
    )
    messages = build_messages(
        node=SAMPLE_WEBHOOK_NODE,
        suggested_state="CLARIFY",
        history=[],
        candidate_answer=SAMPLE_CANDIDATE_ANSWER,
        opener=choose_opener("CLARIFY", []),
        non_answer=is_non_answer(SAMPLE_CANDIDATE_ANSWER),
    )

    t_start = time.monotonic()
    try:
        try:
            stream = await chain.start_stream(messages)
        except LlmUnavailableError as exc:
            meta_str = exc.last_meta.format_summary() if exc.last_meta is not None else "no_meta"
            print(f"unavailable: {exc} ({meta_str})")
            return

        parser = ReplyParser(suggested_state="CLARIFY")
        chunker = ClauseChunker(max_words=settings.llm_max_reply_words)
        chunks: list[str] = []
        first_chunk_ms: float | None = None
        try:
            async for delta in stream.chunks():
                text = parser.feed(delta)
                if text:
                    for chunk in chunker.feed(text):
                        speakable = to_speakable(chunk)
                        if not speakable:
                            continue
                        if first_chunk_ms is None:
                            first_chunk_ms = round((time.monotonic() - t_start) * 1000.0, 1)
                        chunks.append(speakable)
                if chunker.reached_limit:
                    await stream.aclose()
                    break
            if not chunker.reached_limit:
                tail = parser.flush()
                if tail:
                    for chunk in chunker.feed(tail):
                        speakable = to_speakable(chunk)
                        if not speakable:
                            continue
                        if first_chunk_ms is None:
                            first_chunk_ms = round((time.monotonic() - t_start) * 1000.0, 1)
                        chunks.append(speakable)
                for chunk in chunker.flush():
                    speakable = to_speakable(chunk)
                    if not speakable:
                        continue
                    if first_chunk_ms is None:
                        first_chunk_ms = round((time.monotonic() - t_start) * 1000.0, 1)
                    chunks.append(speakable)
        finally:
            await stream.aclose()

        total_ms = round((time.monotonic() - t_start) * 1000.0, 1)
        print(f"model: {stream.model} ({stream.provider})")
        print(f"state: {parser.state or 'CLARIFY'}")
        for idx, chunk in enumerate(chunks, start=1):
            print(f"chunk[{idx}]: {chunk}")
        print(f"full_reply: {' '.join(chunks)}")
        print(f"first_token_ms: {stream.first_token_ms}")
        print(f"first_chunk_ms: {first_chunk_ms}")
        print(f"total_ms: {total_ms}")
        print(f"usage: {stream.meta.format_summary()}")
    finally:
        await chain.aclose()


def main() -> None:
    """CLI entrypoint for live LLM smoke testing."""
    parser = argparse.ArgumentParser(description="Streaming LLM reply smoke test")
    parser.add_argument(
        "--model-index",
        type=int,
        default=None,
        help="Force a single chain slot (0=primary Groq, 1=secondary Groq, 2=Gemini).",
    )
    parser.add_argument(
        "--simulate-429",
        action="store_true",
        help="Simulate HTTP 429 on the first entry to exercise failover.",
    )
    args = parser.parse_args()
    asyncio.run(
        run_smoke(
            model_index=args.model_index,
            simulate_429=bool(args.simulate_429),
        )
    )


if __name__ == "__main__":
    main()
