from __future__ import annotations

import argparse
import asyncio
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

_AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_AI_SERVICE_ROOT))

from app.config import get_settings  # noqa: E402
from app.providers import StreamMeta  # noqa: E402
from app.voice.answer_kind import is_non_answer  # noqa: E402
from app.voice.llm_client import LlmChain, LlmUnavailableError, build_llm_chain_entries  # noqa: E402
from app.voice.openers import choose_opener, extract_opener  # noqa: E402
from app.voice.prompts import SYSTEM_PROMPT, build_messages  # noqa: E402
from app.voice.reply_parser import ChunkMode, ClauseChunker, ReplyParser  # noqa: E402
from app.voice.sample_node import SAMPLE_WEBHOOK_NODE  # noqa: E402
from app.voice.speakable import to_speakable  # noqa: E402

DEFAULT_DELAY_S = 4.0
DEFAULT_RETRY_WAIT_S = 30.0
RUNS_PER_ANSWER = 3
MAX_OPENER_SHARE = 0.40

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
_YOU_MENTIONED_RE = re.compile(
    r"\b(?:in your answer|you mentioned|you said|you asked)\b",
    re.IGNORECASE,
)
_MARKDOWN_RE = re.compile(r"[*`#]|^\s*[-•]\s+", re.MULTILINE)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "over",
        "to",
        "of",
        "in",
        "for",
        "and",
        "or",
        "with",
        "before",
        "after",
        "against",
        "from",
        "is",
        "are",
        "use",
        "check",
        "verify",
        "handle",
        "prevent",
        "defend",
        "exact",
    }
)

_SUPPORTIVE_CLAUSE_RE = re.compile(r"\bthat(?:'s|\s+is)\s+fine\b", re.IGNORECASE)

CHECK_NAMES: tuple[str, ...] = (
    "one_question_mark",
    "word_count_ok",
    "no_banned_phrases",
    "no_restating_opener",
    "no_you_mentioned",
    "no_path_separator",
    "no_markdown",
    "no_answer_leak",
    "supportive_only_for_nonanswer",
)


def _normalize_for_phrases(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def extract_signal_phrases(signal: str) -> list[str]:
    """Derive distinctive phrases (bigrams and technical tokens) from one expected signal."""
    tokens = [tok for tok in _TOKEN_RE.findall(signal.lower()) if tok not in _STOPWORDS]
    phrases: set[str] = set()
    for tok in tokens:
        if "-" in tok or "." in tok or len(tok) >= 12:
            phrases.add(tok)
    for idx in range(len(tokens) - 1):
        phrases.add(f"{tokens[idx]} {tokens[idx + 1]}")
    return sorted(phrases, key=len, reverse=True)


def find_leaked_signal_phrases(
    reply: str,
    candidate_answer: str,
    expected_signals: Sequence[str],
) -> list[str]:
    """Return non-overlapping expected_signals phrases in reply absent from candidate_answer."""
    norm_reply = f" {_normalize_for_phrases(reply)} "
    norm_candidate = f" {_normalize_for_phrases(candidate_answer)} "
    candidates: set[str] = set()
    for signal in expected_signals:
        for phrase in extract_signal_phrases(signal):
            needle = f" {phrase} "
            if needle in norm_reply and needle not in norm_candidate:
                candidates.add(phrase)
    # Drop substrings of longer matched phrases so one phrase is not counted twice.
    kept: list[str] = []
    for phrase in sorted(candidates, key=len, reverse=True):
        if any(phrase in existing for existing in kept):
            continue
        kept.append(phrase)
    return kept


def check_no_answer_leak(
    reply: str,
    candidate_answer: str,
    expected_signals: Sequence[str],
) -> bool:
    """True when reply contains at most one new expected_signals phrase."""
    return len(find_leaked_signal_phrases(reply, candidate_answer, expected_signals)) <= 1


def check_opener_diversity(
    openers: Sequence[str],
    *,
    max_share: float = MAX_OPENER_SHARE,
) -> tuple[bool, float, dict[str, int]]:
    """Verify no single opener exceeds max_share of completed replies."""
    counts = dict(Counter(opener if opener else "<none>" for opener in openers))
    if not openers:
        return False, 0.0, counts
    max_count = max(counts.values())
    share = round(max_count / len(openers), 3)
    return share <= max_share, share, counts


def check_supportive_only_for_nonanswer(reply: str, candidate_answer: str) -> bool:
    """Allow 'That's fine'/'That is fine' only when candidate_answer is a non-answer."""
    if _SUPPORTIVE_CLAUSE_RE.search(reply) is None:
        return True
    return is_non_answer(candidate_answer)


def check_no_you_mentioned(reply: str) -> bool:
    """True when reply avoids 'In your answer', 'you mentioned', 'you said', 'you asked'."""
    return _YOU_MENTIONED_RE.search(reply) is None


def evaluate_reply(
    text: str,
    max_words: int = 35,
    *,
    candidate_answer: str = "",
    expected_signals: Sequence[str] = (),
) -> dict[str, bool]:
    """Run pure automated quality checks on one speakable interviewer reply."""
    lowered = text.lower()
    word_count = len(text.split())
    return {
        "one_question_mark": text.count("?") == 1,
        "word_count_ok": 0 < word_count <= max_words,
        "no_banned_phrases": not any(phrase in lowered for phrase in BANNED_PHRASES),
        "no_restating_opener": _FORBIDDEN_OPENERS_RE.search(text) is None,
        "no_you_mentioned": check_no_you_mentioned(text),
        "no_path_separator": "/" not in text,
        "no_markdown": _MARKDOWN_RE.search(text) is None,
        "no_answer_leak": check_no_answer_leak(text, candidate_answer, expected_signals),
        "supportive_only_for_nonanswer": check_supportive_only_for_nonanswer(
            text, candidate_answer
        ),
    }


def compute_pass_rates(
    results: list[dict[str, bool]],
    *,
    total_runs: int | None = None,
) -> dict[str, float]:
    """Compute fraction (0.0-1.0) passing for each check (errors count as failures)."""
    denom = len(results) if total_runs is None else total_runs
    if denom <= 0:
        return {name: 0.0 for name in CHECK_NAMES}
    return {
        name: round(sum(1 for r in results if r.get(name, False)) / denom, 3)
        for name in CHECK_NAMES
    }


def format_error_reason(exc: Exception) -> str:
    if isinstance(exc, LlmUnavailableError) and exc.reasons:
        return "; ".join(exc.reasons)
    return type(exc).__name__


def is_rate_limited(exc: Exception) -> bool:
    if not isinstance(exc, LlmUnavailableError):
        return False
    return any("http_429" in reason for reason in exc.reasons)


def _print_prompt_size_breakdown(candidate_answer: str) -> None:
    """Estimate character/token share per prompt section (rough ~4 chars/token)."""
    sys_head, sep, few_shots = SYSTEM_PROMPT.partition("\n\nFew-shot examples:\n")
    sys_rules = sys_head
    few_shot_block = (sep + few_shots) if sep else ""
    signals = "; ".join(SAMPLE_WEBHOOK_NODE.expected_signals)
    wrong = "; ".join(SAMPLE_WEBHOOK_NODE.common_wrong_answers)
    node_block = (
        f"concept: {SAMPLE_WEBHOOK_NODE.concept}\n"
        f"file_ref: {SAMPLE_WEBHOOK_NODE.file_ref or 'none'}\n"
        f"seed_question: {SAMPLE_WEBHOOK_NODE.seed_question}\n"
        f"expected_signals: {signals}\n"
        f"common_wrong_answers: {wrong}"
    )
    parts = [
        ("system_rules", len(sys_rules)),
        ("few_shots", len(few_shot_block)),
        ("node", len(node_block)),
        ("candidate_answer", len(candidate_answer)),
    ]
    total_chars = sum(c for _, c in parts)
    formatted = ", ".join(
        f"{name}={chars}ch(~{round(chars / 4)}tok,{chars * 100 // max(total_chars, 1)}%)"
        for name, chars in parts
    )
    print(f"  prompt_breakdown: {formatted}")


def _print_rate_limit_summary(headers: dict[str, str]) -> None:
    if not headers:
        return
    print("  rate_limit_headers:")
    for key in sorted(headers):
        print(f"    {key}: {headers[key]}")
    req_lim = headers.get("x-ratelimit-limit-requests")
    req_rem = headers.get("x-ratelimit-remaining-requests")
    tok_lim = headers.get("x-ratelimit-limit-tokens")
    tok_rem = headers.get("x-ratelimit-remaining-tokens")
    print(
        f"  rate_limit_note: requests={req_rem}/{req_lim} (check reset header for daily vs min), "
        f"tokens={tok_rem}/{tok_lim} (Groq reports RPD on requests and TPM on tokens)"
    )


async def _run_one(
    chain: LlmChain,
    answer: str,
    max_words: int,
    chunk_mode: ChunkMode = "sentence",
) -> tuple[str, str, StreamMeta]:
    messages = build_messages(
        node=SAMPLE_WEBHOOK_NODE,
        suggested_state="CLARIFY",
        history=[],
        candidate_answer=answer,
        non_answer=is_non_answer(answer),
    )
    stream = await chain.start_stream(messages)
    parser = ReplyParser(suggested_state="CLARIFY")
    chunker = ClauseChunker(max_words=max_words, mode=chunk_mode)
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
    return parser.state or "CLARIFY", " ".join(chunks), stream.meta


async def run_eval(
    delay_s: float = DEFAULT_DELAY_S,
    retry_on_429: bool = False,
    model_index: int | None = None,
) -> None:
    """Evaluate configured LLM chain entries across 8 candidate answers x 3 runs."""
    settings = get_settings()
    entries = build_llm_chain_entries(settings, force_index=model_index)
    if not entries:
        print(f"No LLM entries configured for model_index={model_index}.")
        return

    max_words = settings.llm_max_reply_words
    total_runs = len(CANDIDATE_ANSWERS) * RUNS_PER_ANSWER
    for entry in entries:
        print(f"\n=== MODEL: {entry.model} ({entry.provider}) ===")
        chain = LlmChain(
            entries=[entry],
            first_token_timeout_ms=max(settings.llm_first_token_timeout_ms, 5000),
        )
        model_checks: list[dict[str, bool]] = []
        opener_history: list[str] = []
        observed_openers: list[str] = []
        printed_rate_limits = False
        errors = 0
        call_num = 0
        _print_prompt_size_breakdown(CANDIDATE_ANSWERS[0][1])
        try:
            for label, answer in CANDIDATE_ANSWERS:
                for run_idx in range(1, RUNS_PER_ANSWER + 1):
                    if call_num > 0 and delay_s > 0:
                        await asyncio.sleep(delay_s)
                    call_num += 1
                    chosen_opener = choose_opener("CLARIFY", opener_history)
                    result: tuple[str, str, StreamMeta] | None = None
                    last_exc: Exception | None = None
                    for attempt in range(2):
                        try:
                            result = await _run_one(
                                chain,
                                answer,
                                max_words,
                                chunk_mode=settings.llm_chunk_mode,
                            )
                            break
                        except Exception as exc:
                            last_exc = exc
                            if (
                                not printed_rate_limits
                                and isinstance(exc, LlmUnavailableError)
                                and exc.last_meta is not None
                                and exc.last_meta.rate_limit_headers
                            ):
                                _print_rate_limit_summary(exc.last_meta.rate_limit_headers)
                                printed_rate_limits = True
                            if attempt == 0 and retry_on_429 and is_rate_limited(exc):
                                raw_wait = (
                                    exc.retry_after_seconds
                                    if isinstance(exc, LlmUnavailableError)
                                    else None
                                )
                                wait_s = (
                                    raw_wait if raw_wait is not None else DEFAULT_RETRY_WAIT_S
                                ) + 0.5
                                print(
                                    f"[{label} #{run_idx}] RETRY_429 waiting {wait_s:.1f}s "
                                    f"({format_error_reason(exc)})"
                                )
                                await asyncio.sleep(wait_s)
                                continue
                            break
                    if result is None:
                        errors += 1
                        reason = format_error_reason(last_exc or RuntimeError("unknown"))
                        meta_str = (
                            last_exc.last_meta.format_summary()
                            if isinstance(last_exc, LlmUnavailableError)
                            and last_exc.last_meta is not None
                            else "no_meta"
                        )
                        print(f"[{label} #{run_idx}] ERROR: {reason} | {meta_str}")
                        continue

                    state, reply, meta = result
                    if not printed_rate_limits and meta.rate_limit_headers:
                        _print_rate_limit_summary(meta.rate_limit_headers)
                        printed_rate_limits = True
                    used_opener = extract_opener(reply)
                    observed_openers.append(used_opener)
                    opener_history.append(used_opener)
                    if len(opener_history) > 6:
                        del opener_history[:-6]

                    checks = evaluate_reply(
                        reply,
                        max_words=max_words,
                        candidate_answer=answer,
                        expected_signals=SAMPLE_WEBHOOK_NODE.expected_signals,
                    )
                    model_checks.append(checks)
                    failed = [k for k, ok in checks.items() if not ok]
                    status = "PASS" if not failed else f"FAIL({','.join(failed)})"
                    print(
                        f"[{label} #{run_idx}] {state} | req_op={chosen_opener or '<none>'!r} | "
                        f"got_op={used_opener or '<none>'!r} | {meta.format_summary()} | "
                        f"{status} | {reply}"
                    )
        finally:
            await chain.aclose()

        rates = compute_pass_rates(model_checks, total_runs=total_runs)
        all_pass = sum(1 for c in model_checks if all(c.values()))
        completed = len(model_checks)
        headline_rate = round(all_pass / total_runs, 3) if total_runs else 0.0
        diversity_ok, max_share, opener_counts = check_opener_diversity(observed_openers)
        print(
            f"--- Pass rates for {entry.model} "
            f"(headline={all_pass}/{total_runs} = {headline_rate * 100:.1f}%, "
            f"completed={completed}/{total_runs}, errors={errors}) ---"
        )
        for name in CHECK_NAMES:
            print(f"  {name}: {rates[name] * 100:.1f}% (of {total_runs} total runs)")
        print(
            f"  opener_diversity: {'PASS' if diversity_ok else 'FAIL'} "
            f"(max_share={max_share * 100:.1f}% <= {MAX_OPENER_SHARE * 100:.1f}%, "
            f"counts={opener_counts})"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate live LLM reply quality.")
    parser.add_argument(
        "--delay-s",
        type=float,
        default=DEFAULT_DELAY_S,
        help="Seconds to pause between requests per model to avoid burst rate limits.",
    )
    parser.add_argument(
        "--retry-on-429",
        action="store_true",
        help="On HTTP 429, wait for Retry-After once before counting an error.",
    )
    parser.add_argument(
        "--model-index",
        type=int,
        default=None,
        help="Evaluate a single chain slot (0=primary Groq, 1=secondary Groq, 2=Gemini).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for live LLM reply quality evaluation."""
    args = _parse_args()
    asyncio.run(
        run_eval(
            delay_s=args.delay_s,
            retry_on_429=bool(args.retry_on_429),
            model_index=args.model_index,
        )
    )


if __name__ == "__main__":
    main()
