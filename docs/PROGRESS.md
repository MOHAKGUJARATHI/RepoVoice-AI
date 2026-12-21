# PROGRESS

| Task | Description | Status | PR |
| --- | --- | --- | --- |
| T0.1 | ai-service scaffold | done | |
| T0.2 | server scaffold | done | |
| T0.3 | client scaffold | done | |
| T0.4 | provider latency probe | done | |
| T1.1 | resume link scanner | done | |
| T1.2 | Express auth + upload | todo | |
| T1.3 | upload UI + RepoConfirmCard | todo | |
| T2.1 | voice WS skeleton | done | |
| T2.2 | streaming STT integration | done | |
| T2.3 | hardcoded graph + live LLM turn | done | |
| T2.4 | streaming TTS integration | todo | |
| T2.5 | client VAD + echo handling | todo | |
| T2.6 | pre-warm connections in the lobby (STT socket, LLM keepalive) | todo | |

## Log
- 2026-12-18: T0.1 ai-service scaffold done (FastAPI /health, pydantic-settings config, ruff, pyright strict, pytest).
- 2026-12-18: T0.2 server scaffold done (Express+TS ESM, zod config, helmet/cors, supertest /health, eslint/prettier, vitest).
- 2026-12-18: T0.3 client scaffold done (Vite+React 18+TS strict+Tailwind v4, eslint/prettier, vitest+testing-library).
- 2026-12-18: T0.4 provider latency probe done (N=10 runs each, India local run):

| provider | stage | cold ms | median ms | P90 ms | connect ms | setting |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| groq | live_llm_ttft | 519.5 | 450.0 | 638.9 | 292.9 | model=openai/gpt-oss-20b, reasoning_effort=low |
| gemini | fallback_llm_ttft | 2456.9 | 1881.7 | 4067.6 | 283.8 | model=gemini-3.5-flash-lite, thinkingLevel=MINIMAL |
| deepgram | tts_ttfb | 616.6 | 358.5 | 369.6 | 650.0 | encoding=linear16, sample_rate=16000, container=none |
| deepgram | stt_final | 315.1 | 383.2 | 434.3 | 1407.8 | encoding=linear16, sample_rate=16000, channels=1, chunk=20ms |
- 2026-12-18: T1.1 resume link scanner done (PyMuPDF annotation+text scanner, strict host/profile/reserved filtering, X-Service-Token /scan-resume, 20 pytest tests).
- 2026-12-18: T2.1 voice WS skeleton done (/ws/interview/{session_id}, HMAC WS auth, Origin check, TurnTimer, PCM loopback, ws_smoke.py, 42 pytest tests).
- 2026-12-19: T2.2 streaming Deepgram STT done (DeepgramSttSession, UtteranceAssembler, signed stt_ms, ws_handler injection, stt_smoke.py, 54 pytest tests).
- 2026-12-19: T2.3 streaming LLM reply done (shared Groq/Gemini providers, LlmChain failover+cooldown, ReplyParser, ClauseChunker, prompts with untrusted delimiters, ws_handler wiring, llm_smoke.py, 88 pytest tests; live stt_ms=313.0ms, llm_ms=547.0ms).
- 2026-12-19: Added T2.6 (pre-warm STT socket and LLM keepalive in lobby) to backlog after observing first-run `stt_ms` outlier of `1344 ms` vs `390-406 ms` warm.