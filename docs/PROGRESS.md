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
| T2.4 | streaming TTS integration | done | |
| T2.4b | voice naturalness (opener-first speech, sentence chunks, Aura-2 shaping, prosody samples) | done | |
| T2.4c | Flux TTS engine behind common interface, Aura fallback | done | |
| T2.5 | client VAD + echo handling | done | |
| T2.5b | transcript accuracy (keyterms, normalization, local clip recorder, WER eval) | done | |
| T2.5c | apply best STT settings chosen from real-mic eval results | todo | |
| T2.5e | close opener-to-question audio gap (TTS pipelining) and caption polish | done | |
| T2.6 | pre-warm connections in the lobby (STT socket, TTS socket, LLM keepalive) | todo | |
| T2.7 | prompt-tuning follow-ups: normalize opener extraction ("Okay," equals "Okay."), add supportive_when_nonanswer check (non-answers should get a supportive clause and an EASIER question), print first_chunk_ms and reasoning tokens per run in llm_eval | todo | |
| T2.8 | pre-synthesized audio cache and backchannel clips | todo | |
| T3.1 | hardened repo fetch, file filter, and secret scan (in-memory RepoSnapshot) | done | |
| T3.2 | Tree-sitter AST and claim-to-code mapping | done | |
| T3.3a | builder LLM client, resume PII redaction, claim extraction, project matching, node planning | done | |
| T3.3b | question node generation, grounding validators, graph assembly, build orchestrator (Groq-first with pacing) | done | |
| T3.3c | core-flow coverage, headline claim synthesis, per-claim diversity, limit enforcement, allowed_identifiers, signals_low, visible drop reasons | done | |
| T3.3d | question quality pass: obvious seeds, templated probes, long identifiers in speech, route_chain identifier cap, second repair for high-value plans | todo | |
| T3.4 | lobby API: POST build job, GET status with progress stages, in-memory graph store with TTL, service-token auth | todo | |
| T3.5 | Docker sandbox for the clone step in deployment | todo | |
| T3.6 | pre-synthesized audio for seed questions and probes | todo | |
| T3.7 | investigate Gemini builder latency (`gemini-3.8-flash` took 13-15 s on tiny requests, `gemini-3.5-flash` timed out at 20 s; test flash-lite models and minimal thinking) | todo | |
| T4a | interview engine: deterministic Probe Controller over the Question Graph, prepared questions, no LLM in the live loop | done | |
| T4b | optional LLM-adapted follow-ups in a hybrid mode with strict validation and a prepared fallback | todo | |
| T4c | pre-synthesized audio cache for greeting, seeds, probes, transitions | todo | |
| T4d | session transcript export for the grader | todo | |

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
- 2026-12-21: T2.4 streaming Deepgram Aura TTS done (`DeepgramTtsSession`, `FlushBudget` guard at 16/60s, `to_speakable` vs `to_caption_text`, `audio_start`/`audio_end`, `barge_in` via `Clear`, `tts_smoke.py`, `tts_voice_samples.py`, 134 pytest tests; live `total_ms` `1297.0-1500.0 ms`, `tts_ms=328.0 ms`, warm TTS median `406.0 ms` / P90 `549.8 ms`). Updated T2.6 to include TTS socket; added T2.7 and T2.8 to backlog.
- 2026-12-21: T2.4b voice naturalness done (opener-first speech from blind-safe pool in parallel with LLM, `ClauseChunker` sentence mode default, Aura-2 formatting prompt rules, `TTS_SPEED`/`TTS_SAMPLE_RATE`/`LLM_CHUNK_MODE` config, `no_you_mentioned` eval check, `tts_prosody_samples.py` A/B incl. Flux `/v2/speak` listening samples, 147 pytest tests; live opener-first `total_ms=984.0 ms`, `first_question_audio_ms=1890.0 ms`, no-opener `total_ms=1453.0 ms`).
- 2026-12-21: T2.4c Flux TTS engine behind `TtsSession` Protocol with Aura fallback done (`tts_base.py`, `DeepgramFluxTtsSession` waiting on `SpeechMetadata`, `Interrupt`/`SpeechInterrupted` barge-in, startup engine/voice prefix validation, between-chunk fallback emitting `warning: tts_fallback`, `tts_smoke.py --engine/--voice` N=20, 158 pytest tests). N=20 warm benchmarks: Aura `328.0 ms` median / `347.0 ms` P90 (`0/20` no-audio); Flux `359.0 ms` median / `375.0 ms` P90 (`0/20` no-audio). Live Flux E2E: opener-first `total_ms=922.0 ms`, `first_question_audio_ms=2078.0 ms`; no-opener `total_ms=1453.0 ms`.
- 2026-12-21: T2.5 browser voice client done (`@ricky0123/vad-web` with Vite local `/vad/` asset plugin, localhost-only `GET /dev/ws-token` gated by `DEV_TOKEN_ENDPOINT=true`, `client/src/voice/` modules: `pcm`, `socket`, `capture`, `playback`, `bargein`, `metrics`, `DevVoicePage`, 15 vitest tests, 161 pytest tests). Ready for Mohak's live browser test.
- 2026-12-27: T2.5b transcript accuracy done (`stt_vocab.py` with ~80+ `BASE_TECH_TERMS` and 500-token/100-term budget cap, repeated `keyterm=` query params with `STT_KEYTERMS_ENABLED=true`, optional `STT_SMART_FORMAT=false`, allowlist-only `transcript_normalize.py` applied to client utterance & LLM input while keeping raw transcript for eval, `client/` NS/AGC/EC checkboxes + collapsible local WAV clip recorder for 12 reference sentences, `scripts/stt_eval.py` variants A–E, 183 pytest tests, 19 vitest tests). Added T2.5c to backlog. Synthetic harness check (4 clips x 5 variants on `nova-3`, `keyterms=95`, pipeline check only): A–D `15.2%` WER (`88.9%` hit), E `8.7%` WER (`88.9%` hit, `328.0 ms` mean `stt_ms`), `0` errors.
- 2026-12-27: T2.5e TTS pipelining and caption polish done (added `send_speak`/`recv_chunk` to `TtsSession` Protocol for both Aura `/v1/speak` and Flux `/v2/speak`, FIFO sender+receiver pipeline in `ws_handler.py` guarded by `tts_send_lock` across fallback+retry, `DEV_TIMING_DEBUG` per-chunk timing under `latency_question.debug` shown in `DevVoicePage`, `polish_question_caption` + prompt continuation rule, 194 pytest tests, 24 vitest tests). Live `stt_smoke.py` (opener `"Okay, so"`): `question.sent_to_tts=328.0 ms` (vs `opener.tts_done=1281.0 ms`), `question.tts_first_byte=1281.0 ms` (`0.0 ms` server gap), `total_ms=953.0 ms`, `first_question_audio_ms=1656.0 ms` (down from `2078-2515 ms`). No-opener run: `total_ms=1438.0 ms`.
- 2026-12-27: T3.1 hardened repo fetch, file filter, and secret scan done (`repo_url.py` shared with `resume_parser.py`, `repo_cloner.py` subprocess wrapper with safety flags + timeout tree-kill + 500 ms size watchdog + Windows read-only `.git` cleanup, `file_filter.py` never-open denylist + symlink/binary/minified/cap checks, `secret_scanner.py` HIGH-drop/LOW-redact without value leakage, `repo_snapshot.py` in-memory `RepoSnapshot`, `scripts/repo_probe.py`, 237 pytest tests). Real probes: `DBMS-Finance-Tracker` → `unsupported` (`exit=1`), `Facemesh` → `13` kept (`1218.0 ms`, `1 LOW`), `CONTENT-GENERATOR-V2` → `57` kept (`1375.0 ms`, `1 LOW`). Added T3.2–T3.5 to backlog.
- 2026-12-28: T3.2 Tree-sitter code index, capability detection, claim-to-code mapping, and cross-checks done (`tree-sitter==0.27.0`, JS/TS/TSX/Python wheels; `file_filter.py` extended for Python + docker/ci; `capabilities.py` 33 declarative rules; `code_index.py` symbols/routes/global middleware/imports/nested manifests/env var names only; `claim_mapping.py` deterministic weighted mapper + `crosscheck` with `not_detectable` protection; `scripts/code_index_probe.py`; 284 pytest tests). Live probes: `CONTENT-GENERATOR-V2` (`57` files indexed in `218.0 ms`, `101` symbols, `7` cap tags, `JWT`/`MongoDB`/`React` found, `Redis`/`Docker` missing); `Facemesh` (`13` files in `16.0 ms`, `16` symbols, `React` found, zero false claim matches).
- 2026-12-28: T3.3a builder LLM client, resume PII redaction, claim extraction, project matching, and node planning done (`app/builder/{llm,resume_text,claims,project_match,planning}.py`, `scripts/graph_probe.py`, `303` pytest tests). Live probe on Mohak's resume + `CONTENT-GENERATOR-V2`: `emails=1 phones=1 urls=1` redacted; primary Gemini `gemini-3.8-flash` returned `503` and cleanly failed over to Groq `openai/gpt-oss-120b` (`3266.0 ms`, `prompt=1134`, `completion=2389`); `4` projects, `15` claims, `32` skills (`2` ungrounded techs dropped); matched `AI Chat Content Generator` (`score=0.887`, `name=0.75,tech=1.00,readme=0.88`); planned `6` grounded nodes (`overview` + `generateWithOpenAICompatible`, `generateWithGroq`, `login`, `isAuthenticated`, `connectDB`). Split `T3.3b` for node generation/grounding/assembly.
- 2026-12-29: T3.3b question node generation, grounding validators, graph assembly, and Groq-first paced build orchestrator done (`app/builder/{schemas,node_prompts,node_validators,node_generation,graph}.py`, `scripts/graph_build.py`, `GroqTokenPacer` + `QuotaLowError` in `llm.py`, `325` pytest tests, `1` skipped). Live build (a) GitHub (`Mohak-2005/CONTENT-GENERATOR-V2`): `5` nodes (`overview`, `code-isauthenticated`, `code-handlefreesubscription`, `code-callback-cron-schedule-backend-s`, `discovery-error-handling-middleware`), `1` plan dropped (`p6`: `probe_edge_case_unknown_identifier`), `9` LLM calls (`prompt=8850`, `completion=5008`, `openai/gpt-oss-120b`), `total_s=129.0` (`llm_latency_ms=11281.0`, `pace_wait_ms=108790.0`), `remaining_daily_requests=90`, `1 LOW` secret warning (`FreeTrial.js:42`). Live build (b) resume-only (`--claims-json`): `6` nodes (`overview`, `claim-c9`, `claim-c4`, `claim-c2`, `claim-c8`, `claim-c7`), `0` dropped, `7` LLM calls (`prompt=5112`, `completion=2315`, `openai/gpt-oss-120b`), `total_s=61.3` (`llm_latency_ms=7391.0`, `pace_wait_ms=53735.0`), `remaining_daily_requests=83`. Both offline replays (`--drafts-json`) reproduced identical node sets in `0` LLM calls (`3.1 s` GitHub, `0.0 s` resume-only). Added `T3.6` and `T3.7` to backlog; updated `T3.4`.
- 2026-12-29: T3.3c core-flow coverage, headline claim synthesis, per-claim diversity, limit enforcement, `allowed_identifiers`, `signals_low`, and visible drop reasons done (`334` pytest tests, `1` skipped). Live GitHub build v3 (`CONTENT-GENERATOR-V2`, `claims-json` reused): `6/6` nodes (`overview`, `code-core-handler` `openAIController.js:352`, `code-generatewithopenaicompatible` `openAIController.js:61`, `code-checkapirequestlimit` `checkApiRequestLimit.js:4` w/ `signals_low=True`, `code-isauthenticated` `isAuthenticated.js:6`, `discovery-error-handling-middleware` `errormiddleware.js:1`); `2` dropped with offending names (`p2`: `['req.user', 'isAuthenticated', 'checkApiRequestLimit']`; `p7`: `['updateMany']`); `h1` (headline), `c8`, `c9` covered, `c10` (MVC) cleanly uncovered; `12` LLM calls (`openai/gpt-oss-120b`, `prompt=17973`, `completion=5324`), `total_s=186.3` (`llm_latency_ms=12843.0`, `pace_wait_ms=170158.0`), `remaining_daily_requests=55`. Replay (`--drafts-json`): identical `6/6` graph in `0` LLM calls (`7.7 s`).
- 2026-12-30: T4a deterministic interview engine done (`app/interview/{signal_match,intents,phrases,controller}.py`, `ws_handler.py` engine path gated by `INTERVIEW_GRAPH_PATH`, `decision_ms` latency mark, `scripts/interview_sim.py` + 5 demo scripts + `tests/fixtures/graph_sample.json`, `scripts/interview_audit.py` + `tests/fixtures/calibration_answers.json`, `build_session_keyterms()`, `INTERVIEW_TURN_LOG`, `client/src/InterviewPanel.tsx` + WS parsing, `399` pytest tests, `1` skipped, `31` vitest tests). Calibration: tune `5/6 (83.3%)`, hold-out `6/6 (100.0%)`, overall `11/12 (91.7%)`. Added `T3.3d`, `T4b`, `T4c`, `T4d` to backlog. Zero live LLM/STT/TTS calls.
