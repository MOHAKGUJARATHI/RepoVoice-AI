# PLAN: RepoVoice AI (condensed from Plan v4)

## Product
Student uploads a resume PDF. PyMuPDF finds GitHub links (page.get_links() + regex, profile links filtered). Lobby ("Interviewer is joining...") clones the repo (shallow, sandboxed), builds a Question Graph, pre-synthesizes audio. Student joins a meet-style call. AI interviewer asks grounded, adaptive questions. Async report at the end.
Two modes, one schema: github (Code-Verified) and resume_only (Claim-Based). Any clone failure -> resume_only automatically.

## Goals
1. Live-path voice-to-voice: median <= 2.0s, P90 <= 2.5s. Pre-baked turns reported separately.
2. In-depth questions: each cites real code or a specific resume claim. Follow-ups target missed signals.
3. Human-like language: max 2 short spoken sentences, contractions, no "Great answer!", one question per turn.

## Core principle
Hard thinking offline (lobby, strong model). Live path small and fast (small model picks and phrases).

## Architecture
Browser (React+Vite+TS) --REST/JWT--> Express+TS+MongoDB Atlas
Browser --direct WebSocket (binary PCM)--> FastAPI
FastAPI pre-call: scan resume -> clone -> Tree-sitter -> claim-to-code map -> strong-model graph -> pre-synth audio -> warm connections
FastAPI live: streaming STT -> signal pre-check -> Probe Controller (single LLM call `STATE|sentence`) -> first-clause split -> streaming TTS
FastAPI post: filler/WPM + rubric grader -> report JSON

## Stack (verify model IDs and free limits before use)
React 18, Vite, TS, Tailwind, @ricky0123/vad-web | Express, Mongoose | FastAPI, PyMuPDF, GitPython, Tree-sitter (JS/TS only) | Groq live LLM + Gemini Flash-Lite fallback | streaming STT with endpointing | streaming TTS (one primary, one fallback) | MongoDB Atlas M0

## Question Graph node
node_id, source_mode (github|resume_only), node_type (code|claim|cross_check), file_ref (null in resume_only), resume_claim, concept, seed_question, expected_signals[], common_wrong_answers[], probes{clarify[],edge_case[],trade_off[],scale[]}, audio_ids

## Probe Controller
Signal pre-check on partial transcripts -> suggested state (CLARIFY / EDGE_CASE / TRADE_OFF / SCALE_STRESS / PIVOT) -> one LLM call may override -> prepared audio plays instantly when possible. Depth cap 2-3 follow-ups per node. Cross-check nodes ("resume says Redis, repo has no Redis client") asked early.

## Latency techniques
Pre-synthesized audio, backchannel clips, speculative LLM start, provider endpointing + client VAD, persistent warmed connections, raw PCM, low-reasoning LLM, 20-35 word cap. India vs US hosting decided by a 50-turn measured test.

## Tasks
- T0.1 ai-service scaffold (FastAPI /health, pytest, ruff, pyright)
- T0.2 server scaffold (Express+TS, /health, lint, test)
- T0.3 client scaffold (Vite+React+TS+Tailwind, lint, test)
- T0.4 provider latency probe script (needs API keys)
- T1.1 resume link scanner (PyMuPDF, regex, profile filter, dedupe, tests on 5 sample PDFs)
- T1.2 Express auth + resume upload + project model
- T1.3 upload UI + RepoConfirmCard
- T2.x voice loop skeleton against a hardcoded graph (VAD, WebSocket, STT, LLM, TTS, 4 timestamps, echo handling)
- T3.x hardened clone, Tree-sitter, claim-to-code map, graph builder, cross-check, pre-synth, lobby
- T4.x signal pre-check, probe controller, backchannels, speculative start, failover, prompt rules
- T5.x grader, report UI, injection and secret tests, auth hardening, webcam recording + replay
- T6.x benchmarks, India vs US test, user study, viva prep

## Security and privacy summary
Static analysis only. Sandboxed shallow clone (--depth 1, size cap, timeout, no submodules/LFS/symlinks, hooks off, github.com allowlist). Secret scanner + redaction before any LLM call and in all sinks. Injection-safe prompts. Webcam local only. Consent screens. Retention + delete-my-data.