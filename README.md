# RepoVoice-AI

A resume-first, context-aware voice mock interviewer built for college students and freshers. Upload a single resume PDF—RepoVoice-AI automatically extracts embedded GitHub repository links (`PyMuPDF`), builds a **Tree-sitter AST** or **claim-based Resume-Only Question Graph**, and runs adaptive voice rounds driven by a **5-state Probe Controller** targeting **≤ 2.0s voice-to-voice latency**.

---

## Key Features

- **Zero-Friction Resume Scanning (`PyMuPDF`):** Extracts both clickable PDF link annotations (`page.get_links()`) and plain-text GitHub URLs while filtering out bare profile links, LinkedIn URLs, and duplicates.
- **Dual-Mode Question Graph:**
  - **Code-Verified Mode (`github`):** Shallow-clones selected public repos into a temporary sandbox, parses code statically with **Tree-sitter AST**, and builds grounded questions tied to exact `file_ref` paths and snippets.
  - **Resume-Only Fallback (`resume_only`):** Automatically falls back to deep, claim-based probing from project descriptions and stated tech stacks when no repo link exists, the user skips sharing code, or cloning hits a private repo/404.
- **5-State Adaptive Probe Controller:** Replaces generic textbook prompts with dynamic turn-by-turn questioning (`CLARIFY`, `EDGE_CASE`, `TRADE_OFF`, `SCALE_STRESS`, `PIVOT`), depth caps (2–3 follow-ups per node), and coverage tracking.
- **≤ 2.0s Live Voice Pipeline:** Direct React-to-FastAPI WebSocket with browser **Silero VAD** (~400–500ms endpointing), overlapped streaming STT, speculative context lookup during speech, pre-warmed HTTP clients, and first-clause streaming TTS.
- **Resilient LLM Routing:** Fast live turns via **Groq** with automatic HTTP `429` failover to **Gemini Flash-Lite**, while async post-session rubric grading runs off the live voice loop.
- **Timestamped Coaching Report:** Tracks speaking pace (WPM), filler words, per-turn latency (`speech_ended_at` → `tts_first_byte_at`), node coverage, and honest **Code-Verified** vs. **Claim-Based** feedback tags.

---

## Architecture

```text
BROWSER (React + Vite + TypeScript)
  ├── REST (JWT) ────────────────────────────► EXPRESS + TS + MONGODB ATLAS
  │     Auth, Resume PDF upload, Confirm         Users, Projects (source_mode),
  │     detected repos / Skip to Resume-Only     Cached Question Graphs, Reports
  │
  ├── Silero VAD (~400–500ms endpointing)             ▲
  ├── Direct WebSocket (streaming audio)              │ POST final transcript,
  ▼                                                   │ scores & latency logs
PYTHON AI SERVICE (FastAPI) ──────────────────────────┘
  ├── Pre-Call Ingestion: PyMuPDF link scan + Tree-sitter AST / Resume claims
  ├── Live Voice Loop (≤ 2.0s): STT → Probe Controller → LLM Router → Streaming TTS
  └── Post-Session Grader (async): WPM/filler analysis + deeper rubric JSON
