# DECISIONS

(Record any deviation from PLAN.md here: date, decision, reason.)

- 2026-12-18: Hosting and LLM failover chain (from T0.4 latency probe): India-hosted deployment is viable per T0.4 measurements (Groq 450.0 ms median, Deepgram TTS 358.5 ms median, Deepgram STT 383.2 ms median). Failover chain order is Groq model A -> second Groq model -> Gemini last resort because Gemini fallback (`gemini-3.5-flash-lite`) measured 1881.7 ms (~1.9 s) median TTFT.