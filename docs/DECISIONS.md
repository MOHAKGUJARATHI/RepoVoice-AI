# DECISIONS

(Record any deviation from PLAN.md here: date, decision, reason.)

- 2026-12-18: Hosting and LLM failover chain (from T0.4 latency probe): India-hosted deployment is viable per T0.4 measurements (Groq 450.0 ms median, Deepgram TTS 358.5 ms median, Deepgram STT 383.2 ms median). Failover chain order is Groq model A -> second Groq model -> Gemini last resort because Gemini fallback (`gemini-3.5-flash-lite`) measured 1881.7 ms (~1.9 s) median TTFT.
- 2026-12-18: Voice WebSocket audio contract and auth scheme (T2.1): Binary frames use raw PCM 16 kHz mono signed 16-bit little-endian (`s16le`) in 20–40 ms frames (max 64 KB binary frame, max 4 KB text frame, max 10 MB turn buffer). WebSocket auth uses query param `token` formatted as `<expiry_unix>.<hex HMAC-SHA256 of f"{session_id}.{expiry}" keyed by SERVICE_TOKEN>` verified in constant time alongside `Origin == CLIENT_ORIGIN`; Express will mint the same token format for browser clients later.