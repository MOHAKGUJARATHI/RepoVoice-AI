import { describe, expect, it, vi } from "vitest";

import {
  VoiceSocketClient,
  parseServerMessage,
  type WebSocketLike,
} from "./socket";

class FakeWebSocket implements WebSocketLike {
  binaryType: BinaryType = "blob";
  readyState = 1;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  sent: Array<string | ArrayBufferLike | ArrayBufferView> = [];
  closed = false;

  send(data: string | ArrayBufferLike | ArrayBufferView): void {
    this.sent.push(data);
  }

  close(): void {
    this.closed = true;
    this.readyState = 3;
  }
}

describe("parseServerMessage", () => {
  it("parses every supported server message type", () => {
    expect(
      parseServerMessage(
        JSON.stringify({ type: "status", state: "listening" }),
      ),
    ).toEqual({
      type: "status",
      state: "listening",
    });
    expect(
      parseServerMessage(
        JSON.stringify({ type: "transcript", text: "hi", final: false }),
      ),
    ).toEqual({ type: "transcript", text: "hi", final: false });
    expect(
      parseServerMessage(JSON.stringify({ type: "utterance", text: "hello" })),
    ).toEqual({
      type: "utterance",
      text: "hello",
    });
    expect(
      parseServerMessage(
        JSON.stringify({
          type: "reply_chunk",
          text: "Okay.",
          state: "CLARIFY",
          kind: "opener",
        }),
      ),
    ).toEqual({
      type: "reply_chunk",
      text: "Okay.",
      state: "CLARIFY",
      kind: "opener",
    });
    expect(
      parseServerMessage(
        JSON.stringify({ type: "reply_done", model: "openai/gpt-oss-20b" }),
      ),
    ).toEqual({ type: "reply_done", model: "openai/gpt-oss-20b" });
    expect(
      parseServerMessage(
        JSON.stringify({
          type: "latency",
          stt_ms: 300,
          llm_ms: 500,
          llm_first_chunk_ms: 550,
          tts_ms: 320,
          opener_ms: 600,
          first_question_audio_ms: null,
          total_ms: 900,
        }),
      ),
    ).toEqual({
      type: "latency",
      stt_ms: 300,
      decision_ms: null,
      processing_ms: null,
      llm_ms: 500,
      llm_first_chunk_ms: 550,
      tts_ms: 320,
      opener_ms: 600,
      first_question_audio_ms: null,
      total_ms: 900,
      hold_ms: null,
      grace_ms: null,
      total_turn_ms: null,
      fragments_count: null,
      base_ms: null,
      turn_gap_ms: null,
      turn_kind: null,
    });
    expect(
      parseServerMessage(
        JSON.stringify({
          type: "latency_question",
          first_question_audio_ms: 1800,
        }),
      ),
    ).toEqual({ type: "latency_question", first_question_audio_ms: 1800 });
    expect(
      parseServerMessage(
        JSON.stringify({
          type: "audio_start",
          encoding: "linear16",
          sample_rate: 16000,
          channels: 1,
        }),
      ),
    ).toEqual({
      type: "audio_start",
      encoding: "linear16",
      sample_rate: 16000,
      channels: 1,
    });
    expect(parseServerMessage(JSON.stringify({ type: "audio_end" }))).toEqual({
      type: "audio_end",
    });
    expect(
      parseServerMessage(
        JSON.stringify({ type: "error", code: "tts_unavailable" }),
      ),
    ).toEqual({
      type: "error",
      code: "tts_unavailable",
    });
    expect(
      parseServerMessage(
        JSON.stringify({ type: "warning", code: "tts_fallback" }),
      ),
    ).toEqual({
      type: "warning",
      code: "tts_fallback",
    });
  });

  it("safely ignores garbage, unknown types, and invalid shapes", () => {
    expect(parseServerMessage("not json")).toBeNull();
    expect(parseServerMessage("{}")).toBeNull();
    expect(
      parseServerMessage(JSON.stringify({ type: "unknown_event" })),
    ).toBeNull();
    expect(
      parseServerMessage(JSON.stringify({ type: "status", state: "bogus" })),
    ).toBeNull();
    expect(
      parseServerMessage(JSON.stringify({ type: "transcript", text: 123 })),
    ).toBeNull();
  });

  it("parses latency_question with optional debug timing object", () => {
    expect(
      parseServerMessage(
        JSON.stringify({
          type: "latency_question",
          first_question_audio_ms: 1420.5,
        }),
      ),
    ).toEqual({
      type: "latency_question",
      first_question_audio_ms: 1420.5,
    });

    expect(
      parseServerMessage(
        JSON.stringify({
          type: "latency_question",
          first_question_audio_ms: 1280.0,
          debug: {
            opener: {
              chunk_ready: 1.0,
              sent_to_tts: 2.0,
              tts_first_byte: 310.0,
              tts_done: 780.0,
            },
            question: {
              chunk_ready: 420.0,
              sent_to_tts: 421.0,
              tts_first_byte: 800.0,
              tts_done: null,
            },
          },
        }),
      ),
    ).toEqual({
      type: "latency_question",
      first_question_audio_ms: 1280.0,
      debug: {
        opener: {
          chunk_ready: 1.0,
          sent_to_tts: 2.0,
          tts_first_byte: 310.0,
          tts_done: 780.0,
        },
        question: {
          chunk_ready: 420.0,
          sent_to_tts: 421.0,
          tts_first_byte: 800.0,
          tts_done: null,
        },
      },
    });
  });

  it("parses interview_state, interview_end, and decision_ms in latency", () => {
    expect(
      parseServerMessage(
        JSON.stringify({
          type: "latency",
          stt_ms: 300,
          decision_ms: 1.5,
          llm_ms: null,
          llm_first_chunk_ms: null,
          tts_ms: 320,
          opener_ms: 321,
          first_question_audio_ms: 900,
          total_ms: 621,
        }),
      ),
    ).toEqual({
      type: "latency",
      stt_ms: 300,
      decision_ms: 1.5,
      processing_ms: null,
      llm_ms: null,
      llm_first_chunk_ms: null,
      tts_ms: 320,
      opener_ms: 321,
      first_question_audio_ms: 900,
      total_ms: 621,
      hold_ms: null,
      grace_ms: null,
      total_turn_ms: null,
      fragments_count: null,
      base_ms: null,
      turn_gap_ms: null,
      turn_kind: null,
    });

    expect(
      parseServerMessage(
        JSON.stringify({
          type: "interview_state",
          node_index: 2,
          node_total: 4,
          node_id: "code-auth",
          phase: "asking",
          probe_state: "edge_case",
          probes_used: 1,
          coverage: 0.67,
          signals_hit: 2,
          signals_total: 3,
          time_left_s: 425.2,
          reason: "partial_probe",
          tone: "neutral",
          waiting_for: "continuation",
          hold_ms: 1450,
          total_turn_ms: 8650,
          fragments_count: 2,
          completeness: "answer",
          patience_stage: "none",
          regime: "answer",
          silence_ms: 2000,
          next_action_in_ms: 1500,
          rollbacks: 1,
          base_ms: 2600,
        }),
      ),
    ).toEqual({
      type: "interview_state",
      node_index: 2,
      node_total: 4,
      node_id: "code-auth",
      phase: "asking",
      probe_state: "edge_case",
      probes_used: 1,
      coverage: 0.67,
      signals_hit: 2,
      signals_total: 3,
      time_left_s: 425.2,
      reason: "partial_probe",
      tone: "neutral",
      waiting_for: "continuation",
      hold_ms: 1450,
      total_turn_ms: 8650,
      fragments_count: 2,
      completeness: "answer",
      patience_stage: "none",
      regime: "answer",
      silence_ms: 2000,
      next_action_in_ms: 1500,
      rollbacks: 1,
      base_ms: 2600,
    });

    expect(
      parseServerMessage(
        JSON.stringify({
          type: "interview_end",
          turns: 5,
          nodes_covered: 3,
        }),
      ),
    ).toEqual({
      type: "interview_end",
      turns: 5,
      nodes_covered: 3,
    });
  });
});

describe("VoiceSocketClient", () => {
  it("fetches a fresh token per connection and handles messages, audio, and close", async () => {
    let tokenSeq = 0;
    const fetchMock = vi.fn<typeof fetch>(() => {
      tokenSeq += 1;
      return Promise.resolve(
        new Response(JSON.stringify({ token: `tok-${tokenSeq}` }), {
          status: 200,
        }),
      );
    });
    const sockets: Array<{ url: string; ws: FakeWebSocket }> = [];
    const onMessage = vi.fn();
    const onAudio = vi.fn();
    const onClose = vi.fn();

    const client = new VoiceSocketClient({
      apiBaseUrl: "http://127.0.0.1:8000",
      wsBaseUrl: "ws://127.0.0.1:8000",
      sessionId: "sess-1",
      onMessage,
      onAudio,
      onClose,
      fetchFn: fetchMock,
      wsFactory: (url) => {
        const ws = new FakeWebSocket();
        sockets.push({ url, ws });
        return ws;
      },
    });

    await client.connect();
    expect(sockets[0]?.url).toBe(
      "ws://127.0.0.1:8000/ws/interview/sess-1?token=tok-1",
    );
    sockets[0]?.ws.onopen?.(new Event("open"));
    expect(sockets[0]?.ws.sent[0]).toBe(JSON.stringify({ type: "start" }));

    client.sendAudio(new Uint8Array([1, 2, 3, 4]));
    client.sendSpeechStart();
    client.sendPlaybackEnded();
    client.sendEndOfSpeech();
    client.sendBargeIn();
    expect(sockets[0]?.ws.sent[2]).toBe(
      JSON.stringify({ type: "speech_start" }),
    );
    expect(sockets[0]?.ws.sent[3]).toBe(
      JSON.stringify({ type: "playback_ended" }),
    );
    expect(sockets[0]?.ws.sent[4]).toBe(
      JSON.stringify({ type: "end_of_speech" }),
    );
    expect(sockets[0]?.ws.sent[5]).toBe(JSON.stringify({ type: "barge_in" }));

    sockets[0]?.ws.onmessage?.({
      data: JSON.stringify({ type: "status", state: "speaking" }),
    } as MessageEvent);
    expect(onMessage).toHaveBeenCalledWith({
      type: "status",
      state: "speaking",
    });

    const pcm = new Uint8Array([9, 8, 7, 6]);
    sockets[0]?.ws.onmessage?.({ data: pcm.buffer } as MessageEvent);
    expect(onAudio).toHaveBeenCalledTimes(1);

    // Server close triggers onClose with no auto-reconnect.
    sockets[0]?.ws.onclose?.(new Event("close") as CloseEvent);
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(sockets).toHaveLength(1);

    // Connecting again fetches a brand new single-use token.
    await client.connect();
    expect(sockets[1]?.url).toBe(
      "ws://127.0.0.1:8000/ws/interview/sess-1?token=tok-2",
    );
    client.close();
    expect(sockets[1]?.ws.closed).toBe(true);
  });
});
