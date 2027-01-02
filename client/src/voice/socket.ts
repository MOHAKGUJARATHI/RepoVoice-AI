export type VoiceStatus = "listening" | "thinking" | "speaking";

export type TurnKind =
  "answer" | "nudge" | "apology" | "move_on" | "ack" | "repeat" | "confirm";

export interface LatencyPayload {
  type: "latency";
  stt_ms: number | null;
  decision_ms?: number | null;
  processing_ms?: number | null;
  base_ms?: number | null;
  llm_ms: number | null;
  llm_first_chunk_ms: number | null;
  tts_ms: number | null;
  opener_ms: number | null;
  first_question_audio_ms: number | null;
  total_ms: number | null;
  hold_ms?: number | null;
  grace_ms?: number | null;
  total_turn_ms?: number | null;
  fragments_count?: number | null;
  turn_gap_ms?: number | null;
  turn_kind?: TurnKind | null;
}

export interface InterviewStateMessage {
  type: "interview_state";
  node_index: number;
  node_total: number;
  node_id: string | null;
  phase: string;
  probe_state: string | null;
  probes_used: number;
  coverage: number;
  signals_hit: number;
  signals_total: number;
  time_left_s: number;
  reason: string;
  tone?: string | null;
  waiting_for?: "continuation" | "answer" | null;
  hold_ms?: number | null;
  total_turn_ms?: number | null;
  fragments_count?: number | null;
  completeness?: string | null;
  patience_stage?: string | null;
  regime?: "answer" | "no_answer" | null;
  silence_ms?: number | null;
  next_action_in_ms?: number | null;
  rollbacks?: number | null;
  base_ms?: number | null;
}

export interface InterviewEndMessage {
  type: "interview_end";
  turns: number;
  nodes_covered: number;
}

export interface ChunkTimingDebug {
  chunk_ready: number | null;
  sent_to_tts: number | null;
  tts_first_byte: number | null;
  tts_done: number | null;
}

export interface LatencyQuestionDebug {
  opener?: ChunkTimingDebug;
  question?: ChunkTimingDebug;
  counters?: Record<string, number>;
}

export type ServerMessage =
  | { type: "status"; state: VoiceStatus }
  | { type: "transcript"; text: string; final: boolean }
  | { type: "utterance"; text: string }
  | { type: "reply_chunk"; text: string; state: string; kind?: "opener" }
  | { type: "reply_done"; model: string }
  | LatencyPayload
  | {
      type: "latency_question";
      first_question_audio_ms: number | null;
      debug?: LatencyQuestionDebug;
    }
  | {
      type: "audio_start";
      encoding: string;
      sample_rate: number;
      channels: number;
    }
  | { type: "audio_end" }
  | InterviewStateMessage
  | InterviewEndMessage
  | { type: "error"; code: string }
  | { type: "warning"; code: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asNullableNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

const VALID_TURN_KINDS: ReadonlySet<string> = new Set([
  "answer",
  "nudge",
  "apology",
  "move_on",
  "ack",
  "repeat",
  "confirm",
]);

function asNullableTurnKind(value: unknown): TurnKind | null {
  return typeof value === "string" && VALID_TURN_KINDS.has(value)
    ? (value as TurnKind)
    : null;
}

/**
 * Safely parse a raw WebSocket JSON frame into a typed ServerMessage union.
 * Returns null for malformed JSON, unknown types, or invalid shapes.
 */
export function parseServerMessage(raw: string): ServerMessage | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!isRecord(parsed) || typeof parsed["type"] !== "string") {
    return null;
  }

  switch (parsed["type"]) {
    case "status": {
      const state = parsed["state"];
      if (
        state === "listening" ||
        state === "thinking" ||
        state === "speaking"
      ) {
        return { type: "status", state };
      }
      return null;
    }
    case "transcript": {
      if (
        typeof parsed["text"] === "string" &&
        typeof parsed["final"] === "boolean"
      ) {
        return {
          type: "transcript",
          text: parsed["text"],
          final: parsed["final"],
        };
      }
      return null;
    }
    case "utterance": {
      if (typeof parsed["text"] === "string") {
        return { type: "utterance", text: parsed["text"] };
      }
      return null;
    }
    case "reply_chunk": {
      if (
        typeof parsed["text"] === "string" &&
        typeof parsed["state"] === "string"
      ) {
        if (parsed["kind"] === "opener") {
          return {
            type: "reply_chunk",
            text: parsed["text"],
            state: parsed["state"],
            kind: "opener",
          };
        }
        return {
          type: "reply_chunk",
          text: parsed["text"],
          state: parsed["state"],
        };
      }
      return null;
    }
    case "reply_done": {
      if (typeof parsed["model"] === "string") {
        return { type: "reply_done", model: parsed["model"] };
      }
      return null;
    }
    case "latency": {
      return {
        type: "latency",
        stt_ms: asNullableNumber(parsed["stt_ms"]),
        decision_ms: asNullableNumber(parsed["decision_ms"]),
        processing_ms: asNullableNumber(parsed["processing_ms"]),
        base_ms: asNullableNumber(parsed["base_ms"]),
        llm_ms: asNullableNumber(parsed["llm_ms"]),
        llm_first_chunk_ms: asNullableNumber(parsed["llm_first_chunk_ms"]),
        tts_ms: asNullableNumber(parsed["tts_ms"]),
        opener_ms: asNullableNumber(parsed["opener_ms"]),
        first_question_audio_ms: asNullableNumber(
          parsed["first_question_audio_ms"],
        ),
        total_ms: asNullableNumber(parsed["total_ms"]),
        hold_ms: asNullableNumber(parsed["hold_ms"]),
        grace_ms: asNullableNumber(parsed["grace_ms"]),
        total_turn_ms: asNullableNumber(parsed["total_turn_ms"]),
        fragments_count: asNullableNumber(parsed["fragments_count"]),
        turn_gap_ms: asNullableNumber(parsed["turn_gap_ms"]),
        turn_kind: asNullableTurnKind(parsed["turn_kind"]),
      };
    }
    case "latency_question": {
      const rawDebug = parsed["debug"];
      if (isRecord(rawDebug)) {
        const parseChunkTiming = (
          val: unknown,
        ): ChunkTimingDebug | undefined => {
          if (!isRecord(val)) {
            return undefined;
          }
          return {
            chunk_ready: asNullableNumber(val["chunk_ready"]),
            sent_to_tts: asNullableNumber(val["sent_to_tts"]),
            tts_first_byte: asNullableNumber(val["tts_first_byte"]),
            tts_done: asNullableNumber(val["tts_done"]),
          };
        };
        const debug: LatencyQuestionDebug = {};
        const openerDebug = parseChunkTiming(rawDebug["opener"]);
        const questionDebug = parseChunkTiming(rawDebug["question"]);
        const rawCounters = rawDebug["counters"];
        if (openerDebug !== undefined) {
          debug.opener = openerDebug;
        }
        if (questionDebug !== undefined) {
          debug.question = questionDebug;
        }
        if (isRecord(rawCounters)) {
          const counters: Record<string, number> = {};
          for (const [k, v] of Object.entries(rawCounters)) {
            if (typeof v === "number" && Number.isFinite(v)) {
              counters[k] = v;
            }
          }
          debug.counters = counters;
        }
        return {
          type: "latency_question",
          first_question_audio_ms: asNullableNumber(
            parsed["first_question_audio_ms"],
          ),
          debug,
        };
      }
      return {
        type: "latency_question",
        first_question_audio_ms: asNullableNumber(
          parsed["first_question_audio_ms"],
        ),
      };
    }
    case "audio_start": {
      if (
        typeof parsed["encoding"] === "string" &&
        typeof parsed["sample_rate"] === "number" &&
        typeof parsed["channels"] === "number"
      ) {
        return {
          type: "audio_start",
          encoding: parsed["encoding"],
          sample_rate: parsed["sample_rate"],
          channels: parsed["channels"],
        };
      }
      return null;
    }
    case "audio_end":
      return { type: "audio_end" };
    case "interview_state": {
      const nodeIndex = asNullableNumber(parsed["node_index"]);
      const nodeTotal = asNullableNumber(parsed["node_total"]);
      const probesUsed = asNullableNumber(parsed["probes_used"]);
      const coverage = asNullableNumber(parsed["coverage"]);
      const signalsHit = asNullableNumber(parsed["signals_hit"]);
      const signalsTotal = asNullableNumber(parsed["signals_total"]);
      const timeLeftS = asNullableNumber(parsed["time_left_s"]);
      const nodeId =
        parsed["node_id"] === null || typeof parsed["node_id"] === "string"
          ? parsed["node_id"]
          : null;
      const probeState =
        parsed["probe_state"] === null ||
        typeof parsed["probe_state"] === "string"
          ? parsed["probe_state"]
          : null;
      if (
        nodeIndex !== null &&
        nodeTotal !== null &&
        typeof parsed["phase"] === "string" &&
        probesUsed !== null &&
        coverage !== null &&
        signalsHit !== null &&
        signalsTotal !== null &&
        timeLeftS !== null &&
        typeof parsed["reason"] === "string"
      ) {
        const rawWaiting = parsed["waiting_for"];
        const waitingFor: "continuation" | "answer" | null =
          rawWaiting === "continuation" || rawWaiting === "answer"
            ? rawWaiting
            : null;
        const completeness =
          typeof parsed["completeness"] === "string"
            ? parsed["completeness"]
            : null;
        const tone = typeof parsed["tone"] === "string" ? parsed["tone"] : null;
        const patienceStage =
          typeof parsed["patience_stage"] === "string"
            ? parsed["patience_stage"]
            : null;
        const rawRegime = parsed["regime"];
        const regime: "answer" | "no_answer" | null =
          rawRegime === "answer" || rawRegime === "no_answer"
            ? rawRegime
            : null;
        return {
          type: "interview_state",
          node_index: nodeIndex,
          node_total: nodeTotal,
          node_id: nodeId,
          phase: parsed["phase"],
          probe_state: probeState,
          probes_used: probesUsed,
          coverage,
          signals_hit: signalsHit,
          signals_total: signalsTotal,
          time_left_s: timeLeftS,
          reason: parsed["reason"],
          tone,
          waiting_for: waitingFor,
          hold_ms: asNullableNumber(parsed["hold_ms"]),
          total_turn_ms: asNullableNumber(parsed["total_turn_ms"]),
          fragments_count: asNullableNumber(parsed["fragments_count"]),
          completeness,
          patience_stage: patienceStage,
          regime,
          silence_ms: asNullableNumber(parsed["silence_ms"]),
          next_action_in_ms: asNullableNumber(parsed["next_action_in_ms"]),
          rollbacks: asNullableNumber(parsed["rollbacks"]),
          base_ms: asNullableNumber(parsed["base_ms"]),
        };
      }
      return null;
    }
    case "interview_end": {
      const turns = asNullableNumber(parsed["turns"]);
      const nodesCovered = asNullableNumber(parsed["nodes_covered"]);
      if (turns !== null && nodesCovered !== null) {
        return {
          type: "interview_end",
          turns,
          nodes_covered: nodesCovered,
        };
      }
      return null;
    }
    case "error": {
      if (typeof parsed["code"] === "string") {
        return { type: "error", code: parsed["code"] };
      }
      return null;
    }
    case "warning": {
      if (typeof parsed["code"] === "string") {
        return { type: "warning", code: parsed["code"] };
      }
      return null;
    }
    default:
      return null;
  }
}

export interface WebSocketLike {
  binaryType: BinaryType;
  readonly readyState: number;
  onopen: ((ev: Event) => void) | null;
  onmessage: ((ev: MessageEvent) => void) | null;
  onerror: ((ev: Event) => void) | null;
  onclose: ((ev: CloseEvent) => void) | null;
  send(data: string | ArrayBufferLike | ArrayBufferView): void;
  close(code?: number, reason?: string): void;
}

export interface VoiceSocketOptions {
  apiBaseUrl: string;
  wsBaseUrl: string;
  sessionId: string;
  onOpen?: () => void;
  onMessage: (message: ServerMessage) => void;
  onAudio: (pcm: Uint8Array) => void;
  onClose?: (code: number, reason: string) => void;
  onError?: (reason: string) => void;
  fetchFn?: typeof fetch;
  wsFactory?: (url: string) => WebSocketLike;
}

const WS_OPEN = 1;

/**
 * Direct WebSocket client for FastAPI /ws/interview/{session_id}.
 * Fetches a fresh single-use token from GET /dev/ws-token for every connect.
 * Does not auto-reconnect and never logs tokens, transcripts, or audio.
 */
export class VoiceSocketClient {
  private readonly options: VoiceSocketOptions;
  private readonly fetchFn: typeof fetch;
  private readonly wsFactory: (url: string) => WebSocketLike;
  private ws: WebSocketLike | null = null;
  private manuallyClosed = false;

  constructor(options: VoiceSocketOptions) {
    this.options = options;
    this.fetchFn = options.fetchFn ?? ((input, init) => fetch(input, init));
    this.wsFactory = options.wsFactory ?? ((url) => new WebSocket(url));
  }

  async connect(): Promise<void> {
    this.manuallyClosed = false;
    const baseApi = this.options.apiBaseUrl.replace(/\/+$/, "");
    const baseWs = this.options.wsBaseUrl.replace(/\/+$/, "");
    const sessionId = encodeURIComponent(this.options.sessionId);

    const tokenResp = await this.fetchFn(
      `${baseApi}/dev/ws-token?session_id=${sessionId}`,
      {
        method: "GET",
      },
    );
    if (!tokenResp.ok) {
      throw new Error(
        `Failed to fetch dev WS token (HTTP ${tokenResp.status})`,
      );
    }
    const tokenJson: unknown = await tokenResp.json();
    if (
      !isRecord(tokenJson) ||
      typeof tokenJson["token"] !== "string" ||
      !tokenJson["token"]
    ) {
      throw new Error("Invalid token response from /dev/ws-token");
    }

    const encodedToken = encodeURIComponent(tokenJson["token"]);
    const wsUrl = `${baseWs}/ws/interview/${sessionId}?token=${encodedToken}`;
    const ws = this.wsFactory(wsUrl);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      this.sendJson({ type: "start" });
      this.options.onOpen?.();
    };

    ws.onmessage = (ev: MessageEvent) => {
      if (typeof ev.data === "string") {
        const msg = parseServerMessage(ev.data);
        if (msg !== null) {
          this.options.onMessage(msg);
        }
        return;
      }
      if (ev.data instanceof ArrayBuffer) {
        this.options.onAudio(new Uint8Array(ev.data));
        return;
      }
      if (ArrayBuffer.isView(ev.data)) {
        this.options.onAudio(
          new Uint8Array(
            ev.data.buffer,
            ev.data.byteOffset,
            ev.data.byteLength,
          ),
        );
      }
    };

    ws.onerror = () => {
      this.options.onError?.("WebSocket connection error.");
    };

    ws.onclose = (ev: CloseEvent) => {
      this.ws = null;
      if (!this.manuallyClosed) {
        this.options.onClose?.(ev.code, ev.reason);
      }
    };
  }

  private sendJson(payload: Record<string, string>): void {
    if (this.ws !== null && this.ws.readyState === WS_OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  sendAudio(pcmFrame: Uint8Array): void {
    if (this.ws !== null && this.ws.readyState === WS_OPEN) {
      const copy = new Uint8Array(pcmFrame.byteLength);
      copy.set(pcmFrame);
      this.ws.send(copy.buffer);
    }
  }

  sendEndOfSpeech(): void {
    this.sendJson({ type: "end_of_speech" });
  }

  sendSpeechStart(): void {
    this.sendJson({ type: "speech_start" });
  }

  sendPlaybackEnded(): void {
    this.sendJson({ type: "playback_ended" });
  }

  sendBargeIn(): void {
    this.sendJson({ type: "barge_in" });
  }

  sendEnd(): void {
    this.sendJson({ type: "end" });
  }

  close(): void {
    this.manuallyClosed = true;
    const active = this.ws;
    this.ws = null;
    if (active !== null) {
      if (active.readyState === WS_OPEN) {
        active.send(JSON.stringify({ type: "end" }));
      }
      active.close(1000, "client stop");
    }
  }
}
