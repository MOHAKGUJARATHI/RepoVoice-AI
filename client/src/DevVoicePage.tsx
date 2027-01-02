import { useEffect, useRef, useState } from "react";

import {
  TestClipRecorder,
  type StartClipRecorderFn,
  type TriggerDownloadFn,
} from "./TestClipRecorder";
import {
  AUDIO_MODE_SETTINGS,
  getBargeInMsForMode,
  resolveAudioMode,
} from "./voice/audioMode";
import {
  DEFAULT_REDEMPTION_MS,
  VoiceCapture,
  type VoiceCaptureOptions,
} from "./voice/capture";
import {
  MetricsHistory,
  computeClientTotalMs,
  computeGapMs,
  type MetricsSummary,
  type TurnMetrics,
} from "./voice/metrics";
import {
  DEFAULT_PLAYBACK_SAMPLE_RATE,
  DEFAULT_START_BUFFER_MS,
  nextAdaptiveStartBufferMs,
  PcmPlayer,
  type PcmPlayerOptions,
} from "./voice/playback";
import { encodePcm16MonoWav, mergeByteChunks } from "./voice/wav";
import {
  VoiceDiagnosticsPanel,
  type DiagnosticEvent,
  type TurnDiagnostics,
  type WsCloseInfo,
} from "./VoiceDiagnosticsPanel";
import { InterviewPanel, type InterviewSummaryRow } from "./InterviewPanel";
import {
  VoiceSocketClient,
  type InterviewEndMessage,
  type InterviewStateMessage,
  type LatencyPayload,
  type LatencyQuestionDebug,
  type ServerMessage,
  type VoiceSocketOptions,
} from "./voice/socket";

export type UiStatus =
  | "disconnected"
  | "connecting"
  | "listening"
  | "thinking"
  | "speaking"
  | "error";

export interface SocketLike {
  connect(): Promise<void>;
  sendAudio(frame: Uint8Array): void;
  sendSpeechStart?(): void;
  sendPlaybackEnded?(): void;
  sendEndOfSpeech(): void;
  sendBargeIn(): void;
  sendEnd?(): void;
  close(): void;
}

export interface CaptureLike {
  start(): Promise<void>;
  setRedemptionMs(ms: number): void;
  stop(): Promise<void>;
}

export interface PlayerLike {
  unlock(): Promise<void>;
  configure(sampleRate: number, startBufferMs?: number): void;
  setStartBufferMs(ms: number): void;
  enqueue(bytes: Uint8Array): void;
  stop(): void;
  isPlaying(): boolean;
  getFirstPlaybackStartMs(): number | null;
  getPostGapPlaybackStartMs(): number | null;
  getLastGapPrevEndMs(): number | null;
  getUnderrunCount?(): number;
  playedSeconds?(): number;
  resetTurn(): void;
  dispose(): Promise<void>;
}

export interface DevVoicePageProps {
  apiBaseUrl?: string;
  wsBaseUrl?: string;
  sessionId?: string;
  presetAudioMode?: "headphones" | "speakers";
  createSocket?: (options: VoiceSocketOptions) => SocketLike;
  createCapture?: (options: VoiceCaptureOptions) => CaptureLike;
  createPlayer?: (options: PcmPlayerOptions) => PlayerLike;
  startClipRecorder?: StartClipRecorderFn;
  triggerDownload?: TriggerDownloadFn;
}

const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const DEFAULT_WS_BASE = "ws://127.0.0.1:8000";
const DEFAULT_SESSION_ID = "dev-voice-session";

const STATUS_BADGE_CLASSES: Record<UiStatus, string> = {
  disconnected: "bg-slate-800 text-slate-300 border-slate-700",
  connecting: "bg-amber-950 text-amber-300 border-amber-700",
  listening: "bg-emerald-950 text-emerald-300 border-emerald-700",
  thinking: "bg-sky-950 text-sky-300 border-sky-700",
  speaking: "bg-indigo-950 text-indigo-300 border-indigo-700",
  error: "bg-rose-950 text-rose-300 border-rose-700",
};

function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "—";
  }
  return `${Math.round(value * 10) / 10} ms`;
}

export function DevVoicePage({
  apiBaseUrl = DEFAULT_API_BASE,
  wsBaseUrl = DEFAULT_WS_BASE,
  sessionId = DEFAULT_SESSION_ID,
  presetAudioMode = "headphones",
  createSocket = (opts) => new VoiceSocketClient(opts),
  createCapture = (opts) => new VoiceCapture(opts),
  createPlayer = (opts) => new PcmPlayer(opts),
  startClipRecorder,
  triggerDownload,
}: DevVoicePageProps) {
  const [status, setStatus] = useState<UiStatus>("disconnected");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [warningMsg, setWarningMsg] = useState<string | null>(null);
  const [interimText, setInterimText] = useState<string>("");
  const [utteranceText, setUtteranceText] = useState<string>("");
  const [captionText, setCaptionText] = useState<string>("");
  const [lastLatency, setLastLatency] = useState<LatencyPayload | null>(null);
  const [lastQuestionMs, setLastQuestionMs] = useState<number | null>(null);
  const [lastTimingDebug, setLastTimingDebug] =
    useState<LatencyQuestionDebug | null>(null);
  const [redemptionMs, setRedemptionMs] = useState<number>(
    DEFAULT_REDEMPTION_MS,
  );
  const [startBufferMs, setStartBufferMs] = useState<number>(
    DEFAULT_START_BUFFER_MS,
  );
  const [noiseSuppression, setNoiseSuppression] = useState<boolean>(
    AUDIO_MODE_SETTINGS[presetAudioMode].noiseSuppression,
  );
  const [autoGainControl, setAutoGainControl] = useState<boolean>(
    AUDIO_MODE_SETTINGS[presetAudioMode].autoGainControl,
  );
  const [echoCancellation, setEchoCancellation] = useState<boolean>(
    AUDIO_MODE_SETTINGS[presetAudioMode].echoCancellation,
  );
  const audioSettings = {
    noiseSuppression,
    autoGainControl,
    echoCancellation,
  };
  const audioMode = resolveAudioMode(audioSettings);
  const bargeInMs = getBargeInMsForMode(audioMode, audioSettings);
  const [lastTurn, setLastTurn] = useState<TurnMetrics | null>(null);
  const [summary, setSummary] = useState<MetricsSummary>({
    count: 0,
    medianMs: null,
    p90Ms: null,
    processing: { count: 0, medianMs: null, p90Ms: null },
    turnGap: { count: 0, medianMs: null, p90Ms: null },
    nudgeCount: 0,
    moveOnCount: 0,
    otherCount: 0,
  });
  const [diagnostics, setDiagnostics] = useState<TurnDiagnostics>({
    framesReceived: 0,
    bytesReceived: 0,
    oddFramesReceived: 0,
    maxArrivalGapMs: 0,
    underrunCount: 0,
    scheduledSeconds: 0,
    currentStartBufferMs: DEFAULT_START_BUFFER_MS,
  });
  const [wsClose, setWsClose] = useState<WsCloseInfo | null>(null);
  const [diagnosticEvents, setDiagnosticEvents] = useState<DiagnosticEvent[]>(
    [],
  );
  const [hasLastReplyAudio, setHasLastReplyAudio] = useState<boolean>(false);
  const [interviewState, setInterviewState] =
    useState<InterviewStateMessage | null>(null);
  const [interviewEnd, setInterviewEnd] = useState<InterviewEndMessage | null>(
    null,
  );
  const [summaryRows, setSummaryRows] = useState<InterviewSummaryRow[]>([]);

  const socketRef = useRef<SocketLike | null>(null);
  const pendingAnswerWordsRef = useRef<number | null>(null);
  const interviewTurnIdxRef = useRef<number>(0);
  const captureRef = useRef<CaptureLike | null>(null);
  const playerRef = useRef<PlayerLike | null>(null);
  const metricsRef = useRef<MetricsHistory>(new MetricsHistory(50));
  const turnCounterRef = useRef<number>(0);
  const endOfSpeechMsRef = useRef<number | null>(null);
  const pendingLatencyAnnotateRef = useRef<boolean>(false);
  const currentFirstQuestionMsRef = useRef<number | null>(null);
  const currentGapMsRef = useRef<number | null>(null);
  const activeRef = useRef<boolean>(false);
  const audioEndedRef = useRef<boolean>(false);
  const startBufferMsRef = useRef<number>(DEFAULT_START_BUFFER_MS);
  const turnAudioChunksRef = useRef<Uint8Array[]>([]);
  const lastReplyPcmRef = useRef<Uint8Array | null>(null);
  const lastReplySampleRateRef = useRef<number>(DEFAULT_PLAYBACK_SAMPLE_RATE);
  const turnFramesRef = useRef<number>(0);
  const turnBytesRef = useRef<number>(0);
  const turnOddFramesRef = useRef<number>(0);
  const turnLastArrivalMsRef = useRef<number | null>(null);
  const turnMaxArrivalGapMsRef = useRef<number>(0);

  const recordDiagnosticEvent = (level: "warning" | "error", code: string) => {
    const timestamp = new Date().toISOString().slice(11, 23);
    setDiagnosticEvents((prev) => [
      { timestamp, level, code },
      ...prev.slice(0, 19),
    ]);
  };

  const resetTurnAudioStats = () => {
    turnAudioChunksRef.current = [];
    turnFramesRef.current = 0;
    turnBytesRef.current = 0;
    turnOddFramesRef.current = 0;
    turnLastArrivalMsRef.current = null;
    turnMaxArrivalGapMsRef.current = 0;
  };

  const snapshotDiagnostics = (overrideBufferMs?: number) => {
    const player = playerRef.current;
    setDiagnostics({
      framesReceived: turnFramesRef.current,
      bytesReceived: turnBytesRef.current,
      oddFramesReceived: turnOddFramesRef.current,
      maxArrivalGapMs: turnMaxArrivalGapMsRef.current,
      underrunCount: player?.getUnderrunCount?.() ?? 0,
      scheduledSeconds: player?.playedSeconds?.() ?? 0,
      currentStartBufferMs: overrideBufferMs ?? startBufferMsRef.current,
    });
  };

  const commitTurnMetrics = () => {
    const player = playerRef.current;
    const underruns = player?.getUnderrunCount?.() ?? 0;
    const nextBuf = nextAdaptiveStartBufferMs(
      startBufferMsRef.current,
      underruns,
    );
    if (nextBuf > startBufferMsRef.current) {
      startBufferMsRef.current = nextBuf;
      setStartBufferMs(nextBuf);
      player?.setStartBufferMs(nextBuf);
    }
    if (turnAudioChunksRef.current.length > 0) {
      lastReplyPcmRef.current = mergeByteChunks(turnAudioChunksRef.current);
      setHasLastReplyAudio(true);
    }
    snapshotDiagnostics(nextBuf);

    const firstPlayMs = player ? player.getFirstPlaybackStartMs() : null;
    const clientTotalMs = computeClientTotalMs(
      endOfSpeechMsRef.current,
      firstPlayMs,
    );
    if (clientTotalMs === null && currentFirstQuestionMsRef.current === null) {
      return;
    }
    turnCounterRef.current += 1;
    const record: TurnMetrics = {
      turnIndex: turnCounterRef.current,
      clientTotalMs,
      firstQuestionAudioMs: currentFirstQuestionMsRef.current,
      gapMs: currentGapMsRef.current,
    };
    metricsRef.current.add(record);
    pendingLatencyAnnotateRef.current = true;
    setLastTurn(record);
    setSummary(metricsRef.current.summary());
  };

  const cleanup = async () => {
    activeRef.current = false;
    const capture = captureRef.current;
    captureRef.current = null;
    if (capture !== null) {
      await capture.stop();
    }
    const socket = socketRef.current;
    socketRef.current = null;
    if (socket !== null) {
      socket.close();
    }
    const player = playerRef.current;
    playerRef.current = null;
    if (player !== null) {
      await player.dispose();
    }
  };

  useEffect(() => {
    return () => {
      void cleanup();
    };
  }, []);

  const handleServerMessage = (msg: ServerMessage) => {
    switch (msg.type) {
      case "status":
        setStatus(msg.state);
        break;
      case "transcript":
        setInterimText(msg.text);
        break;
      case "utterance":
        setUtteranceText(msg.text);
        setInterimText("");
        setCaptionText("");
        audioEndedRef.current = false;
        currentFirstQuestionMsRef.current = null;
        currentGapMsRef.current = null;
        pendingAnswerWordsRef.current = msg.text.trim()
          ? msg.text.trim().split(/\s+/).length
          : 0;
        playerRef.current?.resetTurn();
        break;
      case "reply_chunk":
        setCaptionText((prev) => (prev ? `${prev} ${msg.text}` : msg.text));
        break;
      case "reply_done":
        break;
      case "audio_start":
        audioEndedRef.current = false;
        lastReplySampleRateRef.current = msg.sample_rate;
        resetTurnAudioStats();
        playerRef.current?.configure(msg.sample_rate, startBufferMsRef.current);
        break;
      case "audio_end":
        commitTurnMetrics();
        if (playerRef.current && !playerRef.current.isPlaying()) {
          audioEndedRef.current = false;
          socketRef.current?.sendPlaybackEnded?.();
        } else {
          audioEndedRef.current = true;
        }
        break;
      case "latency":
        setLastLatency(msg);
        if (msg.first_question_audio_ms !== null) {
          currentFirstQuestionMsRef.current = msg.first_question_audio_ms;
          setLastQuestionMs(msg.first_question_audio_ms);
        }
        if (pendingLatencyAnnotateRef.current) {
          pendingLatencyAnnotateRef.current = false;
          metricsRef.current.annotateLast({
            turnKind: msg.turn_kind ?? null,
            processingMs: msg.processing_ms ?? null,
            turnGapMs: msg.turn_gap_ms ?? null,
          });
          setSummary(metricsRef.current.summary());
        } else if (
          msg.turn_kind === "nudge" ||
          msg.turn_kind === "move_on" ||
          msg.turn_kind === "apology" ||
          msg.turn_kind === "ack" ||
          msg.turn_kind === "confirm"
        ) {
          turnCounterRef.current += 1;
          metricsRef.current.add({
            turnIndex: turnCounterRef.current,
            turnKind: msg.turn_kind,
            clientTotalMs: null,
            processingMs: msg.processing_ms ?? null,
            turnGapMs: msg.turn_gap_ms ?? null,
            firstQuestionAudioMs: msg.first_question_audio_ms,
            gapMs: null,
          });
          setSummary(metricsRef.current.summary());
        }
        break;
      case "latency_question":
        currentFirstQuestionMsRef.current = msg.first_question_audio_ms;
        setLastQuestionMs(msg.first_question_audio_ms);
        setLastTimingDebug(msg.debug ?? null);
        break;
      case "interview_state":
        setInterviewState(msg);
        if (pendingAnswerWordsRef.current !== null) {
          const words = pendingAnswerWordsRef.current;
          pendingAnswerWordsRef.current = null;
          interviewTurnIdxRef.current += 1;
          const row: InterviewSummaryRow = {
            turn: interviewTurnIdxRef.current,
            nodeId: msg.node_id ?? "-",
            probeType: msg.probe_state ?? "seed",
            coverage: msg.coverage,
            answerWords: words,
          };
          setSummaryRows((prev) => [...prev, row]);
        }
        break;
      case "interview_end":
        setInterviewEnd(msg);
        break;
      case "warning":
        setWarningMsg(`Warning: ${msg.code}`);
        recordDiagnosticEvent("warning", msg.code);
        break;
      case "error":
        setErrorMsg(`Server error: ${msg.code}`);
        recordDiagnosticEvent("error", msg.code);
        if (msg.code === "stt_unavailable") {
          setStatus("error");
        }
        break;
    }
  };

  const handleStart = async () => {
    if (activeRef.current) {
      return;
    }
    setErrorMsg(null);
    setWarningMsg(null);
    setInterimText("");
    setUtteranceText("");
    setCaptionText("");
    setLastLatency(null);
    setLastQuestionMs(null);
    setLastTimingDebug(null);
    setWsClose(null);
    setDiagnosticEvents([]);
    setInterviewState(null);
    setInterviewEnd(null);
    setSummaryRows([]);
    pendingAnswerWordsRef.current = null;
    interviewTurnIdxRef.current = 0;
    resetTurnAudioStats();
    snapshotDiagnostics();
    setStatus("connecting");
    activeRef.current = true;

    const player = createPlayer({
      startBufferMs: startBufferMsRef.current,
      onGapPlaybackStart: (prevEndWallMs, newStartWallMs) => {
        const gap = computeGapMs(prevEndWallMs, newStartWallMs);
        if (gap !== null) {
          currentGapMsRef.current = gap;
        }
      },
      onQueueDrained: () => {
        if (audioEndedRef.current) {
          audioEndedRef.current = false;
          socketRef.current?.sendPlaybackEnded?.();
        }
      },
    });
    playerRef.current = player;

    try {
      await player.unlock();
    } catch {
      await cleanup();
      setStatus("error");
      setErrorMsg("Unable to unlock browser audio playback.");
      return;
    }

    const socket = createSocket({
      apiBaseUrl,
      wsBaseUrl,
      sessionId,
      onMessage: handleServerMessage,
      onAudio: (pcm) => {
        const nowMs = performance.now();
        if (turnLastArrivalMsRef.current !== null) {
          const gap = nowMs - turnLastArrivalMsRef.current;
          if (gap > turnMaxArrivalGapMsRef.current) {
            turnMaxArrivalGapMsRef.current = gap;
          }
        }
        turnLastArrivalMsRef.current = nowMs;
        turnFramesRef.current += 1;
        turnBytesRef.current += pcm.byteLength;
        if (pcm.byteLength % 2 === 1) {
          turnOddFramesRef.current += 1;
        }
        turnAudioChunksRef.current.push(pcm.slice());
        player.enqueue(pcm);
      },
      onClose: (code, reason) => {
        setWsClose({ code, reason });
        if (activeRef.current) {
          void cleanup();
          setStatus("disconnected");
        }
      },
      onError: (reason) => {
        setErrorMsg(reason);
        setStatus("error");
      },
    });
    socketRef.current = socket;

    const capture = createCapture({
      redemptionMs,
      bargeInMs,
      noiseSuppression,
      autoGainControl,
      echoCancellation,
      isAiPlaying: () => player.isPlaying(),
      onAudioFrame: (frame) => {
        socket.sendAudio(frame);
      },
      onSpeechStart: () => {
        audioEndedRef.current = false;
        socket.sendSpeechStart?.();
      },
      onEndOfSpeech: (sentAtMs) => {
        endOfSpeechMsRef.current = sentAtMs;
        socket.sendEndOfSpeech();
      },
      onBargeIn: () => {
        audioEndedRef.current = false;
        player.stop();
        socket.sendBargeIn();
        setCaptionText("");
      },
    });
    captureRef.current = capture;

    try {
      await capture.start();
    } catch (err) {
      await cleanup();
      setStatus("error");
      setErrorMsg(
        err instanceof Error ? err.message : "Microphone access failed.",
      );
      return;
    }

    try {
      await socket.connect();
    } catch (err) {
      await cleanup();
      setStatus("error");
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Unable to connect to voice WebSocket.",
      );
    }
  };

  const handleStop = async () => {
    await cleanup();
    setStatus("disconnected");
  };

  const handleEndInterview = () => {
    const socket = socketRef.current;
    if (socket?.sendEnd) {
      socket.sendEnd();
    } else if (socket !== null) {
      socket.close();
    }
  };

  const handleRedemptionChange = (raw: string) => {
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 50 && parsed <= 2000) {
      setRedemptionMs(parsed);
      captureRef.current?.setRedemptionMs(parsed);
    }
  };

  const handleBufferChange = (raw: string) => {
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 0 && parsed <= 500) {
      startBufferMsRef.current = parsed;
      setStartBufferMs(parsed);
      playerRef.current?.setStartBufferMs(parsed);
      snapshotDiagnostics(parsed);
    }
  };

  const handleSaveLastReplyWav = () => {
    const rawPcm = lastReplyPcmRef.current;
    if (!rawPcm || rawPcm.byteLength === 0) {
      return;
    }
    const wav = encodePcm16MonoWav(rawPcm, lastReplySampleRateRef.current);
    const blob = new Blob([wav.slice().buffer], { type: "audio/wav" });
    if (triggerDownload) {
      triggerDownload("last_reply.wav", blob);
      return;
    }
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "last_reply.wav";
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleAudioModeChange = (raw: string) => {
    if (raw === "headphones" || raw === "speakers") {
      const preset = AUDIO_MODE_SETTINGS[raw];
      setEchoCancellation(preset.echoCancellation);
      setNoiseSuppression(preset.noiseSuppression);
      setAutoGainControl(preset.autoGainControl);
    }
  };

  const isActive = status !== "disconnected" && status !== "error";

  return (
    <section className="mx-auto flex w-full max-w-3xl flex-col gap-6 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-sm text-slate-400">
            Dev voice console — Headphones mode (default) keeps browser audio
            processing off for cleaner transcription. Switch to Speakers mode to
            enable echo cancellation only.
          </p>
        </div>
        <span
          data-testid="voice-status"
          className={`rounded-full border px-3 py-1 text-xs font-semibold uppercase tracking-wide ${STATUS_BADGE_CLASSES[status]}`}
        >
          {status}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => void handleStart()}
          disabled={isActive}
          className="rounded-lg bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Start
        </button>
        <button
          type="button"
          onClick={() => void handleStop()}
          disabled={!isActive}
          className="rounded-lg border border-slate-600 bg-slate-800 px-5 py-2.5 text-sm font-semibold text-slate-100 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Stop
        </button>
        <label className="ml-auto flex items-center gap-2 text-xs text-slate-300">
          redemptionMs
          <input
            type="number"
            min={50}
            max={2000}
            step={25}
            value={redemptionMs}
            onChange={(e) => handleRedemptionChange(e.target.value)}
            className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100"
          />
        </label>
        <label className="flex items-center gap-2 text-xs text-slate-300">
          startBufferMs
          <input
            type="number"
            min={0}
            max={500}
            step={10}
            value={startBufferMs}
            onChange={(e) => handleBufferChange(e.target.value)}
            className="w-20 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100"
          />
        </label>
      </div>

      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
        <label className="flex items-center gap-2">
          Audio mode
          <select
            value={audioMode}
            onChange={(e) => handleAudioModeChange(e.target.value)}
            className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100"
          >
            <option value="headphones">Headphones</option>
            <option value="speakers">Speakers</option>
            {audioMode === "custom" && <option value="custom">Custom</option>}
          </select>
        </label>
        <span
          data-testid="audio-mode-label"
          className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[11px] text-slate-300"
        >
          {audioMode === "headphones"
            ? "Headphones"
            : audioMode === "speakers"
              ? "Speakers"
              : "Custom"}{" "}
          (barge-in {bargeInMs} ms)
        </span>
        <span className="text-slate-500">Applies on next Start</span>
      </div>

      <div className="flex flex-wrap items-center gap-5 text-xs text-slate-300">
        <span className="text-[11px] uppercase tracking-wide text-slate-500">
          Advanced:
        </span>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={noiseSuppression}
            onChange={(e) => setNoiseSuppression(e.target.checked)}
            className="rounded border-slate-700 bg-slate-950"
          />
          noiseSuppression
        </label>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={autoGainControl}
            onChange={(e) => setAutoGainControl(e.target.checked)}
            className="rounded border-slate-700 bg-slate-950"
          />
          autoGainControl
        </label>
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={echoCancellation}
            onChange={(e) => setEchoCancellation(e.target.checked)}
            className="rounded border-slate-700 bg-slate-950"
          />
          echoCancellation
        </label>
      </div>

      {warningMsg && (
        <div
          role="status"
          className="rounded-lg border border-amber-700 bg-amber-950/60 px-4 py-2 text-sm text-amber-200"
        >
          {warningMsg}
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          className="rounded-lg border border-rose-700 bg-rose-950/60 px-4 py-2 text-sm text-rose-200"
        >
          {errorMsg}
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
            Transcript (You)
          </h2>
          <p className="min-h-12 text-sm text-slate-200">
            {interimText || utteranceText || "Waiting for speech..."}
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
            Live Captions (Interviewer)
          </h2>
          <p className="min-h-12 text-sm text-slate-100">
            {captionText || "Interviewer reply captions appear here."}
          </p>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
        <h2 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-400">
          Turn Latency Metrics
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-800 text-xs text-slate-400">
                <th className="pb-2 pr-4">Metric</th>
                <th className="pb-2 pr-4">Last Turn</th>
                <th className="pb-2 pr-4">Median ({summary.count})</th>
                <th className="pb-2">P90 ({summary.count})</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 text-slate-200">
              <tr>
                <td className="py-2 pr-4">client_total_ms (answer/repeat)</td>
                <td className="py-2 pr-4">
                  {formatMs(lastTurn?.clientTotalMs)}
                </td>
                <td className="py-2 pr-4">
                  {formatMs(summary.medianMs)} (n={summary.count})
                </td>
                <td className="py-2">
                  {formatMs(summary.p90Ms)} (n={summary.count})
                </td>
              </tr>
              <tr>
                <td className="py-2 pr-4">processing_ms (answer/repeat)</td>
                <td className="py-2 pr-4">
                  {formatMs(lastLatency?.processing_ms)}
                </td>
                <td className="py-2 pr-4">
                  {formatMs(summary.processing.medianMs)} (n=
                  {summary.processing.count})
                </td>
                <td className="py-2">
                  {formatMs(summary.processing.p90Ms)} (n=
                  {summary.processing.count})
                </td>
              </tr>
              <tr>
                <td className="py-2 pr-4">turn_gap_ms (answer/repeat)</td>
                <td className="py-2 pr-4">
                  {formatMs(lastLatency?.turn_gap_ms)}
                </td>
                <td className="py-2 pr-4">
                  {formatMs(summary.turnGap.medianMs)} (n=
                  {summary.turnGap.count})
                </td>
                <td className="py-2">
                  {formatMs(summary.turnGap.p90Ms)} (n={summary.turnGap.count})
                </td>
              </tr>
              <tr>
                <td className="py-2 pr-4">first_question_audio_ms</td>
                <td className="py-2 pr-4">
                  {formatMs(lastTurn?.firstQuestionAudioMs ?? lastQuestionMs)}
                </td>
                <td className="py-2 pr-4">—</td>
                <td className="py-2">—</td>
              </tr>
              <tr>
                <td className="py-2 pr-4">gap_ms (opener → question)</td>
                <td className="py-2 pr-4">{formatMs(lastTurn?.gapMs)}</td>
                <td className="py-2 pr-4">—</td>
                <td className="py-2">—</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="mt-2 text-xs text-slate-400">
          Excluded from latency stats: nudges={summary.nudgeCount} move_ons=
          {summary.moveOnCount} other={summary.otherCount}
        </p>
        {lastLatency && (
          <p className="mt-3 font-mono text-xs text-slate-400">
            server latency: kind={lastLatency.turn_kind ?? "—"} stt=
            {formatMs(lastLatency.stt_ms)} decision=
            {formatMs(lastLatency.decision_ms)} proc=
            {formatMs(lastLatency.processing_ms)} base=
            {formatMs(lastLatency.base_ms)} grace=
            {formatMs(lastLatency.grace_ms)} gap=
            {formatMs(lastLatency.turn_gap_ms)} llm=
            {formatMs(lastLatency.llm_ms)} chunk=
            {formatMs(lastLatency.llm_first_chunk_ms)} tts=
            {formatMs(lastLatency.tts_ms)} opener=
            {formatMs(lastLatency.opener_ms)} total=
            {formatMs(lastLatency.total_ms)}
          </p>
        )}
        {lastTimingDebug && (
          <pre
            data-testid="timing-debug"
            className="mt-2 overflow-x-auto rounded border border-slate-800 bg-slate-900/70 p-2 font-mono text-[11px] text-slate-400"
          >
            {JSON.stringify(lastTimingDebug)}
          </pre>
        )}
      </div>

      <InterviewPanel
        state={interviewState}
        endInfo={interviewEnd}
        summaryRows={summaryRows}
        turnGapMs={lastLatency?.turn_gap_ms ?? null}
        canEnd={isActive}
        onEndInterview={handleEndInterview}
      />

      <VoiceDiagnosticsPanel
        diagnostics={diagnostics}
        wsClose={wsClose}
        events={diagnosticEvents}
        hasLastReplyAudio={hasLastReplyAudio}
        onSaveLastReplyWav={handleSaveLastReplyWav}
      />

      <TestClipRecorder
        audioSettings={{ noiseSuppression, autoGainControl, echoCancellation }}
        {...(startClipRecorder ? { startRecorder: startClipRecorder } : {})}
        {...(triggerDownload ? { triggerDownload } : {})}
      />
    </section>
  );
}
