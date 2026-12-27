import { useState } from "react";

export interface TurnDiagnostics {
  framesReceived: number;
  bytesReceived: number;
  oddFramesReceived: number;
  maxArrivalGapMs: number;
  underrunCount: number;
  scheduledSeconds: number;
  currentStartBufferMs: number;
}

export interface DiagnosticEvent {
  timestamp: string;
  level: "warning" | "error";
  code: string;
}

export interface WsCloseInfo {
  code: number;
  reason: string;
}

export interface VoiceDiagnosticsPanelProps {
  diagnostics: TurnDiagnostics;
  wsClose: WsCloseInfo | null;
  events: readonly DiagnosticEvent[];
  hasLastReplyAudio: boolean;
  onSaveLastReplyWav: () => void;
}

/**
 * Collapsible developer diagnostics panel showing per-turn PCM alignment,
 * arrival jitter, playback underruns, WS close info, and timestamped server alerts.
 * Never displays or logs audio payloads, transcripts, or tokens.
 */
export function VoiceDiagnosticsPanel({
  diagnostics,
  wsClose,
  events,
  hasLastReplyAudio,
  onSaveLastReplyWav,
}: VoiceDiagnosticsPanelProps) {
  const [expanded, setExpanded] = useState<boolean>(false);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
          className="text-left text-xs font-semibold uppercase tracking-wide text-slate-300 transition hover:text-slate-100"
        >
          {expanded ? "▾" : "▸"} Audio diagnostics
        </button>
        <button
          type="button"
          disabled={!hasLastReplyAudio}
          onClick={onSaveLastReplyWav}
          className="rounded-md border border-slate-700 bg-slate-800 px-3 py-1 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Save last reply as WAV
        </button>
      </div>

      {events.length > 0 && (
        <ul
          data-testid="diagnostic-events"
          className="mt-3 flex flex-col gap-1"
        >
          {events.map((ev, idx) => (
            <li
              key={`${ev.timestamp}-${ev.code}-${idx}`}
              className={`rounded border px-3 py-1.5 font-mono text-xs ${
                ev.level === "error"
                  ? "border-rose-700 bg-rose-950/70 text-rose-200"
                  : "border-amber-700 bg-amber-950/70 text-amber-200"
              }`}
            >
              [{ev.timestamp}] {ev.level.toUpperCase()}: {ev.code}
            </li>
          ))}
        </ul>
      )}

      {expanded && (
        <dl
          data-testid="audio-diagnostics-grid"
          className="mt-4 grid grid-cols-2 gap-x-6 gap-y-2 text-xs sm:grid-cols-3"
        >
          <div>
            <dt className="text-slate-500">Frames received</dt>
            <dd className="font-mono text-slate-200">
              {diagnostics.framesReceived}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Bytes received</dt>
            <dd className="font-mono text-slate-200">
              {diagnostics.bytesReceived}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Odd-length frames</dt>
            <dd className="font-mono text-slate-200">
              {diagnostics.oddFramesReceived}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Max arrival gap</dt>
            <dd className="font-mono text-slate-200">
              {Math.round(diagnostics.maxArrivalGapMs * 10) / 10} ms
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Underruns</dt>
            <dd className="font-mono text-slate-200">
              {diagnostics.underrunCount}
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Scheduled seconds</dt>
            <dd className="font-mono text-slate-200">
              {diagnostics.scheduledSeconds.toFixed(2)} s
            </dd>
          </div>
          <div>
            <dt className="text-slate-500">Current start buffer</dt>
            <dd className="font-mono text-slate-200">
              {diagnostics.currentStartBufferMs} ms
            </dd>
          </div>
          <div className="col-span-2">
            <dt className="text-slate-500">WebSocket close</dt>
            <dd className="font-mono text-slate-200">
              {wsClose
                ? `code=${wsClose.code} reason=${wsClose.reason || "(none)"}`
                : "—"}
            </dd>
          </div>
        </dl>
      )}
    </div>
  );
}
