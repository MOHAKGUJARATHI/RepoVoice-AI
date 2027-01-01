import { useEffect, useState } from "react";

import type {
  InterviewEndMessage,
  InterviewStateMessage,
} from "./voice/socket";

export interface InterviewSummaryRow {
  turn: number;
  nodeId: string;
  probeType: string;
  coverage: number;
  answerWords: number;
}

export interface InterviewPanelProps {
  state: InterviewStateMessage | null;
  endInfo: InterviewEndMessage | null;
  summaryRows: InterviewSummaryRow[];
  turnGapMs?: number | null;
  canEnd: boolean;
  onEndInterview: () => void;
}

function formatTimeLeft(seconds: number): string {
  const clamped = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function formatOptionalMs(value: number | null | undefined): string {
  if (value === null || value === undefined) {
    return "—";
  }
  return `${Math.round(value * 10) / 10} ms`;
}

export function InterviewPanel({
  state,
  endInfo,
  summaryRows,
  turnGapMs = null,
  canEnd,
  onEndInterview,
}: InterviewPanelProps) {
  const hasCountdown =
    state !== null &&
    state.waiting_for === "continuation" &&
    state.next_action_in_ms !== null &&
    state.next_action_in_ms !== undefined;
  const [tick, setTick] = useState<{ key: object; elapsedMs: number } | null>(
    null,
  );

  useEffect(() => {
    if (!hasCountdown || state === null) {
      return;
    }
    const startedAt = Date.now();
    const key = state;
    const id = setInterval(() => {
      const elapsedMs = Date.now() - startedAt;
      setTick({ key, elapsedMs });
      if (
        state.next_action_in_ms !== null &&
        state.next_action_in_ms !== undefined &&
        elapsedMs >= state.next_action_in_ms
      ) {
        clearInterval(id);
      }
    }, 100);
    return () => clearInterval(id);
  }, [hasCountdown, state]);

  const countdownMs =
    hasCountdown &&
    state !== null &&
    typeof state.next_action_in_ms === "number"
      ? Math.max(
          0,
          state.next_action_in_ms -
            (tick !== null && tick.key === state ? tick.elapsedMs : 0),
        )
      : null;

  const hasCountdown =
    state !== null &&
    state.waiting_for === "continuation" &&
    state.next_action_in_ms !== null &&
    state.next_action_in_ms !== undefined;
  const [tick, setTick] = useState<{ key: object; elapsedMs: number } | null>(
    null,
  );

  useEffect(() => {
    if (!hasCountdown || state === null) {
      return;
    }
    const startedAt = Date.now();
    const key = state;
    const id = setInterval(() => {
      const elapsedMs = Date.now() - startedAt;
      setTick({ key, elapsedMs });
      if (
        state.next_action_in_ms !== null &&
        state.next_action_in_ms !== undefined &&
        elapsedMs >= state.next_action_in_ms
      ) {
        clearInterval(id);
      }
    }, 100);
    return () => clearInterval(id);
  }, [hasCountdown, state]);

  const countdownMs =
    hasCountdown && state !== null && typeof state.next_action_in_ms === "number"
      ? Math.max(
          0,
          state.next_action_in_ms -
            (tick !== null && tick.key === state ? tick.elapsedMs : 0),
        )
      : null;

  if (state === null && endInfo === null) {
    return null;
  }

  const coveragePct = state
    ? Math.max(0, Math.min(100, Math.round(state.coverage * 100)))
    : 0;
  const isAnswerRegime = state?.regime === "answer";
  const indicatorText = isAnswerRegime
    ? "Waiting a moment in case you continue"
    : "Listening... take your time";

  return (
    <div
      data-testid="interview-panel"
      className="rounded-xl border border-slate-800 bg-slate-950/70 p-4"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
          Interview Controller
        </h2>
        <button
          type="button"
          onClick={onEndInterview}
          disabled={!canEnd || endInfo !== null}
          className="rounded-lg border border-rose-700 bg-rose-950/70 px-3 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-900 disabled:cursor-not-allowed disabled:opacity-50"
        >
          End interview
        </button>
      </div>

      {state && (
        <div className="space-y-3">
          {state.waiting_for === "continuation" && (
            <div
              data-testid="interview-waiting-indicator"
              className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-700 bg-amber-950/60 px-3 py-1.5 text-xs font-medium text-amber-200"
            >
              <span>{indicatorText}</span>
              {countdownMs !== null && (
                <span
                  data-testid="interview-countdown"
                  className="font-mono text-amber-100"
                >
                  deciding in {(countdownMs / 1000).toFixed(1)}s
                </span>
              )}
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 text-xs text-slate-300 sm:grid-cols-5">
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Node
              </span>
              <span data-testid="interview-node" className="font-mono">
                {state.node_index}/{state.node_total}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Phase
              </span>
              <span data-testid="interview-phase" className="font-mono">
                {state.phase}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Probe
              </span>
              <span data-testid="interview-probe" className="font-mono">
                {state.probe_state ?? "seed"}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Time left
              </span>
              <span data-testid="interview-time-left" className="font-mono">
                {formatTimeLeft(state.time_left_s)}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Reason
              </span>
              <span data-testid="interview-reason" className="font-mono">
                {state.reason}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs text-slate-300 sm:grid-cols-6">
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Regime
              </span>
              <span data-testid="interview-regime" className="font-mono">
                {state.regime ?? "—"}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Base
              </span>
              <span data-testid="interview-base-ms" className="font-mono">
                {formatOptionalMs(state.base_ms)}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Hold
              </span>
              <span data-testid="interview-hold-ms" className="font-mono">
                {formatOptionalMs(state.hold_ms)}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Assessment
              </span>
              <span data-testid="interview-completeness" className="font-mono">
                {state.completeness ?? "—"}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Patience
              </span>
              <span
                data-testid="interview-patience-stage"
                className="font-mono"
              >
                {state.patience_stage ?? "none"}
              </span>
            </div>
            <div>
              <span className="block text-[10px] uppercase text-slate-500">
                Turn gap
              </span>
              <span data-testid="interview-turn-gap-ms" className="font-mono">
                {formatOptionalMs(turnGapMs)}
              </span>
            </div>
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs text-slate-400">
              <span>Signal coverage</span>
              <span data-testid="interview-signals" className="font-mono">
                {state.signals_hit}/{state.signals_total} ({coveragePct}%)
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                data-testid="interview-coverage-bar"
                className="h-full bg-emerald-500 transition-all"
                style={{ width: `${coveragePct}%` }}
              />
            </div>
          </div>
        </div>
      )}

      {endInfo && (
        <div
          data-testid="interview-summary"
          className="mt-4 rounded-lg border border-slate-800 bg-slate-900/70 p-3"
        >
          <p className="mb-2 text-xs text-emerald-300">
            Interview complete — {endInfo.turns} turns across{" "}
            {endInfo.nodes_covered} nodes.
          </p>
          {summaryRows.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="pb-1.5 pr-3">Turn</th>
                    <th className="pb-1.5 pr-3">Node</th>
                    <th className="pb-1.5 pr-3">Probe type</th>
                    <th className="pb-1.5 pr-3">Coverage</th>
                    <th className="pb-1.5">Answer words</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-slate-200">
                  {summaryRows.map((row) => (
                    <tr key={row.turn}>
                      <td className="py-1.5 pr-3 font-mono">{row.turn}</td>
                      <td className="py-1.5 pr-3 font-mono">{row.nodeId}</td>
                      <td className="py-1.5 pr-3 font-mono">{row.probeType}</td>
                      <td className="py-1.5 pr-3 font-mono">
                        {Math.round(row.coverage * 100)}%
                      </td>
                      <td className="py-1.5 font-mono">{row.answerWords}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
