export const MAX_METRICS_TURNS = 50;

export interface TurnMetrics {
  turnIndex: number;
  clientTotalMs: number | null;
  firstQuestionAudioMs: number | null;
  gapMs: number | null;
}

export interface MetricsSummary {
  count: number;
  medianMs: number | null;
  p90Ms: number | null;
}

/** Compute client-observed end_of_speech -> first audio playback start latency in ms. */
export function computeClientTotalMs(
  endOfSpeechMs: number | null,
  firstPlaybackStartMs: number | null,
): number | null {
  if (endOfSpeechMs === null || firstPlaybackStartMs === null) {
    return null;
  }
  return Math.round((firstPlaybackStartMs - endOfSpeechMs) * 10) / 10;
}

/**
 * Compute playback gap between opener end and question start in ms.
 * Overlapping audio is clamped at 0.
 */
export function computeGapMs(
  openerEndMs: number | null,
  questionStartMs: number | null,
): number | null {
  if (openerEndMs === null || questionStartMs === null) {
    return null;
  }
  return Math.max(0, Math.round((questionStartMs - openerEndMs) * 10) / 10);
}

/** Compute linear-interpolated percentile (0..100) for a non-empty numeric array. */
export function percentile(values: number[], pct: number): number | null {
  if (values.length === 0) {
    return null;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const idx = (sorted.length - 1) * (pct / 100);
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, sorted.length - 1);
  const frac = idx - lo;
  const loVal = sorted[lo] ?? 0;
  const hiVal = sorted[hi] ?? loVal;
  return Math.round((loVal + (hiVal - loVal) * frac) * 10) / 10;
}

/** Compute count, median, and P90 of clientTotalMs across recorded turns. */
export function computeSummary(turns: TurnMetrics[]): MetricsSummary {
  const totals = turns
    .map((turn) => turn.clientTotalMs)
    .filter((value): value is number => value !== null);
  return {
    count: totals.length,
    medianMs: percentile(totals, 50),
    p90Ms: percentile(totals, 90),
  };
}

/** Bounded in-memory ring retaining the last N turns (default 50). */
export class MetricsHistory {
  private readonly maxTurns: number;
  private readonly turns: TurnMetrics[] = [];

  constructor(maxTurns: number = MAX_METRICS_TURNS) {
    this.maxTurns = maxTurns;
  }

  add(turn: TurnMetrics): void {
    this.turns.push(turn);
    if (this.turns.length > this.maxTurns) {
      this.turns.splice(0, this.turns.length - this.maxTurns);
    }
  }

  last(): TurnMetrics | null {
    return this.turns.length > 0
      ? (this.turns[this.turns.length - 1] ?? null)
      : null;
  }

  getTurns(): readonly TurnMetrics[] {
    return this.turns;
  }

  summary(): MetricsSummary {
    return computeSummary(this.turns);
  }

  clear(): void {
    this.turns.length = 0;
  }
}
