import type { TurnKind } from "./socket";

export const MAX_METRICS_TURNS = 50;

export interface TurnMetrics {
  turnIndex: number;
  turnKind?: TurnKind | null;
  clientTotalMs: number | null;
  processingMs?: number | null;
  turnGapMs?: number | null;
  firstQuestionAudioMs: number | null;
  gapMs: number | null;
}

export interface MetricStats {
  count: number;
  medianMs: number | null;
  p90Ms: number | null;
}

export interface MetricsSummary {
  count: number;
  medianMs: number | null;
  p90Ms: number | null;
  processing: MetricStats;
  turnGap: MetricStats;
  nudgeCount: number;
  moveOnCount: number;
  otherCount: number;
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

function statsFor(values: (number | null | undefined)[]): MetricStats {
  const clean = values.filter(
    (value): value is number =>
      typeof value === "number" && Number.isFinite(value),
  );
  return {
    count: clean.length,
    medianMs: percentile(clean, 50),
    p90Ms: percentile(clean, 90),
  };
}

function isLatencyCountedTurn(kind: TurnKind | null | undefined): boolean {
  return (
    kind === undefined ||
    kind === null ||
    kind === "answer" ||
    kind === "repeat"
  );
}

/** Compute median and P90 over {answer, repeat} turns only; count nudges/move_ons separately. */
export function computeSummary(turns: TurnMetrics[]): MetricsSummary {
  const counted = turns.filter((turn) => isLatencyCountedTurn(turn.turnKind));
  const clientStats = statsFor(counted.map((turn) => turn.clientTotalMs));
  const processingStats = statsFor(counted.map((turn) => turn.processingMs));
  const turnGapStats = statsFor(counted.map((turn) => turn.turnGapMs));

  let nudgeCount = 0;
  let moveOnCount = 0;
  let otherCount = 0;
  for (const turn of turns) {
    if (turn.turnKind === "nudge") {
      nudgeCount += 1;
    } else if (turn.turnKind === "move_on") {
      moveOnCount += 1;
    } else if (
      turn.turnKind === "apology" ||
      turn.turnKind === "ack" ||
      turn.turnKind === "confirm"
    ) {
      otherCount += 1;
    }
  }

  return {
    count: clientStats.count,
    medianMs: clientStats.medianMs,
    p90Ms: clientStats.p90Ms,
    processing: processingStats,
    turnGap: turnGapStats,
    nudgeCount,
    moveOnCount,
    otherCount,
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

  annotateLast(
    patch: Partial<
      Pick<TurnMetrics, "turnKind" | "processingMs" | "turnGapMs">
    >,
  ): void {
    const lastTurn = this.last();
    if (!lastTurn) {
      return;
    }
    if (patch.turnKind !== undefined) {
      lastTurn.turnKind = patch.turnKind;
    }
    if (patch.processingMs !== undefined) {
      lastTurn.processingMs = patch.processingMs;
    }
    if (patch.turnGapMs !== undefined) {
      lastTurn.turnGapMs = patch.turnGapMs;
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
