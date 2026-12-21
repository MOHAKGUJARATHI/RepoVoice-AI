import { describe, expect, it } from "vitest";

import {
  MAX_METRICS_TURNS,
  MetricsHistory,
  computeClientTotalMs,
  computeGapMs,
  computeSummary,
  percentile,
} from "./metrics";

describe("metrics", () => {
  it("computes client total and clamped gap ms", () => {
    expect(computeClientTotalMs(1000, 1980.4)).toBe(980.4);
    expect(computeClientTotalMs(null, 1500)).toBeNull();
    expect(computeGapMs(1200, 1450)).toBe(250);
    // Overlap clamps to 0.
    expect(computeGapMs(1500, 1400)).toBe(0);
    expect(computeGapMs(null, 1400)).toBeNull();
  });

  it("computes median and P90 and caps history at 50 turns", () => {
    expect(percentile([], 50)).toBeNull();
    expect(percentile([100, 200, 300, 400, 500], 50)).toBe(300);
    expect(percentile([100, 200, 300, 400, 500], 90)).toBe(460);

    const history = new MetricsHistory(MAX_METRICS_TURNS);
    for (let i = 1; i <= 60; i += 1) {
      history.add({
        turnIndex: i,
        clientTotalMs: i * 10,
        firstQuestionAudioMs: i * 20,
        gapMs: 50,
      });
    }
    expect(history.getTurns()).toHaveLength(50);
    expect(history.getTurns()[0]?.turnIndex).toBe(11);
    expect(history.last()?.turnIndex).toBe(60);

    const summary = computeSummary([...history.getTurns()]);
    expect(summary.count).toBe(50);
    expect(summary.medianMs).toBe(355);
    expect(summary.p90Ms).toBe(551);
  });
});
