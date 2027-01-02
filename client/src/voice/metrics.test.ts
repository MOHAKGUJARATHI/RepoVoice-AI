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

  it("filters median and P90 to answer/repeat turns and counts nudges/move_ons separately", () => {
    const history = new MetricsHistory();
    history.add({
      turnIndex: 1,
      turnKind: "answer",
      clientTotalMs: 1800,
      processingMs: 600,
      turnGapMs: 2200,
      firstQuestionAudioMs: null,
      gapMs: null,
    });
    history.add({
      turnIndex: 2,
      turnKind: "repeat",
      clientTotalMs: 1200,
      processingMs: 500,
      turnGapMs: 1400,
      firstQuestionAudioMs: null,
      gapMs: null,
    });
    history.add({
      turnIndex: 3,
      turnKind: "nudge",
      clientTotalMs: 9650,
      processingMs: 400,
      turnGapMs: 8500,
      firstQuestionAudioMs: null,
      gapMs: null,
    });
    history.add({
      turnIndex: 4,
      turnKind: "move_on",
      clientTotalMs: 20500,
      processingMs: 700,
      turnGapMs: 20500,
      firstQuestionAudioMs: null,
      gapMs: null,
    });
    history.add({
      turnIndex: 5,
      turnKind: "apology",
      clientTotalMs: 1500,
      processingMs: 300,
      turnGapMs: 1500,
      firstQuestionAudioMs: null,
      gapMs: null,
    });

    const summary = history.summary();
    expect(summary.count).toBe(2);
    expect(summary.medianMs).toBe(1500);
    expect(summary.p90Ms).toBe(1740);
    expect(summary.processing).toEqual({
      count: 2,
      medianMs: 550,
      p90Ms: 590,
    });
    expect(summary.turnGap).toEqual({
      count: 2,
      medianMs: 1800,
      p90Ms: 2120,
    });
    expect(summary.nudgeCount).toBe(1);
    expect(summary.moveOnCount).toBe(1);
    expect(summary.otherCount).toBe(1);
  });
});
