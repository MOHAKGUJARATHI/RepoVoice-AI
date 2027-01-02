import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { InterviewPanel } from "./InterviewPanel";

describe("InterviewPanel", () => {
  it("renders nothing when no interview state or end info is present", () => {
    const { container } = render(
      <InterviewPanel
        state={null}
        endInfo={null}
        summaryRows={[]}
        canEnd={false}
        onEndInterview={vi.fn()}
      />,
    );
    expect(container.firstChild).toBeNull();
  });

  it("renders state fields, coverage bar, End interview button, and summary table", () => {
    const onEnd = vi.fn();
    render(
      <InterviewPanel
        state={{
          type: "interview_state",
          node_index: 2,
          node_total: 3,
          node_id: "code-auth-guard",
          phase: "asking",
          probe_state: "trade_off",
          probes_used: 1,
          coverage: 0.67,
          signals_hit: 2,
          signals_total: 3,
          time_left_s: 125,
          reason: "strong_deepen",
          waiting_for: "continuation",
          hold_ms: 1500,
          total_turn_ms: 8650,
          fragments_count: 2,
          completeness: "answer",
          patience_stage: "none",
          regime: "answer",
          base_ms: 2600,
          next_action_in_ms: 1400,
        }}
        endInfo={null}
        summaryRows={[]}
        turnGapMs={940}
        canEnd={true}
        onEndInterview={onEnd}
      />,
    );

    expect(
      screen.getByTestId("interview-waiting-indicator").textContent,
    ).toContain("Waiting a moment in case you continue");
    expect(screen.getByTestId("interview-countdown").textContent).toBe(
      "deciding in 1.4s",
    );
    expect(screen.getByTestId("interview-regime").textContent).toBe("answer");
    expect(screen.getByTestId("interview-base-ms").textContent).toBe("2600 ms");
    expect(screen.getByTestId("interview-hold-ms").textContent).toBe("1500 ms");
    expect(screen.getByText("Waiting so far")).toBeTruthy();
    expect(screen.getByTestId("interview-total-turn-ms").textContent).toBe(
      "8650 ms",
    );
    expect(screen.getByTestId("interview-fragments-count").textContent).toBe(
      "2",
    );
    expect(screen.getByTestId("interview-completeness").textContent).toBe(
      "answer",
    );
    expect(screen.getByTestId("interview-patience-stage").textContent).toBe(
      "none",
    );
    expect(screen.getByTestId("interview-turn-gap-ms").textContent).toBe(
      "940 ms",
    );

    expect(screen.getByTestId("interview-node").textContent).toBe("2/3");
    expect(screen.getByTestId("interview-phase").textContent).toBe("asking");
    expect(screen.getByTestId("interview-probe").textContent).toBe("trade_off");
    expect(screen.getByTestId("interview-time-left").textContent).toBe("2:05");
    expect(screen.getByTestId("interview-reason").textContent).toBe(
      "strong_deepen",
    );
    expect(screen.getByTestId("interview-signals").textContent).toBe(
      "2/3 (67%)",
    );

    fireEvent.click(screen.getByRole("button", { name: "End interview" }));
    expect(onEnd).toHaveBeenCalledTimes(1);

    render(
      <InterviewPanel
        state={null}
        endInfo={{ type: "interview_end", turns: 3, nodes_covered: 2 }}
        summaryRows={[
          {
            turn: 1,
            nodeId: "overview",
            probeType: "trade_off",
            coverage: 1,
            answerWords: 18,
          },
        ]}
        canEnd={false}
        onEndInterview={onEnd}
      />,
    );
    expect(screen.getByTestId("interview-summary").textContent).toContain(
      "3 turns across 2 nodes",
    );
    expect(screen.getByText("overview")).toBeTruthy();
    expect(screen.getByText("18")).toBeTruthy();

    render(
      <InterviewPanel
        state={{
          type: "interview_state",
          node_index: 1,
          node_total: 2,
          node_id: "overview",
          phase: "asking",
          probe_state: null,
          probes_used: 0,
          coverage: 0.5,
          signals_hit: 1,
          signals_total: 2,
          time_left_s: 300,
          reason: "partial_probe",
          waiting_for: "answer",
          hold_ms: 2000,
        }}
        endInfo={null}
        summaryRows={[]}
        canEnd={true}
        onEndInterview={onEnd}
      />,
    );
    expect(screen.getByText("Hold applied")).toBeTruthy();
  });
});
