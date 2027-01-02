import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { CONSENT_TEXT } from "./lobby/api";
import { LobbyPage } from "./LobbyPage";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("LobbyPage", () => {
  afterEach(() => {
    cleanup();
  });

  it("runs scan -> consent gating -> progress polling -> done summary -> start interview", async () => {
    let pollCalls = 0;
    const onStart = vi.fn();
    const fakeFetch = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/dev/scan-resume")) {
          return jsonResponse({
            repo_candidates: [
              {
                url: "https://github.com/octocat/demo-repo",
                source: "annotation",
                page: 1,
              },
            ],
            filtered_out: [],
            page_count: 1,
            char_count: 120,
          });
        }
        if (url.endsWith("/dev/build-jobs") && init?.method === "POST") {
          return jsonResponse({ job_id: "job-123" }, 202);
        }
        if (url.endsWith("/dev/build-jobs/job-123")) {
          pollCalls += 1;
          if (pollCalls === 1) {
            return jsonResponse({
              job_id: "job-123",
              status: "running",
              stage: "generating_nodes",
              stage_done: 2,
              stage_total: 5,
              stage_timings: {},
              elapsed_s: 1.5,
              error_code: null,
              fallback_reason: null,
              mode: null,
              project_name: null,
              node_count: 0,
              topics: [],
              warnings: [],
              cross_check: [],
              stats: null,
            });
          }
          return jsonResponse({
            job_id: "job-123",
            status: "done",
            stage: "done",
            stage_done: 1,
            stage_total: 1,
            stage_timings: { scanning_resume: 0.2 },
            elapsed_s: 3.1,
            error_code: null,
            fallback_reason: "clone_failed",
            mode: "resume_only",
            project_name: "Demo Project",
            node_count: 2,
            topics: ["JWT Verification", "Rate Limiting"],
            warnings: [
              {
                path: "src/config.js",
                rule: "api_key",
                severity: "LOW",
                line: 12,
              },
            ],
            cross_check: [],
            stats: { llm_calls: 0 },
          });
        }
        if (url.endsWith("/dev/interview-sessions")) {
          return jsonResponse({ session_id: "sess-abc", expires_in_s: 7200 });
        }
        return jsonResponse({ detail: "unexpected" }, 404);
      },
    );

    render(
      <LobbyPage
        apiBaseUrl="http://127.0.0.1:8000"
        showDevReplay={true}
        fetchFn={fakeFetch}
        onStartInterview={onStart}
      />,
    );

    const fileInput = screen.getByLabelText("Resume PDF");
    const pdf = new File(["%PDF-1.4 demo"], "resume.pdf", {
      type: "application/pdf",
    });
    fireEvent.change(fileInput, { target: { files: [pdf] } });

    await waitFor(() => {
      expect(screen.getByTestId("repo-confirm-card")).toBeTruthy();
    });
    expect(
      screen.getByText("https://github.com/octocat/demo-repo"),
    ).toBeTruthy();
    expect(
      screen.getByText("No repository, interview me on my resume"),
    ).toBeTruthy();

    // Consent gating: Prepare button disabled until exact consent checkbox checked.
    const prepareBtn = screen.getByRole("button", {
      name: "Prepare my interview",
    });
    expect((prepareBtn as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(CONSENT_TEXT)).toBeTruthy();

    fireEvent.click(screen.getByText(CONSENT_TEXT));
    expect((prepareBtn as HTMLButtonElement).disabled).toBe(false);

    fireEvent.click(prepareBtn);

    await waitFor(() => {
      expect(screen.getByTestId("lobby-stage-label").textContent).toBe(
        "writing question 2 of 5",
      );
    });

    await waitFor(
      () => {
        expect(screen.getByTestId("lobby-done")).toBeTruthy();
      },
      { timeout: 3000 },
    );

    expect(screen.getByTestId("lobby-mode").textContent).toBe("Resume-based");
    expect(
      screen.getByText(
        "Your repository is private or not found, so we'll focus on your resume.",
      ),
    ).toBeTruthy();
    expect(screen.getByTestId("lobby-topics").textContent).toContain(
      "JWT Verification",
    );
    expect(
      screen.getByText(
        "Something in src/config.js:12 looks like a secret. Rotate it if it is real.",
      ),
    ).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Start interview" }));
    await waitFor(() => {
      expect(onStart).toHaveBeenCalledWith("sess-abc", "headphones");
    });
  });

  it("shows plain error message and Retry button on failed build job", async () => {
    const fakeFetch = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/dev/scan-resume")) {
          return jsonResponse({
            repo_candidates: [],
            filtered_out: [],
            page_count: 1,
            char_count: 100,
          });
        }
        if (url.endsWith("/dev/build-jobs") && init?.method === "POST") {
          return jsonResponse({ detail: "queue_full" }, 429);
        }
        return jsonResponse({}, 404);
      },
    );

    render(
      <LobbyPage
        apiBaseUrl="http://127.0.0.1:8000"
        showDevReplay={false}
        fetchFn={fakeFetch}
        onStartInterview={vi.fn()}
      />,
    );

    fireEvent.change(screen.getByLabelText("Resume PDF"), {
      target: {
        files: [new File(["%PDF-1.4"], "r.pdf", { type: "application/pdf" })],
      },
    });
    await waitFor(() => {
      expect(screen.getByTestId("repo-confirm-card")).toBeTruthy();
    });
    fireEvent.click(screen.getByText(CONSENT_TEXT));
    fireEvent.click(
      screen.getByRole("button", { name: "Prepare my interview" }),
    );

    await waitFor(() => {
      expect(screen.getByTestId("lobby-error").textContent).toContain(
        "The interview builder is busy right now.",
      );
    });
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(screen.queryByTestId("lobby-error")).toBeNull();
  });
});
