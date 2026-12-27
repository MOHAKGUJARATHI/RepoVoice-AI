import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { TestClipRecorder } from "./TestClipRecorder";
import { REFERENCE_SENTENCES } from "./voice/wav";

afterEach(() => {
  cleanup();
});

describe("TestClipRecorder", () => {
  it("expands panel, downloads reference.txt, and records/saves a local WAV clip", async () => {
    const stopMock = vi.fn(() =>
      Promise.resolve({
        samples: new Float32Array(1600),
        sampleRate: 16000,
      }),
    );
    const startRecorder = vi.fn(() => Promise.resolve({ stop: stopMock }));
    const triggerDownload = vi.fn();

    render(
      <TestClipRecorder
        audioSettings={{
          noiseSuppression: true,
          autoGainControl: false,
          echoCancellation: true,
        }}
        startRecorder={startRecorder}
        triggerDownload={triggerDownload}
      />,
    );

    const toggle = screen.getByRole("button", { name: /Record test clips/i });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(
      screen.queryByRole("button", { name: "Download reference.txt" }),
    ).not.toBeInTheDocument();

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getAllByRole("listitem")).toHaveLength(
      REFERENCE_SENTENCES.length,
    );

    fireEvent.click(
      screen.getByRole("button", { name: "Download reference.txt" }),
    );
    expect(triggerDownload).toHaveBeenCalledWith(
      "reference.txt",
      expect.any(Blob),
    );

    fireEvent.click(screen.getByRole("button", { name: "Record clip 01" }));
    await waitFor(() => {
      expect(startRecorder).toHaveBeenCalledWith({
        noiseSuppression: true,
        autoGainControl: false,
        echoCancellation: true,
      });
    });

    fireEvent.click(screen.getByRole("button", { name: "Stop clip 01" }));
    await waitFor(() => {
      expect(stopMock).toHaveBeenCalledTimes(1);
      expect(triggerDownload).toHaveBeenCalledWith(
        "clip_01__ns-on_agc-off_ec-on.wav",
        expect.any(Blob),
      );
      expect(
        screen.getByText(/clip_01__ns-on_agc-off_ec-on\.wav/i),
      ).toBeInTheDocument();
    });
  });
});
