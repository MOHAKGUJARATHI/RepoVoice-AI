import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  DevVoicePage,
  type CaptureLike,
  type PlayerLike,
  type SocketLike,
} from "./DevVoicePage";
import type { VoiceSocketOptions } from "./voice/socket";

afterEach(() => {
  cleanup();
});

describe("DevVoicePage", () => {
  it("renders controls, headphones reminder, and wires Start to fakes", async () => {
    let socketOpts: VoiceSocketOptions | null = null;
    let capturedOpts: Record<string, unknown> | null = null;
    const fakeSocket: SocketLike = {
      connect: vi.fn(() => Promise.resolve()),
      sendAudio: vi.fn(),
      sendEndOfSpeech: vi.fn(),
      sendBargeIn: vi.fn(),
      close: vi.fn(),
    };
    const fakeCapture: CaptureLike = {
      start: vi.fn(() => Promise.resolve()),
      setRedemptionMs: vi.fn(),
      stop: vi.fn(() => Promise.resolve()),
    };
    const fakePlayer: PlayerLike = {
      unlock: vi.fn(() => Promise.resolve()),
      configure: vi.fn(),
      setStartBufferMs: vi.fn(),
      enqueue: vi.fn(),
      stop: vi.fn(),
      isPlaying: () => false,
      getFirstPlaybackStartMs: () => 1950,
      getPostGapPlaybackStartMs: () => null,
      getLastGapPrevEndMs: () => null,
      getUnderrunCount: () => 1,
      playedSeconds: () => 1.25,
      resetTurn: vi.fn(),
      dispose: vi.fn(() => Promise.resolve()),
    };
    const triggerDownload = vi.fn();

    render(
      <DevVoicePage
        createSocket={(opts) => {
          socketOpts = opts;
          return fakeSocket;
        }}
        createCapture={(opts) => {
          capturedOpts = opts as unknown as Record<string, unknown>;
          return fakeCapture;
        }}
        createPlayer={() => fakePlayer}
        triggerDownload={triggerDownload}
      />,
    );

    expect(
      screen.getByText(/keeps browser audio processing off/i),
    ).toBeInTheDocument();
    expect(screen.getByTestId("voice-status")).toHaveTextContent(
      "disconnected",
    );

    const modeSelect = screen.getByLabelText("Audio mode");
    const nsBox = screen.getByLabelText("noiseSuppression");
    const agcBox = screen.getByLabelText("autoGainControl");
    const ecBox = screen.getByLabelText("echoCancellation");
    expect(modeSelect).toHaveValue("headphones");
    expect(screen.getByTestId("audio-mode-label")).toHaveTextContent(
      "Headphones (barge-in 200 ms)",
    );
    expect(nsBox).not.toBeChecked();
    expect(agcBox).not.toBeChecked();
    expect(ecBox).not.toBeChecked();

    fireEvent.change(modeSelect, { target: { value: "speakers" } });
    expect(ecBox).toBeChecked();
    expect(nsBox).not.toBeChecked();
    expect(agcBox).not.toBeChecked();
    expect(screen.getByTestId("audio-mode-label")).toHaveTextContent(
      "Speakers (barge-in 350 ms)",
    );

    fireEvent.click(agcBox);
    expect(agcBox).toBeChecked();
    expect(screen.getByTestId("audio-mode-label")).toHaveTextContent(
      "Custom (barge-in 350 ms)",
    );

    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    await waitFor(() => {
      expect(fakePlayer.unlock).toHaveBeenCalledTimes(1);
      expect(fakeCapture.start).toHaveBeenCalledTimes(1);
      expect(fakeSocket.connect).toHaveBeenCalledTimes(1);
    });

    expect(capturedOpts).toMatchObject({
      bargeInMs: 350,
      noiseSuppression: false,
      autoGainControl: true,
      echoCancellation: true,
    });

    act(() => {
      socketOpts?.onMessage({ type: "status", state: "listening" });
      socketOpts?.onMessage({
        type: "transcript",
        text: "testing mic",
        final: false,
      });
      socketOpts?.onMessage({
        type: "reply_chunk",
        text: "Okay.",
        state: "CLARIFY",
        kind: "opener",
      });
      socketOpts?.onMessage({
        type: "latency_question",
        first_question_audio_ms: 1720,
        debug: {
          opener: {
            chunk_ready: 1,
            sent_to_tts: 2,
            tts_first_byte: 300,
            tts_done: 700,
          },
          question: {
            chunk_ready: 400,
            sent_to_tts: 401,
            tts_first_byte: 720,
            tts_done: null,
          },
        },
      });
      socketOpts?.onAudio(new Uint8Array([1, 2, 3, 4]));
      socketOpts?.onMessage({ type: "warning", code: "tts_fallback" });
      socketOpts?.onMessage({ type: "audio_end" });
      socketOpts?.onClose?.(1006, "abnormal");
    });

    expect(screen.getByTestId("voice-status")).toHaveTextContent(
      "disconnected",
    );
    expect(screen.getByText("testing mic")).toBeInTheDocument();
    expect(screen.getByText("Okay.")).toBeInTheDocument();
    expect(screen.getByText("1720 ms")).toBeInTheDocument();
    expect(screen.getByTestId("timing-debug")).toHaveTextContent(
      '"sent_to_tts":401',
    );
    expect(screen.getByTestId("diagnostic-events")).toHaveTextContent(
      /WARNING: tts_fallback/,
    );

    const saveWavBtn = screen.getByRole("button", {
      name: "Save last reply as WAV",
    });
    expect(saveWavBtn).toBeEnabled();
    fireEvent.click(saveWavBtn);
    expect(triggerDownload).toHaveBeenCalledWith(
      "last_reply.wav",
      expect.any(Blob),
    );

    fireEvent.click(screen.getByRole("button", { name: /Audio diagnostics/i }));
    const grid = screen.getByTestId("audio-diagnostics-grid");
    expect(grid).toHaveTextContent("120 ms"); // adaptive buffer raised from 60 -> 120 ms
    expect(grid).toHaveTextContent("code=1006 reason=abnormal");

    expect(screen.queryByRole("button", { name: "Stop" })).toBeDisabled();
  });

  it("shows a friendly error when microphone permission is denied", async () => {
    const fakePlayer: PlayerLike = {
      unlock: vi.fn(() => Promise.resolve()),
      configure: vi.fn(),
      setStartBufferMs: vi.fn(),
      enqueue: vi.fn(),
      stop: vi.fn(),
      isPlaying: () => false,
      getFirstPlaybackStartMs: () => null,
      getPostGapPlaybackStartMs: () => null,
      getLastGapPrevEndMs: () => null,
      resetTurn: vi.fn(),
      dispose: vi.fn(() => Promise.resolve()),
    };
    const deniedCapture: CaptureLike = {
      start: vi.fn(() =>
        Promise.reject(
          new Error("Microphone permission denied. Allow mic access."),
        ),
      ),
      setRedemptionMs: vi.fn(),
      stop: vi.fn(() => Promise.resolve()),
    };

    render(
      <DevVoicePage
        createCapture={() => deniedCapture}
        createPlayer={() => fakePlayer}
        createSocket={() => ({
          connect: vi.fn(() => Promise.resolve()),
          sendAudio: vi.fn(),
          sendEndOfSpeech: vi.fn(),
          sendBargeIn: vi.fn(),
          close: vi.fn(),
        })}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Start" }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        /Microphone permission denied/i,
      );
      expect(screen.getByTestId("voice-status")).toHaveTextContent("error");
    });
  });
});
