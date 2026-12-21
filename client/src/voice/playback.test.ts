import { describe, expect, it, vi } from "vitest";

import { float32ToInt16LE } from "./pcm";
import {
  PcmPlayer,
  type AudioBufferLike,
  type AudioBufferSourceNodeLike,
  type AudioContextLike,
} from "./playback";

class FakeSource implements AudioBufferSourceNodeLike {
  buffer: AudioBufferLike | null = null;
  onended: (() => void) | null = null;
  startedAt: number | null = null;
  stopped = false;

  connect(): void {
    // no-op
  }

  start(when = 0): void {
    this.startedAt = when;
  }

  stop(): void {
    this.stopped = true;
  }
}

class FakeAudioContext implements AudioContextLike {
  currentTime = 0;
  readonly sampleRate: number;
  readonly destination = {};
  state = "running";
  sources: FakeSource[] = [];
  closed = false;

  constructor(sampleRate: number) {
    this.sampleRate = sampleRate;
  }

  createBuffer(
    _channels: number,
    length: number,
    sampleRate: number,
  ): AudioBufferLike {
    const data = new Float32Array(length);
    return {
      duration: length / sampleRate,
      getChannelData: () => data,
    };
  }

  createBufferSource(): AudioBufferSourceNodeLike {
    const src = new FakeSource();
    this.sources.push(src);
    return src;
  }

  resume(): Promise<void> {
    this.state = "running";
    return Promise.resolve();
  }

  close(): Promise<void> {
    this.closed = true;
    return Promise.resolve();
  }
}

describe("PcmPlayer", () => {
  it("schedules chunks continuously, detects gaps, and clears on stop()", () => {
    let wallNow = 1000;
    const contexts: FakeAudioContext[] = [];
    const onFirst = vi.fn();
    const onGap = vi.fn();

    const player = new PcmPlayer({
      defaultSampleRate: 16000,
      startBufferMs: 60,
      createContext: (sr) => {
        const ctx = new FakeAudioContext(sr);
        contexts.push(ctx);
        return ctx;
      },
      now: () => wallNow,
      onFirstPlaybackStart: onFirst,
      onGapPlaybackStart: onGap,
    });

    // 1600 samples = 0.1 s at 16 kHz
    const chunk = float32ToInt16LE(new Float32Array(1600).fill(0.1));
    player.enqueue(chunk);
    const fakeCtx = contexts[0];
    if (!fakeCtx) {
      throw new Error("Expected FakeAudioContext to be created");
    }
    expect(fakeCtx.sources[0]?.startedAt).toBeCloseTo(0.06, 4);
    expect(onFirst).toHaveBeenCalledWith(1060);
    expect(player.isPlaying()).toBe(true);

    // Enqueue immediately -> continuous timeline, no gap.
    player.enqueue(chunk);
    expect(fakeCtx.sources[1]?.startedAt).toBeCloseTo(0.16, 4);
    expect(onGap).not.toHaveBeenCalled();
    expect(player.playedSeconds()).toBeCloseTo(0.2, 4);

    // Advance past scheduled audio -> next chunk triggers gap callback.
    fakeCtx.currentTime = 0.5;
    wallNow = 1500;
    player.enqueue(chunk);
    expect(onGap).toHaveBeenCalledTimes(1);
    expect(fakeCtx.sources[2]?.startedAt).toBeCloseTo(0.56, 4);

    // stop() halts all scheduled sources and clears playing state.
    player.stop();
    expect(fakeCtx.sources.every((s) => s.stopped)).toBe(true);
    expect(player.isPlaying()).toBe(false);
  });
});
