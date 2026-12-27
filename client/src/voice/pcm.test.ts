import { describe, expect, it } from "vitest";

import {
  PCM_FRAME_BYTES,
  PCM_FRAME_SAMPLES,
  PcmFramer,
  PcmSampleAligner,
  float32ToInt16LE,
  int16LEToFloat32,
} from "./pcm";

describe("pcm", () => {
  it("round-trips Float32 samples through Int16 little-endian and clamps extremes", () => {
    const input = new Float32Array([0, 0.5, -0.5, 1, -1, 1.5, -1.5]);
    const bytes = float32ToInt16LE(input);
    expect(bytes.byteLength).toBe(input.length * 2);

    const decoded = int16LEToFloat32(bytes);
    expect(decoded.length).toBe(input.length);
    expect(decoded[0]).toBeCloseTo(0, 4);
    expect(decoded[1]).toBeCloseTo(0.5, 3);
    expect(decoded[2]).toBeCloseTo(-0.5, 3);
    expect(decoded[3]).toBeCloseTo(1, 3);
    expect(decoded[4]).toBeCloseTo(-1, 3);
    expect(decoded[5]).toBeCloseTo(1, 3);
    expect(decoded[6]).toBeCloseTo(-1, 3);
  });

  it("frames arbitrary chunks into 20 ms (320 samples = 640 bytes) PCM frames", () => {
    const framer = new PcmFramer();
    const part1 = new Float32Array(200).fill(0.25);
    const part2 = new Float32Array(500).fill(-0.25);

    expect(framer.push(part1)).toEqual([]);
    const frames = framer.push(part2);
    expect(frames).toHaveLength(2);
    expect(frames[0]?.byteLength).toBe(PCM_FRAME_BYTES);
    expect(frames[1]?.byteLength).toBe(PCM_FRAME_BYTES);

    // Remaining 700 - 640 = 60 samples zero-padded on flush.
    const flushed = framer.flush();
    expect(flushed).toHaveLength(1);
    expect(flushed[0]?.byteLength).toBe(PCM_FRAME_SAMPLES * 2);
    expect(framer.flush()).toEqual([]);
  });

  it("clears buffered samples on reset", () => {
    const framer = new PcmFramer();
    framer.push(new Float32Array(100));
    framer.reset();
    expect(framer.flush()).toEqual([]);
  });
});

describe("PcmSampleAligner", () => {
  it("carries trailing odd bytes across frames and drops dangling byte on flush", () => {
    const aligner = new PcmSampleAligner();
    const out1 = aligner.push(new Uint8Array([1, 2, 3]));
    expect(Array.from(out1)).toEqual([1, 2]);
    const out2 = aligner.push(new Uint8Array([4, 5, 6]));
    expect(Array.from(out2)).toEqual([3, 4, 5, 6]);
    expect(aligner.getOddFrameCount()).toBe(2);
    expect(aligner.flush()).toBe(0);

    expect(Array.from(aligner.push(new Uint8Array([9])))).toEqual([]);
    expect(aligner.flush()).toBe(1);
    expect(aligner.getDroppedByteCount()).toBe(1);
    expect(Array.from(aligner.push(new Uint8Array()))).toEqual([]);
  });
});
