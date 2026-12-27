import { describe, expect, it } from "vitest";

import { int16LEToFloat32 } from "./pcm";
import {
  buildClipFilename,
  buildReferenceTxt,
  encodePcm16MonoWav,
  encodeWav16kMono,
  REFERENCE_SENTENCES,
} from "./wav";

function readAscii(bytes: Uint8Array, offset: number, length: number): string {
  return String.fromCharCode(...bytes.slice(offset, offset + length));
}

describe("wav helpers", () => {
  it("encodes valid 16 kHz mono 16-bit PCM RIFF/WAVE header and round-trips samples", () => {
    const input = new Float32Array([0, 0.5, -0.5, 1, -1, 0.25]);
    const wav = encodeWav16kMono(input, 16000);
    const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);

    expect(wav.byteLength).toBe(44 + input.length * 2);
    expect(readAscii(wav, 0, 4)).toBe("RIFF");
    expect(view.getUint32(4, true)).toBe(36 + input.length * 2);
    expect(readAscii(wav, 8, 4)).toBe("WAVE");
    expect(readAscii(wav, 12, 4)).toBe("fmt ");
    expect(view.getUint32(16, true)).toBe(16);
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint32(28, true)).toBe(32000);
    expect(view.getUint16(32, true)).toBe(2);
    expect(view.getUint16(34, true)).toBe(16);
    expect(readAscii(wav, 36, 4)).toBe("data");
    expect(view.getUint32(40, true)).toBe(input.length * 2);

    const decoded = int16LEToFloat32(wav.slice(44));
    expect(decoded.length).toBe(input.length);
    for (let i = 0; i < input.length; i += 1) {
      expect(decoded[i]).toBeCloseTo(input[i] ?? 0, 3);
    }
  });

  it("builds deterministic clip filenames encoding capture toggles", () => {
    expect(
      buildClipFilename(1, {
        noiseSuppression: true,
        autoGainControl: false,
        echoCancellation: true,
      }),
    ).toBe("clip_01__ns-on_agc-off_ec-on.wav");

    expect(
      buildClipFilename(12, {
        noiseSuppression: false,
        autoGainControl: false,
        echoCancellation: false,
      }),
    ).toBe("clip_12__ns-off_agc-off_ec-off.wav");
  });

  it("provides 12 reference sentences between 8 and 20 words each", () => {
    expect(REFERENCE_SENTENCES).toHaveLength(12);
    for (const sentence of REFERENCE_SENTENCES) {
      const words = sentence.trim().split(/\s+/);
      expect(words.length).toBeGreaterThanOrEqual(8);
      expect(words.length).toBeLessThanOrEqual(20);
    }
    const txtLines = buildReferenceTxt().trim().split("\n");
    expect(txtLines).toEqual([...REFERENCE_SENTENCES]);
  });

  it("wraps exact raw PCM bytes in a 16-bit mono WAV header without altering samples", () => {
    const raw = new Uint8Array([0x12, 0x34, 0xfe, 0xff, 0x00, 0x80]);
    const wav = encodePcm16MonoWav(raw, 24000);
    const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
    expect(wav.byteLength).toBe(44 + raw.byteLength);
    expect(view.getUint32(24, true)).toBe(24000);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint16(34, true)).toBe(16);
    expect(Array.from(wav.slice(44))).toEqual(Array.from(raw));
  });
});
