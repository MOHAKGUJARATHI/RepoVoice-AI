export const PCM_SAMPLE_RATE = 16000;
export const PCM_FRAME_DURATION_MS = 20;
export const PCM_FRAME_SAMPLES =
  (PCM_SAMPLE_RATE * PCM_FRAME_DURATION_MS) / 1000; // 320
export const PCM_FRAME_BYTES = PCM_FRAME_SAMPLES * 2; // 640 bytes (s16le mono)

/** Convert normalized Float32 PCM samples (-1..1) into signed 16-bit little-endian bytes. */
export function float32ToInt16LE(samples: Float32Array): Uint8Array {
  const out = new Uint8Array(samples.length * 2);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let i = 0; i < samples.length; i += 1) {
    const raw = samples[i] ?? 0;
    const clamped = Math.max(-1, Math.min(1, raw));
    const int16 =
      clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(i * 2, int16, true);
  }
  return out;
}

/** Convert signed 16-bit little-endian PCM bytes into normalized Float32 samples (-1..1). */
export function int16LEToFloat32(bytes: Uint8Array): Float32Array {
  const sampleCount = Math.floor(bytes.byteLength / 2);
  const out = new Float32Array(sampleCount);
  const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2);
  for (let i = 0; i < sampleCount; i += 1) {
    const int16 = view.getInt16(i * 2, true);
    out[i] = int16 < 0 ? int16 / 0x8000 : int16 / 0x7fff;
  }
  return out;
}

/** Buffers Float32 mic samples and emits fixed 20 ms (640-byte) s16le PCM frames. */
export class PcmFramer {
  private pending: Uint8Array = new Uint8Array(0);
  private readonly frameBytes: number;

  constructor(frameBytes: number = PCM_FRAME_BYTES) {
    this.frameBytes = frameBytes;
  }

  /** Append Float32 samples and return all complete framed PCM chunks. */
  push(samples: Float32Array): Uint8Array[] {
    if (samples.length === 0) {
      return [];
    }
    const incoming = float32ToInt16LE(samples);
    const merged = new Uint8Array(this.pending.length + incoming.length);
    merged.set(this.pending, 0);
    merged.set(incoming, this.pending.length);

    const frames: Uint8Array[] = [];
    let offset = 0;
    while (offset + this.frameBytes <= merged.length) {
      frames.push(merged.slice(offset, offset + this.frameBytes));
      offset += this.frameBytes;
    }
    this.pending = merged.slice(offset);
    return frames;
  }

  /** Emit any trailing samples padded with zeros to a full frame, then clear buffer. */
  flush(): Uint8Array[] {
    if (this.pending.length === 0) {
      return [];
    }
    const padded = new Uint8Array(this.frameBytes);
    padded.set(this.pending, 0);
    this.pending = new Uint8Array(0);
    return [padded];
  }

  /** Clear any buffered partial frame samples. */
  reset(): void {
    this.pending = new Uint8Array(0);
  }
}

/**
 * Buffers any trailing odd byte across incoming s16le PCM frames so misaligned
 * network/provider chunks can never shift subsequent 16-bit samples.
 */
export class PcmSampleAligner {
  private carry: number | null = null;
  private oddFrames = 0;
  private droppedBytes = 0;

  /** Align bytes to even 2-byte sample boundaries, carrying any trailing odd byte. */
  push(bytes: Uint8Array): Uint8Array {
    if (bytes.byteLength === 0) {
      return new Uint8Array(0);
    }
    if (bytes.byteLength % 2 === 1) {
      this.oddFrames += 1;
    }
    const totalLen = bytes.byteLength + (this.carry !== null ? 1 : 0);
    const evenLen = totalLen & ~1;
    const merged = new Uint8Array(totalLen);
    let offset = 0;
    if (this.carry !== null) {
      merged[0] = this.carry;
      offset = 1;
    }
    merged.set(bytes, offset);

    if (evenLen === totalLen) {
      this.carry = null;
      return merged;
    }
    this.carry = merged[totalLen - 1] ?? null;
    return merged.slice(0, evenLen);
  }

  getOddFrameCount(): number {
    return this.oddFrames;
  }

  getDroppedByteCount(): number {
    return this.droppedBytes;
  }

  /** Drop any dangling odd byte at end of turn and return number of bytes dropped. */
  flush(): number {
    if (this.carry === null) {
      return 0;
    }
    this.carry = null;
    this.droppedBytes += 1;
    return 1;
  }

  /** Reset carry byte and counters for a new turn. */
  reset(): void {
    this.carry = null;
    this.oddFrames = 0;
    this.droppedBytes = 0;
  }
}
