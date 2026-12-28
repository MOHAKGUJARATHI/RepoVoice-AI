import { float32ToInt16LE, PCM_SAMPLE_RATE } from "./pcm";

export interface AudioCaptureSettings {
  noiseSuppression: boolean;
  autoGainControl: boolean;
  echoCancellation: boolean;
}

export const REFERENCE_SENTENCES: readonly string[] = [
  "I parsed the body with express dot JSON before verifying the raw payload.",
  "We compute an HMAC SHA-256 signature over the exact request bytes.",
  "Our auth service issues a short-lived JWT alongside a rotating refresh token.",
  "The dashboard runs a MongoDB aggregation pipeline to group orders by status.",
  "We cache session metadata in Redis with a five-minute TTL to reduce load.",
  "The React useEffect dependency array caused an infinite refetch loop on mount.",
  "We start the API, database, and worker together using Docker Compose locally.",
  "FastAPI dependency injection validates the service token before executing the route handler.",
  "Using async await keeps the Node.js event loop responsive during I/O calls.",
  "We restrict CORS origins in Express middleware to block unauthorized browser requests.",
  "Redis-backed rate limiting protects our login endpoint from brute force traffic spikes.",
  "Idempotent webhooks store each event ID so duplicate deliveries never charge twice.",
];

/** Return reference sentences joined by newlines in order for reference.txt export. */
export function buildReferenceTxt(
  sentences: readonly string[] = REFERENCE_SENTENCES,
): string {
  return `${sentences.join("\n")}\n`;
}

/** Build deterministic clip filename encoding 1-based index and browser audio processing flags. */
export function buildClipFilename(
  oneBasedIndex: number,
  settings: AudioCaptureSettings,
): string {
  const index = String(Math.max(1, Math.floor(oneBasedIndex))).padStart(2, "0");
  const ns = settings.noiseSuppression ? "on" : "off";
  const agc = settings.autoGainControl ? "on" : "off";
  const ec = settings.echoCancellation ? "on" : "off";
  return `clip_${index}__ns-${ns}_agc-${agc}_ec-${ec}.wav`;
}

/** Concatenate multiple Float32 sample chunks into one contiguous buffer. */
export function mergeFloat32Chunks(
  chunks: readonly Float32Array[],
): Float32Array {
  let totalLength = 0;
  for (const chunk of chunks) {
    totalLength += chunk.length;
  }
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

/** Linearly resample mono Float32 PCM from inputRate to outputRate (defaults to 16 kHz). */
export function resampleToTargetRate(
  samples: Float32Array,
  inputRate: number,
  outputRate: number = PCM_SAMPLE_RATE,
): Float32Array {
  if (samples.length === 0 || inputRate <= 0 || inputRate === outputRate) {
    return samples;
  }
  const ratio = inputRate / outputRate;
  const outputLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outputLength);
  for (let i = 0; i < outputLength; i += 1) {
    const srcPos = i * ratio;
    const lo = Math.floor(srcPos);
    const hi = Math.min(lo + 1, samples.length - 1);
    const frac = srcPos - lo;
    const sLo = samples[lo] ?? 0;
    const sHi = samples[hi] ?? sLo;
    out[i] = sLo + (sHi - sLo) * frac;
  }
  return out;
}

/** Wrap raw 16-bit mono little-endian PCM bytes directly in a 44-byte RIFF/WAVE header. */
export function encodePcm16MonoWav(
  pcmBytes: Uint8Array,
  sampleRate: number = PCM_SAMPLE_RATE,
): Uint8Array {
  const dataLength = pcmBytes.byteLength;
  const wav = new Uint8Array(44 + dataLength);
  const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);

  const writeAscii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) {
      wav[offset + i] = text.charCodeAt(i);
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataLength, true);
  writeAscii(8, "WAVE");

  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format = 1
  view.setUint16(22, 1, true); // mono = 1 channel
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate = sampleRate * channels * bytesPerSample
  view.setUint16(32, 2, true); // block align = channels * bytesPerSample
  view.setUint16(34, 16, true); // bits per sample

  writeAscii(36, "data");
  view.setUint32(40, dataLength, true);
  wav.set(pcmBytes, 44);
  return wav;
}

/** Merge multiple raw byte chunks into one contiguous Uint8Array. */
export function mergeByteChunks(chunks: readonly Uint8Array[]): Uint8Array {
  let totalLength = 0;
  for (const chunk of chunks) {
    totalLength += chunk.byteLength;
  }
  const merged = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

/** Encode mono Float32 PCM samples as a 16 kHz 16-bit signed little-endian RIFF/WAVE file. */
export function encodeWav16kMono(
  samples: Float32Array,
  sampleRate: number = PCM_SAMPLE_RATE,
): Uint8Array {
  return encodePcm16MonoWav(float32ToInt16LE(samples), sampleRate);
}
