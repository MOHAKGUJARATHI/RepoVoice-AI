import { int16LEToFloat32, PcmSampleAligner } from "./pcm";

export interface AudioBufferLike {
  readonly duration: number;
  getChannelData(channel: number): Float32Array;
}

export interface AudioBufferSourceNodeLike {
  buffer: AudioBufferLike | null;
  onended: (() => void) | null;
  connect(destination: unknown): void;
  start(when?: number): void;
  stop(): void;
}

export interface AudioContextLike {
  readonly currentTime: number;
  readonly sampleRate: number;
  readonly destination: unknown;
  readonly state: string;
  createBuffer(
    numberOfChannels: number,
    length: number,
    sampleRate: number,
  ): AudioBufferLike;
  createBufferSource(): AudioBufferSourceNodeLike;
  resume(): Promise<void>;
  close(): Promise<void>;
}

export interface PcmPlayerOptions {
  defaultSampleRate?: number;
  startBufferMs?: number;
  createContext?: (sampleRate: number) => AudioContextLike;
  now?: () => number;
  onFirstPlaybackStart?: (wallMs: number) => void;
  onGapPlaybackStart?: (prevEndWallMs: number, newStartWallMs: number) => void;
  onQueueDrained?: () => void;
}

export const DEFAULT_PLAYBACK_SAMPLE_RATE = 16000;
export const DEFAULT_START_BUFFER_MS = 60;
export const ADAPTIVE_BUFFER_STEP_MS = 60;
export const MAX_START_BUFFER_MS = 300;
export const UNDERRUN_GAP_MS = 20;

/**
 * Raise start buffer by 60 ms (capped at 300 ms) after any turn with an underrun.
 * Never lowers the buffer within a session.
 */
export function nextAdaptiveStartBufferMs(
  currentMs: number,
  underrunCount: number,
): number {
  if (underrunCount <= 0) {
    return currentMs;
  }
  return Math.min(MAX_START_BUFFER_MS, currentMs + ADAPTIVE_BUFFER_STEP_MS);
}

/**
 * Gapless linear16 mono PCM player using scheduled AudioBufferSourceNodes
 * on a single continuous Web Audio timeline.
 */
export class PcmPlayer {
  private readonly createContext: (sampleRate: number) => AudioContextLike;
  private readonly now: () => number;
  private readonly onFirstPlaybackStart: ((wallMs: number) => void) | undefined;
  private readonly onGapPlaybackStart:
    ((prevEndWallMs: number, newStartWallMs: number) => void) | undefined;
  private readonly onQueueDrained: (() => void) | undefined;

  private ctx: AudioContextLike | null = null;
  private sampleRate: number;
  private startBufferMs: number;
  private nextStartTime = 0;
  private lastScheduledEndWallMs: number | null = null;
  private hasPlayedInTurn = false;
  private firstPlaybackStartMs: number | null = null;
  private postGapStartMs: number | null = null;
  private lastGapPrevEndMs: number | null = null;
  private playedSecondsTotal = 0;
  private underrunCount = 0;
  private readonly aligner = new PcmSampleAligner();
  private activeSources: Set<AudioBufferSourceNodeLike> = new Set();

  constructor(options: PcmPlayerOptions = {}) {
    this.sampleRate = options.defaultSampleRate ?? DEFAULT_PLAYBACK_SAMPLE_RATE;
    this.startBufferMs = Math.max(
      0,
      options.startBufferMs ?? DEFAULT_START_BUFFER_MS,
    );
    this.createContext =
      options.createContext ??
      ((rate) =>
        new AudioContext({ sampleRate: rate }) as unknown as AudioContextLike);
    this.now = options.now ?? (() => performance.now());
    this.onFirstPlaybackStart = options.onFirstPlaybackStart;
    this.onGapPlaybackStart = options.onGapPlaybackStart;
    this.onQueueDrained = options.onQueueDrained;
  }

  private ensureContext(): AudioContextLike {
    if (this.ctx === null || this.ctx.sampleRate !== this.sampleRate) {
      if (this.ctx !== null) {
        void this.ctx.close();
      }
      this.ctx = this.createContext(this.sampleRate);
      this.nextStartTime = 0;
    }
    return this.ctx;
  }

  async unlock(): Promise<void> {
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
  }

  configure(sampleRate: number, startBufferMs?: number): void {
    this.sampleRate = sampleRate;
    if (startBufferMs !== undefined) {
      this.startBufferMs = Math.max(0, startBufferMs);
    }
    this.ensureContext();
    this.resetTurn();
  }

  setStartBufferMs(startBufferMs: number): void {
    this.startBufferMs = Math.max(0, startBufferMs);
  }

  getStartBufferMs(): number {
    return this.startBufferMs;
  }

  getUnderrunCount(): number {
    return this.underrunCount;
  }

  getOddFrameCount(): number {
    return this.aligner.getOddFrameCount();
  }

  /** Schedule one raw linear16 mono PCM chunk onto the continuous playback timeline. */
  enqueue(pcmBytes: Uint8Array): void {
    const aligned = this.aligner.push(pcmBytes);
    const samples = int16LEToFloat32(aligned);
    if (samples.length === 0) {
      return;
    }
    const ctx = this.ensureContext();
    const buffer = ctx.createBuffer(1, samples.length, this.sampleRate);
    buffer.getChannelData(0).set(samples);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    const nowWallMs = this.now();
    const currentAudioTime = ctx.currentTime;
    const prevNextStartTime = this.nextStartTime;
    const isGap = prevNextStartTime <= currentAudioTime;
    const startOffsetS = isGap
      ? this.startBufferMs / 1000
      : prevNextStartTime - currentAudioTime;
    const startTime = currentAudioTime + startOffsetS;

    if (this.hasPlayedInTurn) {
      const scheduledInPast = prevNextStartTime < currentAudioTime;
      const gapMs = (startTime - prevNextStartTime) * 1000;
      if (scheduledInPast || gapMs > UNDERRUN_GAP_MS) {
        this.underrunCount += 1;
      }
    }

    if (isGap) {
      const estimatedStartWallMs = nowWallMs + startOffsetS * 1000;
      if (!this.hasPlayedInTurn) {
        this.hasPlayedInTurn = true;
        this.firstPlaybackStartMs = estimatedStartWallMs;
        this.onFirstPlaybackStart?.(estimatedStartWallMs);
      } else {
        const prevEnd = this.lastScheduledEndWallMs ?? nowWallMs;
        this.lastGapPrevEndMs = prevEnd;
        this.postGapStartMs = estimatedStartWallMs;
        this.onGapPlaybackStart?.(prevEnd, estimatedStartWallMs);
      }
    }

    this.nextStartTime = startTime + buffer.duration;
    this.lastScheduledEndWallMs =
      nowWallMs + Math.max(0, (this.nextStartTime - currentAudioTime) * 1000);
    this.playedSecondsTotal += buffer.duration;

    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
      if (this.activeSources.size === 0) {
        this.onQueueDrained?.();
      }
    };
    source.start(startTime);
  }

  /** Immediately stop all scheduled sources and flush pending playback timeline. */
  stop(): void {
    for (const source of this.activeSources) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Source may have already finished naturally.
      }
    }
    this.activeSources.clear();
    this.nextStartTime = 0;
    this.aligner.flush();
  }

  isPlaying(): boolean {
    if (this.activeSources.size > 0) {
      return true;
    }
    return this.ctx !== null && this.ctx.currentTime < this.nextStartTime;
  }

  playedSeconds(): number {
    return this.playedSecondsTotal;
  }

  getFirstPlaybackStartMs(): number | null {
    return this.firstPlaybackStartMs;
  }

  getPostGapPlaybackStartMs(): number | null {
    return this.postGapStartMs;
  }

  getLastGapPrevEndMs(): number | null {
    return this.lastGapPrevEndMs;
  }

  resetTurn(): void {
    this.hasPlayedInTurn = false;
    this.firstPlaybackStartMs = null;
    this.postGapStartMs = null;
    this.lastGapPrevEndMs = null;
    this.lastScheduledEndWallMs = null;
    this.playedSecondsTotal = 0;
    this.underrunCount = 0;
    this.aligner.reset();
  }

  async dispose(): Promise<void> {
    this.stop();
    const ctx = this.ctx;
    this.ctx = null;
    if (ctx !== null) {
      await ctx.close();
    }
  }
}
