import { MicVAD } from "@ricky0123/vad-web";

import { BargeInController, DEFAULT_BARGE_IN_MS } from "./bargein";
import { PCM_FRAME_DURATION_MS, PcmFramer } from "./pcm";

export const DEFAULT_REDEMPTION_MS = 350;
export const PRE_ROLL_MS = 250;
const PRE_ROLL_MAX_FRAMES = Math.ceil(PRE_ROLL_MS / PCM_FRAME_DURATION_MS); // 13 * 20 ms = 260 ms

export interface VadLike {
  start(): Promise<void>;
  pause(): Promise<void>;
  destroy(): Promise<void>;
  setOptions(update: { redemptionMs?: number }): void;
}

export interface VadFactoryOptions {
  stream: MediaStream;
  redemptionMs: number;
  onFrameProcessed: (frame: Float32Array, isSpeechLikely: boolean) => void;
  onSpeechStart: () => void;
  onSpeechEnd: () => void;
  onVADMisfire: () => void;
}

export interface VoiceCaptureOptions {
  redemptionMs?: number;
  bargeInMs?: number;
  echoCancellation?: boolean;
  noiseSuppression?: boolean;
  autoGainControl?: boolean;
  isAiPlaying: () => boolean;
  onAudioFrame: (frame: Uint8Array) => void;
  onSpeechStart?: () => void;
  onEndOfSpeech: (sentAtMs: number) => void;
  onBargeIn: () => void;
  getUserMedia?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
  vadFactory?: (options: VadFactoryOptions) => Promise<VadLike>;
  now?: () => number;
}

async function defaultVadFactory(options: VadFactoryOptions): Promise<VadLike> {
  // Assets served from /vad/ by vite.config.ts per:
  // https://docs.vad.ricky0123.com/user-guide/bundler/
  const vad = await MicVAD.new({
    baseAssetPath: "/vad/",
    onnxWASMBasePath: "/vad/",
    model: "v5",
    startOnLoad: false,
    redemptionMs: options.redemptionMs,
    getStream: () => Promise.resolve(options.stream),
    onFrameProcessed: (probs, frame) => {
      options.onFrameProcessed(frame, probs.isSpeech >= 0.5);
    },
    onSpeechStart: options.onSpeechStart,
    onSpeechEnd: () => {
      options.onSpeechEnd();
    },
    onVADMisfire: options.onVADMisfire,
  });
  return vad;
}

function formatMicError(err: unknown): string {
  if (err instanceof DOMException) {
    if (
      err.name === "NotAllowedError" ||
      err.name === "PermissionDeniedError"
    ) {
      return "Microphone permission denied. Allow mic access in your browser settings and try again.";
    }
    if (err.name === "NotFoundError") {
      return "No microphone found. Connect a microphone and try again.";
    }
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return "Unable to start microphone capture.";
}

/**
 * Captures 16 kHz mono mic audio via @ricky0123/vad-web with configurable browser AEC, NS, and AGC.
 * Streams 20 ms PCM frames ONLY while speech is active, preceded by a 250 ms pre-roll buffer.
 * Defaults to Headphones mode (AEC/NS/AGC all false) for clean ASR transcription.
 */
export class VoiceCapture {
  private readonly options: VoiceCaptureOptions;
  private readonly getUserMediaFn: (
    constraints: MediaStreamConstraints,
  ) => Promise<MediaStream>;
  private readonly vadFactory: (options: VadFactoryOptions) => Promise<VadLike>;
  private readonly now: () => number;
  private readonly framer = new PcmFramer();
  private readonly bargeIn: BargeInController;

  private preRoll: Uint8Array[] = [];
  private stream: MediaStream | null = null;
  private vad: VadLike | null = null;
  private speechActive = false;
  private redemptionMs: number;

  constructor(options: VoiceCaptureOptions) {
    this.options = options;
    this.redemptionMs = options.redemptionMs ?? DEFAULT_REDEMPTION_MS;
    this.bargeIn = new BargeInController(
      options.bargeInMs ?? DEFAULT_BARGE_IN_MS,
    );
    this.getUserMediaFn =
      options.getUserMedia ??
      ((constraints) => navigator.mediaDevices.getUserMedia(constraints));
    this.vadFactory = options.vadFactory ?? defaultVadFactory;
    this.now = options.now ?? (() => performance.now());
  }

  private pushPreRoll(frames: Uint8Array[]): void {
    for (const frame of frames) {
      this.preRoll.push(frame);
      if (this.preRoll.length > PRE_ROLL_MAX_FRAMES) {
        this.preRoll.shift();
      }
    }
  }

  private flushPreRoll(): void {
    for (const frame of this.preRoll) {
      this.options.onAudioFrame(frame);
    }
    this.preRoll = [];
  }

  async start(): Promise<void> {
    if (!this.options.getUserMedia && !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone API is unavailable in this browser context.");
    }
    try {
      this.stream = await this.getUserMediaFn({
        audio: {
          echoCancellation: this.options.echoCancellation ?? false,
          noiseSuppression: this.options.noiseSuppression ?? false,
          autoGainControl: this.options.autoGainControl ?? false,
        },
      });
    } catch (err) {
      throw new Error(formatMicError(err));
    }

    this.framer.reset();
    this.preRoll = [];
    this.speechActive = false;
    this.bargeIn.reset();

    this.vad = await this.vadFactory({
      stream: this.stream,
      redemptionMs: this.redemptionMs,
      onFrameProcessed: (frame, isSpeechLikely) => {
        const pcmFrames = this.framer.push(frame);
        const nowMs = this.now();
        const aiPlaying = this.options.isAiPlaying();

        if (!this.speechActive && aiPlaying) {
          this.pushPreRoll(pcmFrames);
          if (this.bargeIn.onFrame(nowMs, true, isSpeechLikely)) {
            this.speechActive = true;
            this.options.onBargeIn();
            this.flushPreRoll();
          }
          return;
        }

        if (this.speechActive) {
          for (const pcmFrame of pcmFrames) {
            this.options.onAudioFrame(pcmFrame);
          }
        } else {
          this.pushPreRoll(pcmFrames);
        }
      },
      onSpeechStart: () => {
        const aiPlaying = this.options.isAiPlaying();
        if (aiPlaying) {
          this.bargeIn.onSpeechStart(this.now(), true);
          return;
        }
        this.speechActive = true;
        this.options.onSpeechStart?.();
        this.flushPreRoll();
      },
      onSpeechEnd: () => {
        this.bargeIn.onSpeechEnd();
        if (!this.speechActive) {
          return;
        }
        this.speechActive = false;
        for (const tail of this.framer.flush()) {
          this.options.onAudioFrame(tail);
        }
        this.options.onEndOfSpeech(this.now());
      },
      onVADMisfire: () => {
        this.bargeIn.onSpeechEnd();
        if (this.speechActive) {
          this.speechActive = false;
          this.framer.reset();
        }
      },
    });

    await this.vad.start();
  }

  setRedemptionMs(redemptionMs: number): void {
    this.redemptionMs = Math.max(50, redemptionMs);
    this.vad?.setOptions({ redemptionMs: this.redemptionMs });
  }

  async stop(): Promise<void> {
    this.speechActive = false;
    this.bargeIn.reset();
    this.framer.reset();
    this.preRoll = [];

    const activeVad = this.vad;
    this.vad = null;
    if (activeVad !== null) {
      await activeVad.pause();
      await activeVad.destroy();
    }

    const activeStream = this.stream;
    this.stream = null;
    if (activeStream !== null) {
      for (const track of activeStream.getTracks()) {
        track.stop();
      }
    }
  }
}
