/**
 * Pure barge-in confirmation state machine.
 *
 * Headphones are strongly recommended for live voice sessions to prevent speaker
 * leakage back into the microphone. Browser echoCancellation must stay enabled on
 * getUserMedia() so AI playback does not trigger false barge-in events.
 */
export const DEFAULT_BARGE_IN_MS = 200;

export class BargeInController {
  private readonly sustainedMs: number;
  private candidateStartMs: number | null = null;

  constructor(sustainedMs: number = DEFAULT_BARGE_IN_MS) {
    this.sustainedMs = Math.max(0, sustainedMs);
  }

  /** Notify controller that VAD detected speech start. Ignored when AI is silent. */
  onSpeechStart(nowMs: number, aiPlaying: boolean): void {
    if (!aiPlaying) {
      this.candidateStartMs = null;
      return;
    }
    if (this.candidateStartMs === null) {
      this.candidateStartMs = nowMs;
    }
  }

  /**
   * Evaluate whether sustained speech during AI playback warrants a barge-in.
   * Returns true exactly once when speech lasts >= sustainedMs.
   */
  onFrame(nowMs: number, aiPlaying: boolean, speechActive: boolean): boolean {
    if (!aiPlaying || !speechActive) {
      this.candidateStartMs = null;
      return false;
    }
    if (this.candidateStartMs === null) {
      this.candidateStartMs = nowMs;
    }
    if (nowMs - this.candidateStartMs >= this.sustainedMs) {
      this.candidateStartMs = null;
      return true;
    }
    return false;
  }

  /** Cancel any pending barge-in candidate when speech stops before threshold. */
  onSpeechEnd(): void {
    this.candidateStartMs = null;
  }

  /** Reset controller state between calls or turns. */
  reset(): void {
    this.candidateStartMs = null;
  }

  /** True when a sustained-speech countdown is currently active. */
  isPending(): boolean {
    return this.candidateStartMs !== null;
  }
}
