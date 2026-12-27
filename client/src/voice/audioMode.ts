import { HEADPHONES_BARGE_IN_MS, SPEAKERS_BARGE_IN_MS } from "./bargein";
import type { AudioCaptureSettings } from "./wav";

export type AudioMode = "headphones" | "speakers" | "custom";
export type AudioModePreset = "headphones" | "speakers";

/**
 * Browser audio processing presets.
 *
 * T2.5b eval found Chrome noiseSuppression/autoGainControl/echoCancellation garble speech
 * for Deepgram Nova-3 (WER ~70%). Both presets disable NS and AGC; Speakers enables EC only.
 */
export const AUDIO_MODE_SETTINGS: Record<
  AudioModePreset,
  AudioCaptureSettings
> = {
  headphones: {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  },
  speakers: {
    echoCancellation: true,
    noiseSuppression: false,
    autoGainControl: false,
  },
};

/** Return the active mode label matching the three browser audio processing flags. */
export function resolveAudioMode(settings: AudioCaptureSettings): AudioMode {
  if (
    !settings.echoCancellation &&
    !settings.noiseSuppression &&
    !settings.autoGainControl
  ) {
    return "headphones";
  }
  if (
    settings.echoCancellation &&
    !settings.noiseSuppression &&
    !settings.autoGainControl
  ) {
    return "speakers";
  }
  return "custom";
}

/** Return the sustained-speech barge-in threshold (ms) for an audio mode. */
export function getBargeInMsForMode(
  mode: AudioMode,
  settings?: AudioCaptureSettings,
): number {
  if (mode === "speakers") {
    return SPEAKERS_BARGE_IN_MS;
  }
  if (mode === "custom" && settings?.echoCancellation) {
    return SPEAKERS_BARGE_IN_MS;
  }
  return HEADPHONES_BARGE_IN_MS;
}
