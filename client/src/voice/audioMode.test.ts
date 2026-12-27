import { describe, expect, it } from "vitest";

import {
  AUDIO_MODE_SETTINGS,
  getBargeInMsForMode,
  resolveAudioMode,
} from "./audioMode";
import { HEADPHONES_BARGE_IN_MS, SPEAKERS_BARGE_IN_MS } from "./bargein";

describe("audioMode helpers", () => {
  it("maps headphones and speakers presets to exact getUserMedia constraints", () => {
    expect(AUDIO_MODE_SETTINGS.headphones).toEqual({
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    });
    expect(AUDIO_MODE_SETTINGS.speakers).toEqual({
      echoCancellation: true,
      noiseSuppression: false,
      autoGainControl: false,
    });
  });

  it("resolves mode labels and switches to custom for manual combinations", () => {
    expect(resolveAudioMode(AUDIO_MODE_SETTINGS.headphones)).toBe("headphones");
    expect(resolveAudioMode(AUDIO_MODE_SETTINGS.speakers)).toBe("speakers");
    expect(
      resolveAudioMode({
        echoCancellation: false,
        noiseSuppression: true,
        autoGainControl: false,
      }),
    ).toBe("custom");
    expect(
      resolveAudioMode({
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      }),
    ).toBe("custom");
  });

  it("selects 200 ms barge-in for headphones and 350 ms for speakers", () => {
    expect(HEADPHONES_BARGE_IN_MS).toBe(200);
    expect(SPEAKERS_BARGE_IN_MS).toBe(350);
    expect(getBargeInMsForMode("headphones")).toBe(200);
    expect(getBargeInMsForMode("speakers")).toBe(350);
    expect(
      getBargeInMsForMode("custom", {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: false,
      }),
    ).toBe(350);
    expect(
      getBargeInMsForMode("custom", {
        echoCancellation: false,
        noiseSuppression: true,
        autoGainControl: false,
      }),
    ).toBe(200);
  });
});
