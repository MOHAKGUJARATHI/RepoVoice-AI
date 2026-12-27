import { describe, expect, it } from "vitest";

import {
  BargeInController,
  HEADPHONES_BARGE_IN_MS,
  SPEAKERS_BARGE_IN_MS,
} from "./bargein";

describe("BargeInController", () => {
  it("ignores speech start when AI is silent", () => {
    const controller = new BargeInController(HEADPHONES_BARGE_IN_MS);
    controller.onSpeechStart(1000, false);
    expect(controller.isPending()).toBe(false);
    expect(controller.onFrame(1300, false, true)).toBe(false);
  });

  it("requires sustained speech >= 200 ms in headphones mode", () => {
    const controller = new BargeInController(HEADPHONES_BARGE_IN_MS);
    controller.onSpeechStart(1000, true);
    expect(controller.isPending()).toBe(true);
    expect(controller.onFrame(1100, true, true)).toBe(false);
    expect(controller.onFrame(1199, true, true)).toBe(false);
    expect(controller.onFrame(1200, true, true)).toBe(true);
    // Fires once and resets.
    expect(controller.isPending()).toBe(false);
  });

  it("requires sustained speech >= 350 ms in speakers mode", () => {
    const controller = new BargeInController(SPEAKERS_BARGE_IN_MS);
    controller.onSpeechStart(1000, true);
    expect(controller.onFrame(1349, true, true)).toBe(false);
    expect(controller.onFrame(1350, true, true)).toBe(true);
    expect(controller.isPending()).toBe(false);
  });

  it("cancels pending barge-in on a short blip", () => {
    const controller = new BargeInController(HEADPHONES_BARGE_IN_MS);
    controller.onSpeechStart(1000, true);
    expect(controller.onFrame(1120, true, true)).toBe(false);
    expect(controller.onFrame(1140, true, false)).toBe(false);
    expect(controller.isPending()).toBe(false);
    expect(controller.onFrame(1300, true, true)).toBe(false);
  });
});
