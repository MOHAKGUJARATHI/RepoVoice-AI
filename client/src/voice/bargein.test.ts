import { describe, expect, it } from "vitest";

import { BargeInController } from "./bargein";

describe("BargeInController", () => {
  it("ignores speech start when AI is silent", () => {
    const controller = new BargeInController(200);
    controller.onSpeechStart(1000, false);
    expect(controller.isPending()).toBe(false);
    expect(controller.onFrame(1300, false, true)).toBe(false);
  });

  it("requires sustained speech >= 200 ms before triggering barge-in", () => {
    const controller = new BargeInController(200);
    controller.onSpeechStart(1000, true);
    expect(controller.isPending()).toBe(true);
    expect(controller.onFrame(1100, true, true)).toBe(false);
    expect(controller.onFrame(1199, true, true)).toBe(false);
    expect(controller.onFrame(1200, true, true)).toBe(true);
    // Fires once and resets.
    expect(controller.isPending()).toBe(false);
  });

  it("cancels pending barge-in on a short blip", () => {
    const controller = new BargeInController(200);
    controller.onSpeechStart(1000, true);
    expect(controller.onFrame(1120, true, true)).toBe(false);
    expect(controller.onFrame(1140, true, false)).toBe(false);
    expect(controller.isPending()).toBe(false);
    expect(controller.onFrame(1300, true, true)).toBe(false);
  });
});
