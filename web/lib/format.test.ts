import { describe, it, expect } from "vitest";
import { formatNumber, formatDuration, formatDelta } from "@/lib/format";

describe("formatNumber", () => {
  it("renders a placeholder for null/undefined/NaN", () => {
    expect(formatNumber(null)).toBe("·");
    expect(formatNumber(undefined)).toBe("·");
    expect(formatNumber(NaN)).toBe("·");
  });

  it("uses the given decimal precision below 1000", () => {
    expect(formatNumber(3.14159)).toBe("3.14");
    expect(formatNumber(3.14159, 3)).toBe("3.142");
  });

  it("drops decimals at or above 1000", () => {
    expect(formatNumber(1860.6)).toBe("1861");
    expect(formatNumber(1000)).toBe("1000");
  });
});

describe("formatDuration", () => {
  it("renders a placeholder for null/NaN", () => {
    expect(formatDuration(null)).toBe("·");
    expect(formatDuration(NaN)).toBe("·");
  });

  it("uses milliseconds below one second", () => {
    expect(formatDuration(0.046)).toBe("46ms");
  });

  it("uses seconds below one minute", () => {
    expect(formatDuration(5.046)).toBe("5.0s");
  });

  it("uses minutes and seconds below one hour", () => {
    expect(formatDuration(125)).toBe("2m 5s");
  });

  it("uses hours and minutes at or above one hour", () => {
    expect(formatDuration(3720)).toBe("1h 2m");
  });
});

describe("formatDelta", () => {
  it("is neutral when an operand is missing", () => {
    expect(formatDelta(null, 5)).toEqual({ text: "·", sign: "neutral" });
  });

  it("is neutral with a ±0 marker on no change", () => {
    expect(formatDelta(10, 10)).toEqual({ text: "±0", sign: "neutral" });
  });

  it("marks a decrease as positive when lower is better", () => {
    const d = formatDelta(200, 150);
    expect(d.text).toBe("-50.00");
    expect(d.sign).toBe("positive");
  });

  it("marks an increase as negative when lower is better", () => {
    const d = formatDelta(150, 200);
    expect(d.text).toBe("+50.00");
    expect(d.sign).toBe("negative");
  });

  it("flips the verdict when higher is better", () => {
    const d = formatDelta(150, 200, { lowerIsBetter: false });
    expect(d.sign).toBe("positive");
  });
});
