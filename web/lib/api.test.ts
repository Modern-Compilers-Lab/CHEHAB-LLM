import { describe, it, expect } from "vitest";
import { replayUrl, grpoApi, API_BASE } from "@/lib/api";

describe("replayUrl", () => {
  it("builds an agentic replay URL with a speed", () => {
    const u = replayUrl("3-agentic", "box_blur_16", 200);
    expect(u).toBe(`${API_BASE}/api/replay/3-agentic/box_blur_16?speed=200`);
  });

  it("appends the agentic variant when given", () => {
    const u = replayUrl("3-agentic", "box_blur_16", 10, undefined, undefined, undefined, "claude_no_exec");
    expect(u).toContain("&variant=claude_no_exec");
  });

  it("defaults the evolve version to v1 and includes config", () => {
    const u = replayUrl("4-evolve", "box_blur_16", 50, undefined, "v2", "c3");
    expect(u).toContain("&version=v2");
    expect(u).toContain("&config=c3");
  });

  it("encodes special characters in the benchmark name", () => {
    const u = replayUrl("3-agentic", "a b/c", 1);
    expect(u).toContain("a%20b%2Fc");
  });

  it("includes min_delay_ms when provided", () => {
    const u = replayUrl("3-agentic", "x", 1, 250);
    expect(u).toContain("&min_delay_ms=250");
  });
});

describe("grpoApi URL builders", () => {
  it("builds the optimize and predict stream URLs from API_BASE", () => {
    expect(grpoApi.optimizeStreamUrl()).toBe(`${API_BASE}/api/grpo/optimize/stream`);
    expect(grpoApi.predictStreamUrl()).toBe(`${API_BASE}/api/grpo/predict/stream`);
  });
});
