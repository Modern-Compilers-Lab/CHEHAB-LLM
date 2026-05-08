/**
 * Typewriter renderer that paces displayed text toward a target string at a
 * roughly constant character rate, regardless of how chunkily new content
 * arrives. SSE token deltas are often clumped (the model emits a few words at
 * once, the proxy flushes once per ~16 ms). Showing the buffered text as soon
 * as it arrives looks janky — large step, then nothing for a frame, then
 * another large step. This hook smooths that out by advancing the displayed
 * portion a few characters per animation frame.
 *
 * Behaviour:
 *   - When `isActive` is false (stream idle / done), display jumps to target
 *     immediately so users never see a partial trail after completion.
 *   - When `isActive` is true, the display advances at min `charsPerFrame`,
 *     scaled up automatically so backlog drains in ~1 second. This keeps a
 *     visible cursor moving even for slow trickle and prevents falling
 *     arbitrarily far behind on burst arrivals.
 *   - If the target string changes prefix (different run / reset), display
 *     resets to the new value to avoid showing stale characters.
 */

"use client";

import { useEffect, useRef, useState } from "react";

interface TypewriterOptions {
  /** Minimum chars advanced per animation frame while active. */
  minCharsPerFrame?: number;
  /** Target latency to drain backlog (ms). Lower = faster typewriter. */
  drainMs?: number;
}

export function useTypewriter(
  target: string,
  isActive: boolean,
  opts: TypewriterOptions = {},
): string {
  const { minCharsPerFrame = 2, drainMs = 1000 } = opts;
  const [displayed, setDisplayed] = useState("");
  const displayedRef = useRef("");
  const targetRef = useRef("");
  const rafRef = useRef<number | null>(null);
  const lastTickRef = useRef<number>(0);

  // Stale prefix detection: if the new target doesn't start with what we've
  // already shown, the underlying buffer was reset (new run). Snap to it.
  useEffect(() => {
    targetRef.current = target;
    if (!target.startsWith(displayedRef.current)) {
      displayedRef.current = target;
      setDisplayed(target);
    }
  }, [target]);

  useEffect(() => {
    // When inactive, jump to the full target so the user never sees a stale
    // partial render after the stream finishes.
    if (!isActive) {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (displayedRef.current !== targetRef.current) {
        displayedRef.current = targetRef.current;
        setDisplayed(targetRef.current);
      }
      return;
    }

    const tick = (now: number) => {
      const dtMs = lastTickRef.current ? now - lastTickRef.current : 16;
      lastTickRef.current = now;

      const target = targetRef.current;
      const shown = displayedRef.current;
      const backlog = target.length - shown.length;

      if (backlog <= 0) {
        // Caught up; keep ticking so we react instantly to new arrivals.
        rafRef.current = requestAnimationFrame(tick);
        return;
      }

      // Adaptive rate: aim to drain backlog in `drainMs`. The longer the
      // backlog, the more chars per frame — bursts catch up quickly without
      // the user staring at a stale display, while a steady trickle still
      // animates one or two chars per frame.
      const charsPerMs = Math.max(0.001, backlog / drainMs);
      const advance = Math.max(
        minCharsPerFrame,
        Math.ceil(charsPerMs * dtMs),
      );
      const next = target.slice(0, shown.length + advance);
      displayedRef.current = next;
      setDisplayed(next);
      rafRef.current = requestAnimationFrame(tick);
    };

    lastTickRef.current = 0;
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [isActive, minCharsPerFrame, drainMs]);

  return displayed;
}
