"use client";

/**
 * Two-phase replay hook:
 *   Phase 1 — "loading": open SSE at max speed (no delays) and collect every entry.
 *   Phase 2 — "playing": drive a client-side timer that reveals entries one by one
 *              at the user-chosen speed.  Speed changes, seek, step, and restart all
 *              work without touching the network again.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { replayUrl, type AgenticVariantId } from "@/lib/api";
import type { ReplayState } from "@/lib/types";

// ms between entries at each speed setting.
// Speed=1 → one tool call ~every 800 ms; speed=50 → one every 16 ms (one frame).
// Instant playback is reachable via the dedicated "Skip to end" button, so
// we don't surface an ∞ option in the speed chips.
const MS_PER_ENTRY: Record<number, number> = {
  1: 800,
  5: 160,
  10: 80,
  50: 16,
};
export const SPEED_OPTIONS = [1, 5, 10, 50] as const;

export function msForSpeed(speed: number): number {
  return MS_PER_ENTRY[speed] ?? Math.max(16, 800 / speed);
}

interface UseReplayOptions<T> {
  solution: "3-agentic" | "4-evolve";
  benchmark: string | null;
  initialSpeed?: number;
  /** Which fhe-evolve cached tree to read from. Ignored for 3-agentic. */
  version?: "v1" | "v2";
  /** v2 ablation config (c3 default). Ignored for v1 / 3-agentic. */
  config?: "c3" | "c4" | "c5" | "c6" | "c45" | "c7";
  /** Which fhe-agentic variant trace to replay. Ignored for 4-evolve. */
  agenticVariant?: AgenticVariantId;
  onEntry?: (entry: T, index: number, total: number) => void;
}

interface UseReplayReturn<T> {
  state: ReplayState;
  entries: T[]; // slice revealed so far
  totalEntries: number | null;
  currentIndex: number;
  speed: number;
  setSpeed: (s: number) => void;
  start: () => void;
  pause: () => void;
  resume: () => void;
  restart: () => void;
  skipToEnd: () => void;
  stepForward: () => void;
  stepBack: () => void;
  seek: (ratio: number) => void;
  error: string | null;
}

export function useReplay<T = unknown>({
  solution,
  benchmark,
  initialSpeed = 5,
  version,
  config,
  agenticVariant,
  onEntry,
}: UseReplayOptions<T>): UseReplayReturn<T> {
  const [state, setState] = useState<ReplayState>("idle");
  const [allEntries, setAllEntries] = useState<T[]>([]);
  const [displayCount, setDisplayCount] = useState(0);
  const [speed, setSpeedState] = useState(initialSpeed);
  const [error, setError] = useState<string | null>(null);

  // Always-current refs — callbacks read these, not stale closures.
  const benchmarkRef = useRef(benchmark);
  benchmarkRef.current = benchmark;
  const speedRef = useRef(speed);
  speedRef.current = speed;
  const onEntryRef = useRef(onEntry);
  onEntryRef.current = onEntry;
  const allEntriesRef = useRef<T[]>([]);
  const displayCountRef = useRef(0);
  const stateRef = useRef<ReplayState>("idle");
  // Track how many onEntry calls have already fired so we don't double-fire.
  const onEntryCursorRef = useRef(0);

  const esRef = useRef<EventSource | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // ── helpers ────────────────────────────────────────────────────────────────

  const setStateSynced = useCallback((s: ReplayState) => {
    stateRef.current = s;
    setState(s);
  }, []);

  const setDisplaySynced = useCallback((n: number) => {
    displayCountRef.current = n;
    setDisplayCount(n);
  }, []);

  const stopTimer = useCallback(() => {
    if (timerRef.current !== null) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const startClientTimer = useCallback(
    (fromCount: number, total: number) => {
      stopTimer();
      if (fromCount >= total) {
        setStateSynced("completed");
        return;
      }
      const ms = msForSpeed(speedRef.current);
      if (ms === 0) {
        // Instant: reveal everything.
        setDisplaySynced(total);
        setStateSynced("completed");
        return;
      }
      timerRef.current = setInterval(() => {
        const next = displayCountRef.current + 1;
        setDisplaySynced(next);
        if (next >= allEntriesRef.current.length) {
          stopTimer();
          setStateSynced("completed");
        }
      }, ms);
    },
    [stopTimer, setStateSynced, setDisplaySynced],
  );

  // ── fire onEntry for newly revealed entries ────────────────────────────────
  useEffect(() => {
    const cursor = onEntryCursorRef.current;
    const target = Math.min(displayCount, allEntries.length);
    if (target <= cursor) return;
    for (let i = cursor; i < target; i++) {
      const entry = allEntries[i];
      if (entry !== undefined) {
        onEntryRef.current?.(entry, i, allEntries.length);
      }
    }
    onEntryCursorRef.current = target;
  }, [displayCount, allEntries]);

  // ── public API ─────────────────────────────────────────────────────────────

  const start = useCallback(() => {
    const bm = benchmarkRef.current;
    if (!bm) return;

    // Close any existing SSE.
    if (esRef.current) { esRef.current.close(); esRef.current = null; }
    stopTimer();

    // Reset state.
    allEntriesRef.current = [];
    setAllEntries([]);
    setDisplaySynced(0);
    onEntryCursorRef.current = 0;
    setError(null);
    setStateSynced("loading");

    // Fetch all entries at maximum speed (no artificial delays).
    const url = replayUrl(solution, bm, 10000, 0, version, config, agenticVariant);
    const es = new EventSource(url);
    esRef.current = es;
    const collected: T[] = [];

    es.addEventListener("trace", (raw) => {
      try {
        const parsed = JSON.parse((raw as MessageEvent).data) as {
          index: number;
          total: number;
          entry: T;
        };
        collected.push(parsed.entry);
      } catch {
        // ignore malformed frame
      }
    });

    es.addEventListener("done", () => {
      es.close();
      esRef.current = null;
      allEntriesRef.current = collected;
      setAllEntries(collected);
      setStateSynced("playing");
      startClientTimer(0, collected.length);
    });

    es.onerror = () => {
      es.close();
      esRef.current = null;
      setError("Replay stream error");
      setStateSynced("idle");
    };
  }, [solution, stopTimer, setStateSynced, setDisplaySynced, startClientTimer]);

  const pause = useCallback(() => {
    stopTimer();
    setStateSynced("paused");
  }, [stopTimer, setStateSynced]);

  const resume = useCallback(() => {
    if (stateRef.current === "completed") return;
    if (allEntriesRef.current.length === 0) {
      start();
      return;
    }
    setStateSynced("playing");
    startClientTimer(displayCountRef.current, allEntriesRef.current.length);
  }, [start, setStateSynced, startClientTimer]);

  const restart = useCallback(() => {
    stopTimer();
    setDisplaySynced(0);
    onEntryCursorRef.current = 0;
    if (allEntriesRef.current.length > 0) {
      setStateSynced("playing");
      startClientTimer(0, allEntriesRef.current.length);
    } else {
      start();
    }
  }, [stopTimer, setDisplaySynced, setStateSynced, startClientTimer, start]);

  const skipToEnd = useCallback(() => {
    stopTimer();
    const total = allEntriesRef.current.length;
    if (total === 0) return;
    setDisplaySynced(total);
    setStateSynced("completed");
  }, [stopTimer, setDisplaySynced, setStateSynced]);

  const stepForward = useCallback(() => {
    stopTimer();
    const total = allEntriesRef.current.length;
    if (total === 0) return;
    const next = Math.min(displayCountRef.current + 1, total);
    setDisplaySynced(next);
    if (next >= total) setStateSynced("completed");
    else setStateSynced("paused");
  }, [stopTimer, setDisplaySynced, setStateSynced]);

  const stepBack = useCallback(() => {
    stopTimer();
    if (allEntriesRef.current.length === 0) return;
    const prev = Math.max(displayCountRef.current - 1, 0);
    setDisplaySynced(prev);
    setStateSynced("paused");
  }, [stopTimer, setDisplaySynced, setStateSynced]);

  const seek = useCallback(
    (ratio: number) => {
      const total = allEntriesRef.current.length;
      if (total === 0) return;
      stopTimer();
      const idx = Math.round(Math.max(0, Math.min(1, ratio)) * total);
      setDisplaySynced(idx);
      if (idx >= total) setStateSynced("completed");
      else setStateSynced("paused");
    },
    [stopTimer, setDisplaySynced, setStateSynced],
  );

  const setSpeed = useCallback(
    (s: number) => {
      speedRef.current = s;
      setSpeedState(s);
      // If currently playing, restart the timer at the new speed from current position.
      if (stateRef.current === "playing") {
        stopTimer();
        startClientTimer(displayCountRef.current, allEntriesRef.current.length);
      }
    },
    [stopTimer, startClientTimer],
  );

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      esRef.current?.close();
      stopTimer();
    };
  }, [stopTimer]);

  const entries = allEntries.slice(0, displayCount);

  return {
    state,
    entries,
    totalEntries: allEntries.length || null,
    currentIndex: displayCount,
    speed,
    setSpeed,
    start,
    pause,
    resume,
    restart,
    skipToEnd,
    stepForward,
    stepBack,
    seek,
    error,
  };
}
