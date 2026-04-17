"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { replayUrl } from "@/lib/api";
import type { ReplayState } from "@/lib/types";

interface UseReplayOptions<T> {
  solution: "3-agentic" | "4-evolve";
  benchmark: string | null;
  initialSpeed?: number;
  onEntry?: (entry: T, index: number, total: number) => void;
}

interface UseReplayReturn<T> {
  state: ReplayState;
  entries: T[];
  totalEntries: number | null;
  currentIndex: number;
  speed: number;
  setSpeed: (s: number) => void;
  start: () => void;
  pause: () => void;
  restart: () => void;
  skipToEnd: () => void;
  seek: (ratio: number) => void;
  error: string | null;
}

export function useReplay<T = unknown>({
  solution,
  benchmark,
  initialSpeed = 50,
  onEntry,
}: UseReplayOptions<T>): UseReplayReturn<T> {
  const [state, setState] = useState<ReplayState>("idle");
  const [entries, setEntries] = useState<T[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [totalEntries, setTotalEntries] = useState<number | null>(null);
  const [speed, setSpeed] = useState(initialSpeed);
  const [error, setError] = useState<string | null>(null);
  const esRef = useRef<EventSource | null>(null);

  const cleanup = useCallback(() => {
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
  }, []);

  const start = useCallback(() => {
    if (!benchmark) return;
    cleanup();
    setEntries([]);
    setCurrentIndex(0);
    setTotalEntries(null);
    setError(null);
    setState("loading");

    const es = new EventSource(replayUrl(solution, benchmark, speed));
    esRef.current = es;

    es.addEventListener("trace", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as {
          index: number;
          total: number;
          entry: T;
        };
        setEntries((prev) => [...prev, parsed.entry]);
        setCurrentIndex(parsed.index + 1);
        setTotalEntries(parsed.total);
        onEntry?.(parsed.entry, parsed.index, parsed.total);
        if (state !== "playing") setState("playing");
      } catch (e) {
        console.error("replay parse error", e);
      }
    });

    es.addEventListener("done", () => {
      setState("completed");
      cleanup();
    });

    es.onerror = () => {
      setError("Replay stream error");
      setState("idle");
      cleanup();
    };

    setState("playing");
  }, [benchmark, solution, speed, onEntry, cleanup, state]);

  const pause = useCallback(() => {
    cleanup();
    setState("paused");
  }, [cleanup]);

  const restart = useCallback(() => {
    cleanup();
    setState("idle");
    setEntries([]);
    setCurrentIndex(0);
    setTotalEntries(null);
  }, [cleanup]);

  const skipToEnd = useCallback(() => {
    // Reopen at instant speed to flush remaining entries
    setSpeed(0);
    if (state === "playing" || state === "paused") start();
  }, [start, state]);

  const seek = useCallback((_: number) => {
    // Seek not supported in streaming mode yet
  }, []);

  useEffect(() => cleanup, [cleanup]);

  return {
    state,
    entries,
    totalEntries,
    currentIndex,
    speed,
    setSpeed,
    start,
    pause,
    restart,
    skipToEnd,
    seek,
    error,
  };
}
