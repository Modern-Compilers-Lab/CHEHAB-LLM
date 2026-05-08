"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { toast } from "sonner";
import { useBenchmarks } from "@/lib/hooks/use-benchmarks";
import { msForSpeed } from "@/lib/hooks/use-replay";
import {
  getResult,
  grpoApi,
  openGrpoOptimizeStream,
  type GrpoOptimizeResult,
  type GrpoOptimizeStep,
  type GrpoStatus,
  type GrpoVariant,
} from "@/lib/api";
import type { BenchmarkSummary } from "@/lib/api";
import type { ChatMessage, ReplayMode, ReplayState } from "@/lib/types";
import type { RuleStep } from "@/components/solutions/2-grpo/rule-step-card";

function newMessage(
  role: ChatMessage["role"],
  content: string,
  extras: Partial<ChatMessage> = {},
): ChatMessage {
  return { id: crypto.randomUUID(), role, content, timestamp: Date.now(), ...extras };
}

function toRuleStep(s: GrpoOptimizeStep, total?: number): RuleStep {
  return {
    step: s.step,
    total,
    rule: s.rule,
    target_id: s.target_id,
    direction: s.direction,
    expressionBefore: s.expr_before,
    expressionAfter: s.expr_after,
    costBefore: s.cost_before,
    costAfter: s.cost_after,
    generateSeconds: s.generate_seconds ?? null,
    parsedActionIndex: s.parsed_action_index ?? null,
  };
}

function summarize(r: GrpoOptimizeResult): string {
  const delta = r.cost_delta;
  const improved = delta != null && delta < 0;
  const sign = delta == null ? "?" : delta > 0 ? "+" : "";
  return (
    `[${r.variant}${r.prompt_include_cot ? " · CoT" : " · no-CoT"}] ` +
    `${r.stopped_reason} after ${r.steps_taken} step(s). ` +
    `initial_cost=${r.initial_cost?.toFixed(3) ?? "?"} → final_cost=${r.final_cost?.toFixed(3) ?? "?"} ` +
    `(${sign}${delta?.toFixed(3) ?? "?"}${improved ? " ↓ improved" : ""}). ` +
    `${r.total_seconds.toFixed(1)}s`
  );
}

interface GrpoSessionContextType {
  mode: ReplayMode;
  setMode: (mode: ReplayMode) => void;
  replayState: ReplayState;
  setReplayState: (s: ReplayState) => void;
  messages: ChatMessage[];
  steps: RuleStep[];
  displayedSteps: RuleStep[];
  displayCount: number;
  input: string;
  setInput: (v: string) => void;
  speed: number;
  setSpeed: (s: number) => void;
  selectedBenchmark: string | null;
  setSelectedBenchmark: (name: string | null) => void;
  benchmarks: BenchmarkSummary[];
  status: GrpoStatus | null;
  variant: GrpoVariant;
  setVariant: (v: GrpoVariant) => void;
  maxIters: number;
  setMaxIters: (n: number) => void;
  isRunning: boolean;
  submit: () => Promise<void>;
  cancel: () => void;
  theaterPlay: () => void;
  theaterPause: () => void;
  theaterResume: () => void;
  theaterRestart: () => void;
  theaterSkipToEnd: () => void;
  theaterStepForward: () => void;
  theaterStepBack: () => void;
  theaterSeek: (ratio: number) => void;
  theaterProgress: number;
}

const GrpoSessionContext = createContext<GrpoSessionContextType | null>(null);

export function useGrpoSession() {
  const ctx = useContext(GrpoSessionContext);
  if (!ctx) throw new Error("useGrpoSession must be used within GrpoSessionProvider");
  return ctx;
}

export function GrpoSessionProvider({ children }: { children: ReactNode }) {
  const [mode, setMode] = useState<ReplayMode>("live");
  const [replayState, setReplayState] = useState<ReplayState>("idle");
  const [liveMessages, setLiveMessages] = useState<ChatMessage[]>([]);
  const [theaterMessages, setTheaterMessages] = useState<ChatMessage[]>([]);
  const messages = mode === "live" ? liveMessages : theaterMessages;
  const setMsgsRef = useRef(setLiveMessages as React.Dispatch<React.SetStateAction<ChatMessage[]>>);
  useEffect(() => {
    setMsgsRef.current = mode === "live" ? setLiveMessages : setTheaterMessages;
  }, [mode]);
  const setMessages = useCallback(
    (u: React.SetStateAction<ChatMessage[]>) => setMsgsRef.current(u),
    [],
  );
  const [steps, setSteps] = useState<RuleStep[]>([]);
  const [displayCount, setDisplayCount] = useState(0);
  const displayCountRef = useRef(0);
  const theaterTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const stepsRef = useRef<RuleStep[]>([]);
  stepsRef.current = steps;
  const [input, setInput] = useState("");
  const [speed, setSpeed] = useState(10);
  const speedRef = useRef(10);
  speedRef.current = speed;
  const [selectedBenchmark, setSelectedBenchmark] = useState<string | null>(null);
  const [status, setStatus] = useState<GrpoStatus | null>(null);
  const [variant, setVariant] = useState<GrpoVariant>("cot");
  const [maxIters, setMaxIters] = useState<number>(5);
  const abortRef = useRef<(() => void) | null>(null);

  const { data: benchmarks } = useBenchmarks("3-agentic");

  useEffect(() => {
    if (!selectedBenchmark) return;
    getResult("3-agentic", selectedBenchmark)
      .then((r) => setInput(r.expressions.actual_expression))
      .catch(() => {});
  }, [selectedBenchmark]);

  useEffect(() => {
    let alive = true;
    const fetchOnce = async () => {
      try {
        const s = await grpoApi.status();
        if (!alive) return;
        setStatus(s);
        const loaded = s.variants.filter((v) => v.loaded).map((v) => v.variant);
        if (loaded.length > 0 && !loaded.includes(variant)) {
          setVariant(
            s.default_variant && loaded.includes(s.default_variant)
              ? s.default_variant
              : loaded[0]!,
          );
        }
      } catch {
        // swallow
      }
    };
    fetchOnce();
    const id = setInterval(fetchOnce, 10_000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [variant]);

  const stopTheaterTimer = useCallback(() => {
    if (theaterTimerRef.current !== null) {
      clearInterval(theaterTimerRef.current);
      theaterTimerRef.current = null;
    }
  }, []);

  const setDisplaySynced = useCallback((n: number) => {
    displayCountRef.current = n;
    setDisplayCount(n);
  }, []);

  const startTheaterTimer = useCallback(
    (fromCount: number) => {
      stopTheaterTimer();
      const total = stepsRef.current.length;
      if (fromCount >= total) {
        setReplayState("completed");
        return;
      }
      const ms = msForSpeed(speedRef.current);
      if (ms === 0) {
        setDisplaySynced(total);
        setReplayState("completed");
        return;
      }
      setReplayState("playing");
      theaterTimerRef.current = setInterval(() => {
        const next = displayCountRef.current + 1;
        setDisplaySynced(next);
        if (next >= stepsRef.current.length) {
          stopTheaterTimer();
          setReplayState("completed");
        }
      }, ms);
    },
    [stopTheaterTimer, setDisplaySynced],
  );

  const theaterPlay = useCallback(() => {
    setDisplaySynced(0);
    startTheaterTimer(0);
  }, [setDisplaySynced, startTheaterTimer]);

  const theaterResume = useCallback(() => {
    if (stepsRef.current.length === 0) return;
    startTheaterTimer(displayCountRef.current);
  }, [startTheaterTimer]);

  const theaterPause = useCallback(() => {
    stopTheaterTimer();
    setReplayState("paused");
  }, [stopTheaterTimer]);

  const theaterRestart = useCallback(() => {
    setDisplaySynced(0);
    startTheaterTimer(0);
  }, [setDisplaySynced, startTheaterTimer]);

  const theaterSkipToEnd = useCallback(() => {
    stopTheaterTimer();
    setDisplaySynced(stepsRef.current.length);
    setReplayState("completed");
  }, [stopTheaterTimer, setDisplaySynced]);

  const theaterStepForward = useCallback(() => {
    stopTheaterTimer();
    const total = stepsRef.current.length;
    const next = Math.min(displayCountRef.current + 1, total);
    setDisplaySynced(next);
    if (next >= total) setReplayState("completed");
    else setReplayState("paused");
  }, [stopTheaterTimer, setDisplaySynced]);

  const theaterStepBack = useCallback(() => {
    stopTheaterTimer();
    const prev = Math.max(displayCountRef.current - 1, 0);
    setDisplaySynced(prev);
    setReplayState("paused");
  }, [stopTheaterTimer, setDisplaySynced]);

  const theaterSeek = useCallback(
    (ratio: number) => {
      stopTheaterTimer();
      const total = stepsRef.current.length;
      const idx = Math.round(Math.max(0, Math.min(1, ratio)) * total);
      setDisplaySynced(idx);
      if (idx >= total) setReplayState("completed");
      else setReplayState("paused");
    },
    [stopTheaterTimer, setDisplaySynced],
  );

  const setSpeedAndRestart = useCallback(
    (s: number) => {
      speedRef.current = s;
      setSpeed(s);
      if (replayState === "playing") {
        stopTheaterTimer();
        startTheaterTimer(displayCountRef.current);
      }
    },
    [replayState, stopTheaterTimer, startTheaterTimer],
  );

  const cancel = useCallback(() => {
    abortRef.current?.();
    abortRef.current = null;
    stopTheaterTimer();
    setReplayState("idle");
  }, [stopTheaterTimer]);

  const isRunning = replayState === "playing";

  const submit = useCallback(async () => {
    if (!input.trim()) return;
    if (!status?.reachable) {
      toast.error("GRPO backend not reachable. Check that the SLURM job is running.");
      return;
    }
    const loadedVariants = status.variants.filter((v) => v.loaded).map((v) => v.variant);
    if (loadedVariants.length === 0) {
      toast.error("No GRPO variants loaded. Edit GRPO_MODEL_DIR_COT / GRPO_MODEL_DIR_NO_COT.");
      return;
    }
    if (!loadedVariants.includes(variant)) {
      toast.error(`Variant "${variant}" not loaded. Choose ${loadedVariants.join(" or ")}.`);
      return;
    }

    const expression = input.trim();
    setMessages((prev) => [
      ...prev,
      newMessage("user", expression),
      newMessage("assistant", `Running GRPO optimization (${variant}, max_iters=${maxIters})…`, {
        pending: true,
      }),
    ]);
    setInput("");
    setSteps([]);
    setReplayState("playing");

    let finalResult: GrpoOptimizeResult | null = null;
    const streamHandle = openGrpoOptimizeStream(
      {
        expression,
        variant,
        max_iters: maxIters,
        include_prompts: false,
        include_raw_output: false,
      },
      {
        onStep: (s) => {
          setSteps((prev) => [...prev, toRuleStep(s, maxIters)]);
        },
        onResult: (r) => {
          finalResult = r;
        },
        onError: (err) => {
          toast.error(
            `GRPO error: ${err.error}${err.detail ? ` — ${JSON.stringify(err.detail).slice(0, 200)}` : ""}`,
          );
        },
      },
    );
    abortRef.current = streamHandle.abort;

    try {
      await streamHandle.done;
    } finally {
      abortRef.current = null;
    }

    setMessages((prev) => {
      const without = prev.filter((m) => !m.pending);
      const summary = finalResult
        ? summarize(finalResult)
        : "Optimization finished with no result (cancelled or errored).";
      return [...without, newMessage("assistant", summary)];
    });
    setReplayState("completed");
  }, [input, status, variant, maxIters]);

  const displayedSteps = steps.slice(0, displayCount);
  const theaterProgress = steps.length > 0 ? displayCount / steps.length : 0;

  return (
    <GrpoSessionContext.Provider
      value={{
        mode,
        setMode,
        replayState,
        setReplayState,
        messages,
        steps,
        displayedSteps,
        displayCount,
        input,
        setInput,
        speed,
        setSpeed: setSpeedAndRestart,
        selectedBenchmark,
        setSelectedBenchmark,
        benchmarks,
        status,
        variant,
        setVariant,
        maxIters,
        setMaxIters,
        isRunning,
        submit,
        cancel,
        theaterPlay,
        theaterPause,
        theaterResume,
        theaterRestart,
        theaterSkipToEnd,
        theaterStepForward,
        theaterStepBack,
        theaterSeek,
        theaterProgress,
      }}
    >
      {children}
    </GrpoSessionContext.Provider>
  );
}
