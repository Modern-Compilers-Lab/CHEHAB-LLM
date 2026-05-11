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
  backendVariantToCombo,
  getResult,
  grpoApi,
  openGrpoOptimizeStream,
  resolveGrpoVariant,
  type GrpoOptimizeResult,
  type GrpoOptimizeStep,
  type GrpoPromptKind,
  type GrpoStatus,
} from "@/lib/api";
import type {
  GrpoCachedRun,
  GrpoCachedVariantInfo,
  GrpoCachedVersion,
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

/** Pull `<think>...</think>` content out of a raw model generation. Returns
 * the inner text (trimmed) or null if no closed think block is present. We
 * only accept *closed* blocks so a truncated stream doesn't surface a
 * half-baked thought. */
function extractThink(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const m = raw.match(/<think>([\s\S]*?)<\/think>/);
  if (!m) return null;
  const body = m[1].trim();
  return body.length > 0 ? body : null;
}

function toRuleStep(s: GrpoOptimizeStep, total?: number): RuleStep {
  const think = s.think ?? extractThink(s.raw_output);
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
    think,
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
  /** Prompt kind selected in the UI ("cot" or "no_cot"). The backend
   *  variant the request actually targets is resolved from this together
   *  with ``cachedVersion`` via ``resolveGrpoVariant``. */
  variant: GrpoPromptKind;
  setVariant: (v: GrpoPromptKind) => void;
  cachedVersion: GrpoCachedVersion;
  setCachedVersion: (v: GrpoCachedVersion) => void;
  cachedVariants: GrpoCachedVariantInfo[];
  cachedRun: GrpoCachedRun | null;
  /** Benchmark names with a cached run for the active (version, kind).
   *  Theater mode uses this to filter the benchmark dropdown. */
  cachedBenchmarkNames: string[];
  /** Which (version, kind) combos are loaded right now on the SLURM
   *  backend — used by live mode to disable unavailable toggles. */
  liveAvailableVariants: GrpoCachedVariantInfo[];
  maxIters: number;
  setMaxIters: (n: number) => void;
  isRunning: boolean;
  submit: () => Promise<void>;
  cancel: () => void;
  /** Wipe the trace, cancel any in-flight stream, and clear the selection. */
  reset: () => void;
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
  const [variant, _setVariant] = useState<GrpoPromptKind>("cot");
  const [cachedVersion, _setCachedVersion] = useState<GrpoCachedVersion>("v1");

  // Variant/version cross-nav: setting variant=no_cot forces version=v1
  // (no_cot + v2 was never trained). Setting version=v2 forces variant=cot
  // for the same reason. Clears selectedBenchmark on either change so the
  // page doesn't auto-fire a new run with the previous benchmark.
  const setVariant = useCallback((next: GrpoPromptKind) => {
    _setVariant(next);
    if (next === "no_cot") _setCachedVersion("v1");
    setSelectedBenchmark(null);
    autoFiredFor.current = null;
  }, []);
  const setCachedVersion = useCallback((next: GrpoCachedVersion) => {
    _setCachedVersion(next);
    if (next === "v2") _setVariant("cot");
    setSelectedBenchmark(null);
    autoFiredFor.current = null;
  }, []);
  const [cachedVariants, setCachedVariants] = useState<GrpoCachedVariantInfo[]>([]);
  const [cachedRun, setCachedRun] = useState<GrpoCachedRun | null>(null);
  const [cachedBenchmarkNames, setCachedBenchmarkNames] = useState<string[]>([]);
  const [maxIters, setMaxIters] = useState<number>(5);
  const abortRef = useRef<(() => void) | null>(null);
  const theaterPlayRef = useRef<(() => void) | null>(null);
  // Per-benchmark guard so the auto-fire effect runs at most once per
  // selection. Cleared whenever selectedBenchmark changes.
  const autoFiredFor = useRef<string | null>(null);

  const { data: benchmarks } = useBenchmarks("3-agentic");

  useEffect(() => {
    if (!selectedBenchmark) return;
    autoFiredFor.current = null;
    getResult("3-agentic", selectedBenchmark)
      .then((r) => setInput(r.expressions.actual_expression))
      .catch(() => {});
  }, [selectedBenchmark]);

  // Fetch which (version, kind) cached runs exist on disk so the theater
  // toggles can disable combos that aren't available.
  useEffect(() => {
    grpoApi.cachedVariants().then(setCachedVariants).catch(() => setCachedVariants([]));
  }, []);

  // Track which benchmarks have a cached run for the active (version, kind),
  // so the theater dropdown can hide options that aren't replayable.
  useEffect(() => {
    let alive = true;
    grpoApi
      .cachedBenchmarks(cachedVersion, variant)
      .then((r) => {
        if (alive) setCachedBenchmarkNames(r.benchmarks ?? []);
      })
      .catch(() => {
        if (alive) setCachedBenchmarkNames([]);
      });
    return () => {
      alive = false;
    };
  }, [cachedVersion, variant]);

  // No auto-fallback: the page UI keeps both toggles visible, marks
  // unavailable combos as disabled, and surfaces a toast if the user clicks
  // them. We only need to keep the (version, kind) pair valid on initial
  // load — if the default combo is missing, snap to the first available one.
  useEffect(() => {
    if (mode !== "theater" || cachedVariants.length === 0) return;
    const ok = cachedVariants.some(
      (v) => v.available && v.version === cachedVersion && v.kind === variant,
    );
    if (ok) return;
    const first = cachedVariants.find((v) => v.available);
    if (!first) return;
    setCachedVersion(first.version as GrpoCachedVersion);
    setVariant(first.kind);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, cachedVariants]);

  // Theater mode: replay cached GRPO runs from disk instead of hitting SLURM.
  useEffect(() => {
    if (mode !== "theater" || !selectedBenchmark) return;
    let alive = true;
    setSteps([]);
    setDisplayCount(0);
    displayCountRef.current = 0;
    setReplayState("loading");
    setCachedRun(null);
    grpoApi
      .cached(selectedBenchmark, variant, cachedVersion)
      .then((run: GrpoCachedRun) => {
        if (!alive) return;
        const ruleSteps = run.steps.map((s) => toRuleStep(s, run.steps_taken));
        setSteps(ruleSteps);
        stepsRef.current = ruleSteps;
        setCachedRun(run);
        if (ruleSteps.length === 0) {
          setReplayState("completed");
          return;
        }
        // Defer to after render so theater timer reads the fresh stepsRef.
        setTimeout(() => {
          if (!alive) return;
          theaterPlayRef.current?.();
        }, 50);
      })
      .catch(() => {
        if (!alive) return;
        setReplayState("idle");
        setCachedRun(null);
      });
    return () => {
      alive = false;
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, selectedBenchmark, variant, cachedVersion]);

  useEffect(() => {
    let alive = true;
    const fetchOnce = async () => {
      try {
        const s = await grpoApi.status();
        if (!alive) return;
        setStatus(s);
        // Make sure the user's currently selected (version, kind) maps to a
        // backend variant that's actually loaded. If not, snap to the first
        // loaded one — preferring the server's default_variant.
        const loaded = s.variants.filter((v) => v.loaded).map((v) => v.variant);
        if (loaded.length === 0) return;
        const currentBackend = resolveGrpoVariant(cachedVersion, variant);
        if (currentBackend && loaded.includes(currentBackend)) return;
        const pick =
          s.default_variant && loaded.includes(s.default_variant)
            ? s.default_variant
            : loaded[0]!;
        const target = backendVariantToCombo(pick);
        if (target) {
          setCachedVersion(target.version);
          setVariant(target.kind);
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
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [variant, cachedVersion]);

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
  useEffect(() => {
    theaterPlayRef.current = theaterPlay;
  }, [theaterPlay]);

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

  const reset = useCallback(() => {
    abortRef.current?.();
    abortRef.current = null;
    stopTheaterTimer();
    setReplayState("idle");
    setSteps([]);
    stepsRef.current = [];
    setDisplayCount(0);
    displayCountRef.current = 0;
    setSelectedBenchmark(null);
    setCachedRun(null);
    setInput("");
    setLiveMessages([]);
    setTheaterMessages([]);
  }, [stopTheaterTimer]);

  const isRunning = replayState === "playing";

  const submit = useCallback(async () => {
    if (!input.trim()) return;
    if (mode === "theater") {
      const trimmed = input.trim();
      const match = benchmarks.find((b) => b.name === trimmed);
      if (match) {
        setSelectedBenchmark(match.name);
        setInput("");
      } else {
        toast.message("Theater mode replays cached runs. Pick a benchmark from the dropdown.");
      }
      return;
    }
    if (!status?.reachable) {
      toast.error("GRPO backend not reachable. Check that the SLURM job is running.");
      return;
    }
    const loadedVariants = status.variants.filter((v) => v.loaded).map((v) => v.variant);
    if (loadedVariants.length === 0) {
      toast.error(
        "No GRPO models loaded. Set GRPO_MODEL_DIR_COT / GRPO_MODEL_DIR_NO_COT / GRPO_MODEL_DIR_COT_V2.",
      );
      return;
    }
    const backendVariant = resolveGrpoVariant(cachedVersion, variant);
    if (!backendVariant) {
      toast.error(
        `${cachedVersion.toUpperCase()} · ${variant === "cot" ? "CoT" : "No-CoT"} is not a valid model combination.`,
      );
      return;
    }
    if (!loadedVariants.includes(backendVariant)) {
      toast.error(
        `Model "${backendVariant}" not loaded. Loaded: ${loadedVariants.join(", ")}.`,
      );
      return;
    }

    const expression = input.trim();
    const label = `${cachedVersion.toUpperCase()} · ${variant === "cot" ? "CoT" : "No-CoT"}`;
    setMessages((prev) => [
      ...prev,
      newMessage("user", expression),
      newMessage("assistant", `Running GRPO optimization (${label}, max_iters=${maxIters})…`, {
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
        variant: backendVariant,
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
            `GRPO error: ${err.error}${err.detail ? `: ${JSON.stringify(err.detail).slice(0, 200)}` : ""}`,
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
  }, [input, status, variant, cachedVersion, maxIters, mode, setMessages, benchmarks]);

  // Auto-fire a live submission when the user picks a benchmark and the
  // backend is ready. Replaces the old "edit expression in textbox + click
  // submit" flow — the simplified UI surface is just the benchmark picker.
  useEffect(() => {
    if (mode !== "live") return;
    if (!selectedBenchmark) return;
    if (autoFiredFor.current === selectedBenchmark) return;
    if (!input.trim()) return; // wait for fetch to land
    if (replayState === "playing") return; // already running
    if (!status?.reachable) return;
    const backendVariant = resolveGrpoVariant(cachedVersion, variant);
    if (!backendVariant) return;
    const loaded = (status.variants ?? [])
      .filter((v) => v.loaded)
      .map((v) => v.variant);
    if (!loaded.includes(backendVariant)) return;
    autoFiredFor.current = selectedBenchmark;
    submit();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, selectedBenchmark, input, replayState, status, cachedVersion, variant]);

  const displayedSteps = steps.slice(0, displayCount);
  const theaterProgress = steps.length > 0 ? displayCount / steps.length : 0;

  // Live-mode availability mirrors the theater toggles' shape so the page
  // can use the same disable/toast logic against either source. Each entry
  // marks whether the corresponding (version, kind) pair has its backend
  // variant currently loaded.
  const liveAvailableVariants: GrpoCachedVariantInfo[] = ([
    ["v1", "cot"],
    ["v1", "no_cot"],
    ["v2", "cot"],
  ] as const).map(([version, kind]) => {
    const backend = resolveGrpoVariant(version, kind);
    const loaded = backend
      ? (status?.variants ?? []).some((v) => v.variant === backend && v.loaded)
      : false;
    return {
      version,
      kind,
      directory: backend ?? "",
      available: loaded,
    };
  });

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
        cachedVersion,
        setCachedVersion,
        cachedVariants,
        cachedRun,
        cachedBenchmarkNames,
        liveAvailableVariants,
        maxIters,
        setMaxIters,
        isRunning,
        submit,
        cancel,
        reset,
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
