"use client";

import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { useBenchmarks } from "@/lib/hooks/use-benchmarks";
import { useReplay } from "@/lib/hooks/use-replay";
import { useEvolveStream, type UseEvolveStreamResult } from "@/lib/hooks/use-evolve-stream";
import {
  getResult,
  getEvolveCheckpoint,
  getEvolveCachedBenchmarks,
  getEvolveCachedConfigs,
  type BenchmarkSummary,
  type CheckpointData,
  type EvolveVersion,
  type EvolveLiveOptions,
  type EvolveConfig,
  type EvolveConfigInfo,
} from "@/lib/api";
import type { BenchmarkResult, ChatMessage, EvolutionTraceEntry, ReplayMode } from "@/lib/types";
import { EvolutionStepCard } from "@/components/solutions/4-evolve/evolution-step-card";

// Per-version defaults for the live-mode toggles. v1 ignores these (its
// config schema lacks the fields and reflection is hardcoded on); we still
// track state for both so the UI can switch versions without losing user
// selections, and so the picker can show v1 controls disabled.
const DEFAULT_LIVE_OPTIONS: Record<EvolveVersion, Required<EvolveLiveOptions>> = {
  v1: {
    reflection: true, // hardcoded in v1
    stagnation_diagnosis: false,
    breakthrough_guidance: false,
    skill_memory: false,
  },
  v2: {
    reflection: true, // c3 default
    stagnation_diagnosis: false,
    breakthrough_guidance: false,
    skill_memory: false,
  },
};

function newMessage(
  role: ChatMessage["role"],
  content: string,
  extras: Partial<ChatMessage> = {},
): ChatMessage {
  return { id: crypto.randomUUID(), role, content, timestamp: Date.now(), ...extras };
}

type MetricRow = {
  label: string;
  before: number | null | undefined;
  after: number | null | undefined;
  lowerIsBetter?: boolean;
  digits: number;
  unit?: string;
};

interface EvolveSessionContextType {
  mode: ReplayMode;
  setMode: (mode: ReplayMode) => void;
  selected: string | null;
  result: BenchmarkResult | null;
  checkpoint: CheckpointData | null;
  input: string;
  setInput: (v: string) => void;
  messages: ChatMessage[];
  benchmarks: BenchmarkSummary[];
  replay: ReturnType<typeof useReplay<EvolutionTraceEntry>>;
  evolve: UseEvolveStreamResult;
  isRunning: boolean;
  stopAll: () => void;
  liveRunning: boolean;
  loadBenchmark: (name: string) => void;
  submit: () => void;
  /** Wipe the trace, cancel any in-flight stream, clear selection. */
  reset: () => void;
  metricsRows: MetricRow[];
  progress: number;
  // Version + live toggles.
  version: EvolveVersion;
  setVersion: (v: EvolveVersion) => void;
  liveOptions: Required<EvolveLiveOptions>;
  setLiveOption: <K extends keyof EvolveLiveOptions>(
    key: K,
    value: NonNullable<EvolveLiveOptions[K]>,
  ) => void;
  // v2 ablation config (cached/theater mode only). null when v1 is active.
  config: EvolveConfig;
  setConfig: (c: EvolveConfig) => void;
  availableConfigs: EvolveConfigInfo[];
  // Cached benchmarks list scoped to the currently selected (version, config).
  cachedBenchmarks: string[];
  cachedBenchmarksLoading: boolean;
}

const EvolveSessionContext = createContext<EvolveSessionContextType | null>(null);

export function useEvolveSession() {
  const ctx = useContext(EvolveSessionContext);
  if (!ctx) throw new Error("useEvolveSession must be used within EvolveSessionProvider");
  return ctx;
}

export function EvolveSessionProvider({ children }: { children: ReactNode }) {
  const [mode, setMode] = useState<ReplayMode>("theater");
  const [selected, setSelected] = useState<string | null>(null);
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [checkpoint, setCheckpoint] = useState<CheckpointData | null>(null);
  const [input, setInput] = useState("");
  const [liveMessages, setLiveMessages] = useState<ChatMessage[]>([]);
  const [theaterMessages, setTheaterMessages] = useState<ChatMessage[]>([]);
  const messages = mode === "live" ? liveMessages : theaterMessages;

  const [version, setVersionState] = useState<EvolveVersion>("v2");
  const [config, setConfigState] = useState<EvolveConfig>("c3");
  const [availableConfigs, setAvailableConfigs] = useState<EvolveConfigInfo[]>([]);
  const [liveOptionsByVersion, setLiveOptionsByVersion] = useState<
    Record<EvolveVersion, Required<EvolveLiveOptions>>
  >(() => ({ v1: { ...DEFAULT_LIVE_OPTIONS.v1 }, v2: { ...DEFAULT_LIVE_OPTIONS.v2 } }));
  const liveOptions = liveOptionsByVersion[version];

  // Fetch the v2 ablation config catalogue once (and again whenever
  // version changes — for v1 we get back an empty array and just hide
  // the picker).
  useEffect(() => {
    let cancelled = false;
    getEvolveCachedConfigs(version)
      .then((res) => {
        if (cancelled) return;
        setAvailableConfigs(res.configs);
      })
      .catch(() => {
        if (cancelled) return;
        setAvailableConfigs([]);
      });
    return () => {
      cancelled = true;
    };
  }, [version]);

  const setLiveOption: EvolveSessionContextType["setLiveOption"] = (key, value) => {
    setLiveOptionsByVersion((prev) => ({
      ...prev,
      [version]: { ...prev[version], [key]: value },
    }));
  };

  // Cached benchmark names keyed by `${version}:${config}` so switching back
  // and forth between versions/configs doesn't refetch.
  const cacheKey = version === "v2" ? `v2:${config}` : "v1";
  const [cachedByKey, setCachedByKey] = useState<Record<string, string[]>>({});
  const [cachedBenchmarksLoading, setCachedBenchmarksLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setCachedBenchmarksLoading(true);
    const cfgArg = version === "v2" ? config : undefined;
    getEvolveCachedBenchmarks(version, cfgArg)
      .then((res) => {
        if (cancelled) return;
        setCachedByKey((prev) => ({ ...prev, [cacheKey]: res.benchmarks }));
      })
      .catch(() => {
        if (cancelled) return;
        setCachedByKey((prev) => ({ ...prev, [cacheKey]: [] }));
      })
      .finally(() => {
        if (cancelled) return;
        setCachedBenchmarksLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [version, config, cacheKey]);

  const cachedBenchmarks = cachedByKey[cacheKey] ?? [];

  const setVersion = (v: EvolveVersion) => {
    if (v === version) return;
    setVersionState(v);
    // Switching version invalidates any in-flight selection because the
    // cached run set is per-(version,config). Reset to c3 (the demo
    // baseline) on every version switch.
    setConfigState("c3");
    setSelected(null);
    setResult(null);
    setCheckpoint(null);
    setLiveMessages([]);
    setTheaterMessages([]);
  };

  const setConfig = (c: EvolveConfig) => {
    if (c === config) return;
    setConfigState(c);
    // Switching config invalidates the selection (different ablation has
    // a different benchmark coverage).
    setSelected(null);
    setResult(null);
    setCheckpoint(null);
    setTheaterMessages([]);
  };

  const { data: benchmarks } = useBenchmarks("4-evolve");

  const replay = useReplay<EvolutionTraceEntry>({
    solution: "4-evolve",
    benchmark: selected,
    initialSpeed: 50,
    version,
    config: version === "v2" ? config : undefined,
    onEntry: (entry) => {
      setTheaterMessages((prev) => {
        const m = entry.metadata ?? {};
        const scoreBefore = entry.parent_metrics?.combined_score as number | undefined;
        const scoreAfter = entry.child_metrics?.combined_score as number | undefined;
        const deltaText =
          scoreBefore != null && scoreAfter != null
            ? `${scoreBefore.toFixed(1)} → ${scoreAfter.toFixed(1)}`
            : "";
        return [
          ...prev,
          newMessage(
            "tool",
            `iter ${entry.iteration} · island ${entry.island_id} · ${(m as Record<string, unknown>).mutation_type ?? "?"} · ${(m as Record<string, unknown>).model_used ?? "?"}  ${deltaText}`,
            { metadata: { entry }, render: <EvolutionStepCard entry={entry} /> },
          ),
        ];
      });
    },
  });

  useEffect(() => {
    if (!selected) return;
    setResult(null);
    setCheckpoint(null);
    const cfgArg = version === "v2" ? config : undefined;
    getResult("4-evolve", selected, version, cfgArg)
      .then(setResult)
      .catch(() => setResult(null));
    getEvolveCheckpoint(selected, version, cfgArg)
      .then(setCheckpoint)
      .catch(() => setCheckpoint(null));
  }, [selected, version, config]);

  const evolve = useEvolveStream();
  const liveRunning = evolve.status === "connecting" || evolve.status === "streaming";
  const lastIterationIdx = useRef<number>(0);

  useEffect(() => {
    if (mode !== "live") {
      lastIterationIdx.current = evolve.iterations.length;
      return;
    }
    if (evolve.iterations.length <= lastIterationIdx.current) return;
    const fresh = evolve.iterations.slice(lastIterationIdx.current);
    lastIterationIdx.current = evolve.iterations.length;
    setLiveMessages((prev) => [
      ...prev,
      ...fresh.map((entry) => {
        const m = entry.metadata ?? {};
        const scoreBefore = entry.parent_metrics?.combined_score as number | undefined;
        const scoreAfter = entry.child_metrics?.combined_score as number | undefined;
        const deltaText =
          scoreBefore != null && scoreAfter != null
            ? `${Number(scoreBefore).toFixed(1)} → ${Number(scoreAfter).toFixed(1)}`
            : "";
        return newMessage(
          "tool",
          `iter ${entry.iteration} · island ${entry.island_id} · ${(m as Record<string, unknown>).mutation_type ?? "?"} · ${(m as Record<string, unknown>).model_used ?? "?"}  ${deltaText}`,
          { metadata: { entry }, render: <EvolutionStepCard entry={entry} /> },
        );
      }),
    ]);
  }, [evolve.iterations, mode]);

  const lastAnnouncedStatus = useRef<typeof evolve.status | null>(null);
  useEffect(() => {
    if (evolve.status === lastAnnouncedStatus.current) return;
    if (["completed", "cancelled", "error"].includes(evolve.status)) {
      lastAnnouncedStatus.current = evolve.status;
      const elapsed = evolve.result?.elapsedSeconds;
      const msg =
        evolve.status === "completed"
          ? `Live evolution complete${elapsed != null ? ` (${elapsed.toFixed(1)}s)` : ""}.`
          : evolve.status === "cancelled"
            ? "Live run cancelled."
            : `Live run failed: ${evolve.errorMessage ?? "unknown error"}`;
      setLiveMessages((prev) => [...prev, newMessage("assistant", msg)]);
    } else if (evolve.status === "connecting" || evolve.status === "streaming") {
      lastAnnouncedStatus.current = evolve.status;
    }
  }, [evolve.status, evolve.errorMessage, evolve.result?.elapsedSeconds]);

  const runLive = (args: { benchmark?: string; expression?: string }) => {
    const label = args.benchmark
      ? `"${args.benchmark}"`
      : `custom expression (${(args.expression ?? "").slice(0, 40)}…)`;
    // Build the toggle payload — only fields the version actually supports.
    // v1 ignores everything; v2 uses all four.
    const live_options =
      version === "v2"
        ? {
            reflection: liveOptions.reflection,
            stagnation_diagnosis: liveOptions.stagnation_diagnosis,
            breakthrough_guidance: liveOptions.breakthrough_guidance,
            skill_memory: liveOptions.skill_memory,
          }
        : undefined;
    const togglesText =
      version === "v2"
        ? ` · ${[
            liveOptions.reflection ? "reflection" : null,
            liveOptions.stagnation_diagnosis ? "stagnation" : null,
            liveOptions.breakthrough_guidance ? "guidance" : null,
            liveOptions.skill_memory ? "skill-memory" : null,
          ]
            .filter(Boolean)
            .join(" + ") || "bare"}`
        : "";
    setLiveMessages((prev) => [
      ...prev,
      newMessage(
        "assistant",
        `Running FHE-Evolve ${version === "v1" ? "Scalar" : "MOQD"} live on ${label}${togglesText}. Progress streams below; this can take a long time.`,
      ),
    ]);
    evolve.start({ ...args, keep_output: true, version, live_options });
  };

  const loadBenchmark = (name: string) => {
    setSelected(name);
    if (mode === "live") {
      setLiveMessages([newMessage("user", `Run FHE-Evolve live on "${name}".`)]);
      runLive({ benchmark: name });
    } else {
      setTheaterMessages([newMessage("user", `Replay the cached evolve run of "${name}".`)]);
      setTimeout(() => replay.start(), 100);
    }
  };

  const submit = () => {
    const trimmed = input.trim();
    if (!trimmed) return;
    const match = benchmarks.find((b) => b.name === trimmed);
    if (match) {
      loadBenchmark(match.name);
    } else if (mode === "live" && trimmed.startsWith("(")) {
      setSelected(null);
      setLiveMessages([newMessage("user", "Run FHE-Evolve live on a custom expression.")]);
      runLive({ expression: trimmed });
    } else if (benchmarks.length > 0) {
      loadBenchmark(benchmarks[0].name);
    }
    setInput("");
  };

  const isRunning = liveRunning || replay.state === "playing" || replay.state === "loading";

  const stopAll = () => {
    if (liveRunning) evolve.stop();
    else replay.pause();
  };

  const reset = () => {
    if (liveRunning) evolve.stop();
    else replay.pause();
    setSelected(null);
    setResult(null);
    setCheckpoint(null);
    setLiveMessages([]);
    setTheaterMessages([]);
    setInput("");
  };

  const metricsRows = useMemo((): MetricRow[] => {
    if (!result) return [];
    const s = result.metrics.symbolic;
    const e = result.metrics.execution;
    return [
      {
        label: "Multiplicative depth",
        before: s.before.multiplicative_depth,
        after: s.after.multiplicative_depth,
        digits: 0,
      },
      {
        label: "Total operations",
        before: s.before.total_operations,
        after: s.after.total_operations,
        digits: 0,
      },
      {
        label: "Execution time",
        before: e.before.execution_time_ms,
        after: e.after.execution_time_ms,
        digits: 1,
        unit: "ms",
      },
      {
        label: "Noise budget",
        before: e.before.remaining_noise_budget,
        after: e.after.remaining_noise_budget,
        lowerIsBetter: false,
        digits: 0,
      },
    ];
  }, [result]);

  const progress = replay.totalEntries ? replay.currentIndex / replay.totalEntries : 0;

  return (
    <EvolveSessionContext.Provider
      value={{
        mode,
        setMode,
        selected,
        result,
        checkpoint,
        input,
        setInput,
        messages,
        benchmarks,
        replay,
        evolve,
        isRunning,
        stopAll,
        liveRunning,
        loadBenchmark,
        submit,
        reset,
        metricsRows,
        progress,
        version,
        setVersion,
        liveOptions,
        setLiveOption,
        config,
        setConfig,
        availableConfigs,
        cachedBenchmarks,
        cachedBenchmarksLoading,
      }}
    >
      {children}
    </EvolveSessionContext.Provider>
  );
}
