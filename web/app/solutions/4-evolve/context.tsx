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
import { getResult, getEvolveCheckpoint, type BenchmarkSummary, type CheckpointData } from "@/lib/api";
import type { BenchmarkResult, ChatMessage, EvolutionTraceEntry, ReplayMode } from "@/lib/types";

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
  metricsRows: MetricRow[];
  progress: number;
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

  const { data: benchmarks } = useBenchmarks("4-evolve");

  const replay = useReplay<EvolutionTraceEntry>({
    solution: "4-evolve",
    benchmark: selected,
    initialSpeed: 50,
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
            { metadata: { entry } },
          ),
        ];
      });
    },
  });

  useEffect(() => {
    if (!selected) return;
    setResult(null);
    setCheckpoint(null);
    getResult("4-evolve", selected).then(setResult).catch(() => setResult(null));
    getEvolveCheckpoint(selected).then(setCheckpoint).catch(() => setCheckpoint(null));
  }, [selected]);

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
          { metadata: { entry } },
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
    setLiveMessages((prev) => [
      ...prev,
      newMessage(
        "assistant",
        `Running FHE-Evolve live on ${label}. Progress streams below; this can take a long time.`,
      ),
    ]);
    evolve.start({ ...args, keep_output: true });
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
        metricsRows,
        progress,
      }}
    >
      {children}
    </EvolveSessionContext.Provider>
  );
}
