"use client";

import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { AgentTraceInline } from "@/components/solutions/3-agentic/agent-trace-inline";
import { StreamingAnswer } from "@/components/solutions/1-mcp/streaming-answer";
import { useAgentStream, type UseAgentStreamResult } from "@/lib/hooks/use-agent-stream";
import { useBenchmarks } from "@/lib/hooks/use-benchmarks";
import { useReplay } from "@/lib/hooks/use-replay";
import {
  getResult,
  agentApi,
  listAgenticVariants,
  type ProviderInfo,
  type BenchmarkSummary,
  type AgenticVariantId,
  type AgenticVariantInfo,
} from "@/lib/api";
import type { AgenticToolTraceEntry, BenchmarkResult, ChatMessage, ReplayMode } from "@/lib/types";
import type { VerificationResult } from "@/components/solutions/3-agentic/verification-panel";

export const CUSTOM_MODEL_VALUE = "__custom__";
export const DEFAULT_MODEL_VALUE = "";

function newMessage(
  role: ChatMessage["role"],
  content: string,
  extras: Partial<ChatMessage> = {},
): ChatMessage {
  return { id: crypto.randomUUID(), role, content, timestamp: Date.now(), ...extras };
}

type CompilerRun = { execMs: number | null; noiseBudget: number | null; label: string };
type MetricRow = {
  label: string;
  before: number | null;
  after: number | null;
  lowerIsBetter: boolean;
  digits: number;
  unit?: string;
};
type ReplayReturn = ReturnType<typeof useReplay<AgenticToolTraceEntry>>;

interface AgenticSessionContextType {
  mode: ReplayMode;
  setMode: (mode: ReplayMode) => void;
  selected: string | null;
  result: BenchmarkResult | null;
  messages: ChatMessage[];
  input: string;
  setInput: (v: string) => void;
  stream: UseAgentStreamResult;
  replay: ReplayReturn;
  providers: ProviderInfo[];
  providerName: string;
  setProviderName: (v: string) => void;
  modelChoice: string;
  setModelChoice: (v: string) => void;
  customModel: string;
  setCustomModel: (v: string) => void;
  benchmarks: BenchmarkSummary[];
  loadBenchmark: (name: string) => void;
  submit: () => void;
  isRunning: boolean;
  stopAll: () => void;
  liveAnswerJson: Record<string, unknown> | null;
  metricsRows: MetricRow[];
  verification: VerificationResult[];
  compilerRuns: CompilerRun[];
  progress: number;
  currentProvider: ProviderInfo | undefined;
  resolvedModel: string;
  // Theater-mode variant catalogue (cached on-disk runs the user can replay).
  agenticVariant: AgenticVariantId;
  setAgenticVariant: (v: AgenticVariantId) => void;
  agenticVariants: AgenticVariantInfo[];
  activeVariantInfo: AgenticVariantInfo | null;
  /** Expand all tool-call steps in the trace panel. */
  expandAll: boolean;
  setExpandAll: (v: boolean) => void;
  /** Wipe the trace, cancel any in-flight stream, clear the selection. */
  reset: () => void;
}

const AgenticSessionContext = createContext<AgenticSessionContextType | null>(null);

export function useAgenticSession() {
  const ctx = useContext(AgenticSessionContext);
  if (!ctx) throw new Error("useAgenticSession must be used within AgenticSessionProvider");
  return ctx;
}

export function AgenticSessionProvider({ children }: { children: ReactNode }) {
  const [mode, setMode] = useState<ReplayMode>("theater");
  const [selected, setSelected] = useState<string | null>(null);
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [liveMessages, setLiveMessages] = useState<ChatMessage[]>([]);
  const [theaterMessages, setTheaterMessages] = useState<ChatMessage[]>([]);
  const messages = mode === "live" ? liveMessages : theaterMessages;
  const [input, setInput] = useState("");
  const [streamingMsgId, setStreamingMsgId] = useState<string | null>(null);
  const [theaterMsgId, setTheaterMsgId] = useState<string | null>(null);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [providerName, setProviderName] = useState<string>("claude");
  const [modelChoice, setModelChoice] = useState<string>("");
  const [customModel, setCustomModel] = useState<string>("");
  const [agenticVariant, setAgenticVariantState] =
    useState<AgenticVariantId>("claude_with_exec");
  const [agenticVariants, setAgenticVariants] = useState<AgenticVariantInfo[]>([]);
  const [expandAll, setExpandAll] = useState(false);

  const { data: benchmarks } = useBenchmarks("3-agentic", { agenticVariant });
  const stream = useAgentStream();

  const replay = useReplay<AgenticToolTraceEntry>({
    solution: "3-agentic",
    benchmark: selected,
    initialSpeed: 3,
    agenticVariant,
  });

  const activeVariantInfo =
    agenticVariants.find((v) => v.id === agenticVariant) ?? null;

  // Fetch the variant catalogue once. Filters out anything not present on
  // disk so the picker can't offer a dead option.
  useEffect(() => {
    let cancelled = false;
    listAgenticVariants()
      .then((r) => {
        if (cancelled) return;
        setAgenticVariants(r.variants);
        // If the persisted/default variant isn't actually available, fall
        // back to the server-reported default.
        if (!r.variants.some((v) => v.id === agenticVariant)) {
          setAgenticVariantState(r.default);
        }
      })
      .catch(() => {
        if (cancelled) return;
        setAgenticVariants([]);
      });
    return () => {
      cancelled = true;
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const setAgenticVariant = (v: AgenticVariantId) => {
    if (v === agenticVariant) return;
    setAgenticVariantState(v);
    // Switching variant invalidates the in-flight selection — different
    // variants have different cached benchmark coverage. Clear all
    // model-specific UI state so the panes don't mix stale verification
    // logs from the previous variant with the next one.
    setSelected(null);
    setResult(null);
    setLiveMessages([]);
    setTheaterMessages([]);
  };

  useEffect(() => {
    agentApi
      .listProviders()
      .then((r) => setProviders(r.providers))
      .catch(() => setProviders([]));
  }, []);

  useEffect(() => {
    const p = providers.find((x) => x.name === providerName);
    if (!p) return;
    setModelChoice(p.models[0]?.id ?? "");
    setCustomModel("");
  }, [providerName, providers]);

  useEffect(() => {
    if (!selected || mode === "live") {
      if (mode === "live") setResult(null);
      return;
    }
    setResult(null);
    getResult("3-agentic", selected, undefined, undefined, agenticVariant)
      .then(setResult)
      .catch(() => setResult(null));
  }, [selected, mode, agenticVariant]);

  const currentProvider = providers.find((p) => p.name === providerName);
  const resolvedModel =
    modelChoice === CUSTOM_MODEL_VALUE ? customModel.trim() : modelChoice;

  // Push live stream state into the live chat message as it arrives.
  useEffect(() => {
    if (!streamingMsgId) return;
    const active =
      stream.status === "connecting" ||
      stream.status === "thinking" ||
      stream.status === "streaming";
    const terminal =
      stream.status === "completed" ||
      stream.status === "cancelled" ||
      stream.status === "error";
    setLiveMessages((prev) =>
      prev.map((m) =>
        m.id === streamingMsgId
          ? {
              ...m,
              pending: active,
              content: terminal
                ? stream.status === "cancelled"
                  ? "Stopped by user."
                  : stream.status === "error"
                    ? `Error: ${stream.errorMessage ?? "unknown"}`
                    : "Live run complete."
                : active
                  ? stream.status === "streaming"
                    ? "Streaming…"
                    : "Connecting…"
                  : m.content,
              render: (
                <StreamingAnswer
                  status={stream.status}
                  answer={stream.answer}
                  thinking={stream.thinking}
                  toolCalls={stream.toolCalls}
                  errorMessage={stream.errorMessage}
                  onStop={stream.stop}
                  canResume={Boolean(stream.session?.resumable && stream.session?.threadId)}
                  onResume={() => stream.resume()}
                />
              ),
            }
          : m,
      ),
    );
  }, [
    streamingMsgId,
    stream.status,
    stream.answer,
    stream.thinking,
    stream.toolCalls,
    stream.errorMessage,
    stream.stop,
  ]);

  // Update theater message render as replay entries stream in.
  useEffect(() => {
    if (!theaterMsgId) return;
    const isPlaying = replay.state === "playing" || replay.state === "loading";
    const isDone = replay.state === "completed";
    setTheaterMessages((prev) =>
      prev.map((m) =>
        m.id === theaterMsgId
          ? {
              ...m,
              pending: isPlaying && replay.entries.length === 0,
              render:
                replay.entries.length > 0 || isDone ? (
                  <AgentTraceInline
                    entries={replay.entries}
                    isPlaying={isPlaying}
                    isDone={isDone}
                    think={isDone ? result?.think : null}
                    expandAll={expandAll}
                  />
                ) : undefined,
            }
          : m,
      ),
    );
  }, [theaterMsgId, replay.entries, replay.state, result?.think, expandAll]);

  const isRunning = useMemo(() => {
    if (mode === "live") {
      return (
        stream.status === "connecting" ||
        stream.status === "thinking" ||
        stream.status === "streaming"
      );
    }
    return replay.state === "playing" || replay.state === "loading";
  }, [mode, stream.status, replay.state]);

  const stopAll = () => {
    if (mode === "live") stream.stop();
    else replay.pause();
  };

  const reset = () => {
    stream.stop();
    replay.pause();
    setSelected(null);
    setResult(null);
    setLiveMessages([]);
    setTheaterMessages([]);
    setStreamingMsgId(null);
    setTheaterMsgId(null);
    setInput("");
  };

  // Map the FHE-Agentic variant ``model_id`` to the matching provider CLI
  // + concrete model string. Without this the live runner defaults to
  // ``claude -p`` even when the user picked Kimi or Codex in the model
  // dropdown — that was the bug showing claude-opus-4-7 in kimi/codex live
  // sessions.
  const variantToProviderModel = (variantId: string): { provider: string; model?: string } => {
    switch (variantId) {
      case "codex_v3":
      case "codex_no_exec":
        // Let the codex CLI pick its own default model — passing an explicit
        // model string causes a 404 on accounts where that model isn't available.
        return { provider: "codex" };
      case "kimi":
        return { provider: "opencode", model: "openrouter/moonshotai/kimi-k2-thinking" };
      case "haiku_no_exec":
        // Route through opencode+OpenRouter: the bare `claude` CLI has no
        // login inside the Docker backend, so claude-provider live runs exit 1.
        return { provider: "opencode", model: "openrouter/anthropic/claude-haiku-4.5" };
      case "claude_no_exec":
      case "claude_with_exec":
      default:
        // Same reason as haiku: opencode+OpenRouter is the only live path that
        // works in-container. Theater mode still replays the real Claude Code runs.
        return { provider: "opencode", model: "openrouter/anthropic/claude-sonnet-4.6" };
    }
  };

  const runLive = (name: string) => {
    const { provider: liveProvider, model: liveModel } = variantToProviderModel(agenticVariant);
    const modelLabel = liveModel || "default model";
    const placeholder = newMessage(
      "assistant",
      `Running ${liveProvider} · ${modelLabel} on "${name}" live…`,
      { pending: true },
    );
    setStreamingMsgId(placeholder.id);
    setLiveMessages((prev) => [...prev, placeholder]);
    const bench = benchmarks.find((b) => b.name === name) as
      | { name: string; expression?: string }
      | undefined;
    const expression = bench?.expression ?? "";
    // variantToProviderModel is authoritative for the (provider, model) pair.
    // Never fall back to resolvedModel here — it's set from the legacy model
    // picker (which still defaults to claude's first model) and would leak
    // claude-opus-4-7 into a codex/kimi call, causing 400s.
    stream.start("/api/agent/stream/run-agentic", {
      provider: liveProvider,
      benchmark: name,
      expression,
      full_auto: true,
      ...(liveModel ? { model: liveModel } : {}),
    });
  };

  const loadBenchmark = (name: string) => {
    setSelected(name);
    if (mode === "live") {
      setLiveMessages([newMessage("user", `Run the FHE-Agentic pipeline live on "${name}".`)]);
      runLive(name);
    } else {
      const userMsg = newMessage("user", `Replay the cached agentic run of "${name}".`);
      const hasTrace = activeVariantInfo?.has_trace ?? true;
      if (hasTrace) {
        const agentMsg = newMessage("assistant", "", { pending: true });
        setTheaterMsgId(agentMsg.id);
        setTheaterMessages([userMsg, agentMsg]);
        setTimeout(() => replay.start(), 100);
      } else {
        // Summary-only variant — skip the replay attempt and just show the
        // saved think + metrics once getResult lands.
        setTheaterMsgId(null);
        setTheaterMessages([
          userMsg,
          newMessage(
            "assistant",
            `${activeVariantInfo?.label ?? "This variant"} has no per-step trace cached. Showing the saved summary.`,
          ),
        ]);
      }
    }
  };

  const submit = () => {
    const trimmed = input.trim();
    if (!trimmed) return;
    const match = benchmarks.find((b) => b.name === trimmed);
    if (match) loadBenchmark(match.name);
    else if (trimmed.startsWith("(") && benchmarks.length > 0) {
      loadBenchmark(benchmarks[0].name);
    }
    setInput("");
  };

  const toolIs = (tool: string | null, basename: string) =>
    !!tool && (tool === basename || tool.includes(basename));

  const liveAnswerJson = useMemo(() => {
    if (mode !== "live" || !stream.answer) return null;
    const sentinel = "__RESULT__\n";
    const sentinelIdx = stream.answer.indexOf(sentinel);
    const searchIn =
      sentinelIdx !== -1 ? stream.answer.slice(sentinelIdx + sentinel.length) : stream.answer;
    const start = searchIn.indexOf("{");
    if (start === -1) return null;
    try {
      return JSON.parse(searchIn.slice(start)) as Record<string, unknown>;
    } catch {
      return null;
    }
  }, [mode, stream.answer]);

  const metricsRows = useMemo((): MetricRow[] => {
    const ans = liveAnswerJson?.metrics as Record<string, unknown> | undefined;
    const liveCompleted = mode === "live" && stream.status === "completed" && ans != null;
    const storedS = result?.metrics?.symbolic;
    const hasStoredS =
      !liveCompleted &&
      (storedS?.before?.multiplicative_depth != null || storedS?.before?.total_operations != null);
    const s = (hasStoredS ? storedS : ans?.symbolic) as
      | Record<string, Record<string, number | null>>
      | undefined;
    const storedE = result?.metrics?.execution;
    const hasStoredE = !liveCompleted && storedE?.before?.execution_time_ms != null;
    const e = (hasStoredE ? storedE : ans?.execution) as
      | Record<string, Record<string, number | null>>
      | undefined;
    return [
      {
        label: "Multiplicative depth",
        before: s?.before?.multiplicative_depth ?? null,
        after: s?.after?.multiplicative_depth ?? null,
        lowerIsBetter: true,
        digits: 0,
      },
      {
        label: "Expression depth",
        before: s?.before?.expression_depth ?? null,
        after: s?.after?.expression_depth ?? null,
        lowerIsBetter: true,
        digits: 0,
      },
      {
        label: "Total operations",
        before: s?.before?.total_operations ?? null,
        after: s?.after?.total_operations ?? null,
        lowerIsBetter: true,
        digits: 0,
      },
      {
        label: "Execution time",
        before: e?.before?.execution_time_ms ?? null,
        after: e?.after?.execution_time_ms ?? null,
        lowerIsBetter: true,
        digits: 1,
        unit: "ms",
      },
      {
        label: "Noise budget",
        before: e?.before?.remaining_noise_budget ?? null,
        after: e?.after?.remaining_noise_budget ?? null,
        lowerIsBetter: false,
        digits: 0,
      },
    ];
  }, [mode, result, liveAnswerJson, stream.status]);

  const verification: VerificationResult[] = useMemo(() => {
    const items: VerificationResult[] = [
      { method: "random", status: "unknown" },
      { method: "symbolic", status: "unknown" },
      { method: "smt", status: "unknown" },
    ];
    const sources: Array<{ tool: string | null; output: unknown }> =
      mode === "live"
        ? stream.toolCalls.map((tc) => ({ tool: tc.tool, output: tc.result }))
        : replay.entries.map((e) => ({ tool: e.tool, output: e.output }));
    for (const e of sources) {
      if (toolIs(e.tool, "verify_equivalence")) {
        const out = e.output as Record<string, unknown> | undefined;
        const status = out?.status as string | undefined;
        const msg = String(out?.message ?? "");
        const smtResult = out?.smt_result as Record<string, unknown> | undefined;
        items[0] = {
          method: "random",
          status: status === "proved" ? "pass" : status === "disproved" ? "fail" : "unknown",
        };
        items[1] = {
          method: "symbolic",
          status: msg.includes("Symbolic normalization proved") ? "pass" : "unknown",
        };
        const smtStatus = smtResult?.status as string | undefined;
        items[2] = {
          method: "smt",
          status: smtStatus === "proved" ? "pass" : smtStatus === "disproved" ? "fail" : "unknown",
          detail: smtStatus ? msg : undefined,
        };
      }
    }
    if (mode === "live" && stream.status === "completed" && liveAnswerJson) {
      const think = String(liveAnswerJson?.think ?? "");
      if (think) {
        const proved = think.includes("proved") || think.includes("equivalent");
        const disproved = think.includes("disproved") || think.includes("not equivalent");
        const symbolic =
          think.includes("Symbolic normalization proved") ||
          (think.includes("symbolic") && proved);
        const smtProved = think.includes("SMT") && proved && !disproved;
        items[0] = { method: "random", status: proved ? "pass" : disproved ? "fail" : "unknown" };
        items[1] = { method: "symbolic", status: symbolic ? "pass" : "unknown" };
        items[2] = { method: "smt", status: smtProved ? "pass" : "unknown" };
      }
    }
    return items;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, replay.entries, stream.toolCalls, stream.status, liveAnswerJson]);

  const compilerRuns = useMemo((): CompilerRun[] => {
    const runs: CompilerRun[] = [];
    const sources: Array<{ tool: string | null; output: unknown }> =
      mode === "live"
        ? stream.toolCalls.map((tc) => ({ tool: tc.tool, output: tc.result }))
        : replay.entries.map((e) => ({ tool: e.tool, output: e.output }));
    sources.forEach((e, i) => {
      if (toolIs(e.tool, "run_veclang_expression")) {
        const out = e.output as Record<string, unknown> | undefined;
        const exec = out?.execution_time_ms as number | undefined;
        const noise = (out?.remaining_noise_budget ??
          out?.remaining_noise_budget_min) as number | undefined;
        runs.push({
          execMs: typeof exec === "number" ? exec : null,
          noiseBudget: typeof noise === "number" ? noise : null,
          label: `${e.tool} #${i + 1}`,
        });
      }
    });
    if (runs.length === 0 && mode === "live" && liveAnswerJson) {
      const ans = liveAnswerJson?.metrics as Record<string, unknown> | undefined;
      const exec = ans?.execution as
        | Record<string, Record<string, number | null>>
        | undefined;
      if (exec?.before || exec?.after) {
        if (
          exec.before?.execution_time_ms != null ||
          exec.before?.remaining_noise_budget != null
        ) {
          runs.push({
            execMs: exec.before.execution_time_ms ?? null,
            noiseBudget: exec.before.remaining_noise_budget ?? null,
            label: "baseline (from answer)",
          });
        }
        if (
          exec.after?.execution_time_ms != null ||
          exec.after?.remaining_noise_budget != null
        ) {
          runs.push({
            execMs: exec.after.execution_time_ms ?? null,
            noiseBudget: exec.after.remaining_noise_budget ?? null,
            label: "optimized (from answer)",
          });
        }
      }
    }
    return runs;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, replay.entries, stream.toolCalls, liveAnswerJson]);

  const progress = replay.totalEntries ? replay.currentIndex / replay.totalEntries : 0;

  return (
    <AgenticSessionContext.Provider
      value={{
        mode,
        setMode,
        selected,
        result,
        messages,
        input,
        setInput,
        stream,
        replay,
        providers,
        providerName,
        setProviderName,
        modelChoice,
        setModelChoice,
        customModel,
        setCustomModel,
        benchmarks,
        loadBenchmark,
        submit,
        isRunning,
        stopAll,
        liveAnswerJson,
        metricsRows,
        verification,
        compilerRuns,
        progress,
        currentProvider,
        resolvedModel,
        agenticVariant,
        setAgenticVariant,
        agenticVariants,
        activeVariantInfo,
        expandAll,
        setExpandAll,
        reset,
      }}
    >
      {children}
    </AgenticSessionContext.Provider>
  );
}
