"use client";

import { useEffect, useMemo, useState } from "react";
import { SolutionHeader } from "@/components/shared/solution-header";
import { BenchmarkSelector } from "@/components/shared/benchmark-selector";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { ModelPill } from "@/components/shared/model-pill";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ThinkBlock } from "@/components/shared/think-block";
import { MetricsCard } from "@/components/shared/metrics-card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { ToolCallStep } from "@/components/solutions/3-agentic/tool-call-step";
import { VerificationPanel, type VerificationResult } from "@/components/solutions/3-agentic/verification-panel";
import { CompilerFeedbackPanel } from "@/components/solutions/3-agentic/compiler-feedback-panel";
import { CostBreakdownPanel } from "@/components/solutions/3-agentic/cost-breakdown-panel";
import { StreamingAnswer } from "@/components/solutions/1-mcp/streaming-answer";
import { useAgentStream } from "@/lib/hooks/use-agent-stream";
import { useBenchmarks } from "@/lib/hooks/use-benchmarks";
import { useReplay } from "@/lib/hooks/use-replay";
import { getResult, agentApi, type ProviderInfo } from "@/lib/api";
import type { AgenticToolTraceEntry, BenchmarkResult, ChatMessage, ReplayMode } from "@/lib/types";
import { Card } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

function newMessage(role: ChatMessage["role"], content: string, extras: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    timestamp: Date.now(),
    ...extras,
  };
}

const CUSTOM_MODEL_VALUE = "__custom__";
const DEFAULT_MODEL_VALUE = "";

export default function Solution3Page() {
  const [mode, setMode] = useState<ReplayMode>("theater");
  const [selected, setSelected] = useState<string | null>(null);
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const { data: benchmarks } = useBenchmarks("3-agentic");

  // Provider + model pickers for the streaming live path. The model list
  // comes from the backend per provider; "" means "use the CLI default",
  // and CUSTOM_MODEL_VALUE shows a text input so users can try any model id.
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [providerName, setProviderName] = useState<string>("claude");
  const [modelChoice, setModelChoice] = useState<string>("");
  const [customModel, setCustomModel] = useState<string>("");
  const stream = useAgentStream();
  useEffect(() => {
    agentApi
      .listProviders()
      .then((r) => setProviders(r.providers))
      .catch(() => setProviders([]));
  }, []);

  // When provider changes, seed the model picker with its first curated
  // model (or default to "CLI default" when the adapter ships no menu).
  useEffect(() => {
    const p = providers.find((x) => x.name === providerName);
    if (!p) return;
    setModelChoice(p.models[0]?.id ?? "");
    setCustomModel("");
  }, [providerName, providers]);

  const currentProvider = providers.find((p) => p.name === providerName);
  const resolvedModel =
    modelChoice === CUSTOM_MODEL_VALUE ? customModel.trim() : modelChoice;

  const replay = useReplay<AgenticToolTraceEntry>({
    solution: "3-agentic",
    benchmark: selected,
    initialSpeed: 20,
  });

  useEffect(() => {
    if (!selected) return;
    setResult(null);
    getResult("3-agentic", selected).then(setResult).catch(() => setResult(null));
  }, [selected]);

  const [streamingMsgId, setStreamingMsgId] = useState<string | null>(null);

  // Push live stream output into the chat as it arrives.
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
    setMessages((prev) =>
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

  const runLive = (name: string) => {
    const modelLabel = resolvedModel || "default model";
    const placeholder = newMessage(
      "assistant",
      `Running ${providerName} · ${modelLabel} on "${name}" live…`,
      { pending: true },
    );
    setStreamingMsgId(placeholder.id);
    setMessages((prev) => [...prev, placeholder]);
    // Ask the backend to stream the provider run over SSE. The expression
    // is carried on the BenchmarkSummary payload when available (field
    // name varies across solutions); fall back to the empty string and
    // let the provider's prompt template source the expression itself.
    const bench = benchmarks.find((b) => b.name === name) as
      | { name: string; expression?: string }
      | undefined;
    const expression = bench?.expression ?? "";
    stream.start("/api/agent/stream/run-agentic", {
      provider: providerName,
      benchmark: name,
      expression,
      full_auto: true,
      // Only send `model` when non-empty; empty string means "let the CLI
      // pick its default", and the backend omits the --model flag.
      ...(resolvedModel ? { model: resolvedModel } : {}),
    });
  };

  const loadBenchmark = (name: string) => {
    setSelected(name);
    setMessages([
      newMessage(
        "user",
        mode === "live"
          ? `Run the FHE-Agentic pipeline live on "${name}".`
          : `Replay the cached agentic run of "${name}".`,
      ),
    ]);
    if (mode === "live") {
      runLive(name);
      getResult("3-agentic", name).then(setResult).catch(() => setResult(null));
    } else {
      setTimeout(() => replay.start(), 100);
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

  // Derive metrics once result is loaded
  const metricsRows = useMemo(() => {
    if (!result) return [];
    const s = result.metrics.symbolic;
    const e = result.metrics.execution;
    return [
      {
        label: "Multiplicative depth",
        before: s.before.multiplicative_depth,
        after: s.after.multiplicative_depth,
        lowerIsBetter: true,
        digits: 0,
      },
      {
        label: "Expression depth",
        before: s.before.expression_depth,
        after: s.after.expression_depth,
        lowerIsBetter: true,
        digits: 0,
      },
      {
        label: "Total operations",
        before: s.before.total_operations,
        after: s.after.total_operations,
        lowerIsBetter: true,
        digits: 0,
      },
      {
        label: "Execution time",
        before: e.before.execution_time_ms,
        after: e.after.execution_time_ms,
        lowerIsBetter: true,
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

  // Derive verification + compiler feedback from trace entries as they arrive
  const verification: VerificationResult[] = useMemo(() => {
    const items: VerificationResult[] = [
      { method: "random", status: "unknown" },
      { method: "symbolic", status: "unknown" },
      { method: "smt", status: "unknown" },
    ];
    for (const e of replay.entries) {
      if (e.tool === "verify_equivalence") {
        const output = e.output as Record<string, unknown> | undefined;
        const ok = output && (output.status === "equivalent" || output.status === "success");
        items[0] = { method: "random", status: ok ? "pass" : "fail" };
        items[1] = { method: "symbolic", status: ok ? "pass" : "unknown" };
        items[2] = { method: "smt", status: ok ? "pass" : "fail", detail: String(output?.message ?? "") };
      }
    }
    return items;
  }, [replay.entries]);

  const compilerRuns = useMemo(() => {
    const runs: Array<{ execMs: number | null; noiseBudget: number | null; label: string }> = [];
    replay.entries.forEach((e, i) => {
      if (e.tool === "run_veclang_expression" || e.tool === "run_veclang_expression_repeated") {
        const out = e.output as Record<string, unknown> | undefined;
        const exec = out?.execution_time_ms as number | undefined;
        const noise = (out?.remaining_noise_budget ?? out?.remaining_noise_budget_min) as number | undefined;
        runs.push({
          execMs: typeof exec === "number" ? exec : null,
          noiseBudget: typeof noise === "number" ? noise : null,
          label: `${e.tool} #${i + 1}`,
        });
      }
    });
    return runs;
  }, [replay.entries]);

  const progress = replay.totalEntries ? replay.currentIndex / replay.totalEntries : 0;

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={3}
        title="FHE-Agentic"
        tagline="Claude Code with tools, compiler feedback, and SMT verification"
        right={
          <>
            {mode === "live" && (
              <div className="flex items-center gap-1.5 text-[11px]">
                <span className="text-muted-foreground">Provider:</span>
                <Select
                  value={providerName}
                  onValueChange={(v) => v && setProviderName(v)}
                >
                  <SelectTrigger className="h-7 w-36">
                    <SelectValue placeholder="Pick provider…" />
                  </SelectTrigger>
                  <SelectContent>
                    {providers.length === 0 ? (
                      <SelectItem value="claude">claude</SelectItem>
                    ) : (
                      providers.map((p) => (
                        <SelectItem key={p.name} value={p.name}>
                          {p.label}
                        </SelectItem>
                      ))
                    )}
                  </SelectContent>
                </Select>
                <span className="text-muted-foreground">Model:</span>
                <Select
                  value={modelChoice}
                  onValueChange={(v) => setModelChoice(v ?? "")}
                >
                  <SelectTrigger className="h-7 w-52">
                    <SelectValue placeholder="Pick model…" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={DEFAULT_MODEL_VALUE}>
                      <span className="font-mono">(CLI default)</span>
                    </SelectItem>
                    {(currentProvider?.models ?? []).map((m) => (
                      <SelectItem key={m.id} value={m.id}>
                        <span className="font-mono">{m.label}</span>
                        {m.notes && (
                          <span className="ml-1 text-muted-foreground">· {m.notes}</span>
                        )}
                      </SelectItem>
                    ))}
                    <SelectItem value={CUSTOM_MODEL_VALUE}>custom…</SelectItem>
                  </SelectContent>
                </Select>
                {modelChoice === CUSTOM_MODEL_VALUE && (
                  <input
                    type="text"
                    value={customModel}
                    onChange={(e) => setCustomModel(e.target.value)}
                    placeholder="model id (e.g. gpt-5.3)"
                    className="h-7 w-44 rounded-md border bg-background px-2 font-mono text-[11px]"
                  />
                )}
              </div>
            )}
            <ModelPill />
            <ModeToggle mode={mode} onChange={setMode} />
          </>
        }
      />

      <div className="border-b bg-muted/40">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-2">
          <div className="w-64">
            <BenchmarkSelector
              benchmarks={benchmarks}
              value={selected}
              onChange={loadBenchmark}
              placeholder="Select benchmark…"
            />
          </div>
          <div className="min-w-0 flex-1">
            <PlaybackControls
              state={replay.state}
              progress={progress}
              speed={replay.speed}
              onPlayPause={() => (replay.state === "playing" ? replay.pause() : replay.start())}
              onRestart={replay.restart}
              onSkipToEnd={replay.skipToEnd}
              onSpeedChange={replay.setSpeed}
            />
          </div>
          <div className="text-xs text-muted-foreground">
            {replay.totalEntries
              ? `${replay.currentIndex} / ${replay.totalEntries} tool calls`
              : selected
                ? "Loading…"
                : ""}
          </div>
        </div>
      </div>

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <div className="flex h-[calc(100vh-14rem)] flex-col border-r">
          <ChatPanel messages={messages}>
            <ExpressionInput
              value={input}
              onChange={setInput}
              onSubmit={submit}
              placeholder="Type benchmark name (e.g. max_3) or a VecLang expression"
            />
          </ChatPanel>
          {result?.think && (
            <div className="border-t p-3">
              <ThinkBlock content={result.think} defaultOpen title="LLM reasoning" />
            </div>
          )}
        </div>

        <ScrollArea className="h-[calc(100vh-14rem)]">
          <div className="grid grid-cols-1 gap-3 p-4 md:grid-cols-2">
            <Card className="col-span-full p-3">
              <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                Tool trace
              </div>
              <div className="flex flex-col gap-1.5">
                {replay.entries.length === 0 && (
                  <div className="rounded-md border border-dashed bg-muted/20 p-4 text-center text-xs text-muted-foreground">
                    Pick a benchmark above to replay the agent&apos;s tool calls.
                  </div>
                )}
                {replay.entries.map((e, i) => (
                  <ToolCallStep
                    key={i}
                    index={i}
                    tool={e.tool}
                    elapsedMs={e.elapsed_ms}
                    inputs={e.inputs}
                    output={e.output}
                    error={e.error}
                  />
                ))}
              </div>
            </Card>

            <VerificationPanel results={verification} />
            <CompilerFeedbackPanel
              runs={compilerRuns}
              referenceMs={result?.metrics.execution.before.execution_time_ms ?? null}
            />
            <CostBreakdownPanel
              operationCounts={result?.metrics.symbolic.after.operation_counts as Record<string, number> | undefined}
            />
            <MetricsCard title="Metrics" rows={metricsRows} />
          </div>
        </ScrollArea>
      </div>
    </div>
  );
}
