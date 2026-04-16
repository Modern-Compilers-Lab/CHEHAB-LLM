"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { BarChart3Icon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { SolutionHeader } from "@/components/shared/solution-header";
import { BenchmarkSelector } from "@/components/shared/benchmark-selector";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { MetricsCard } from "@/components/shared/metrics-card";
import { ThinkBlock } from "@/components/shared/think-block";
import { Card } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { EvolutionTree } from "@/components/d3/evolution-tree";
import { ConvergenceChart } from "@/components/d3/convergence-chart";
import { MapElitesGrid } from "@/components/d3/map-elites-grid";
import { IslandView } from "@/components/solutions/4-evolve/island-view";
import { useBenchmarks } from "@/lib/hooks/use-benchmarks";
import { useReplay } from "@/lib/hooks/use-replay";
import { getResult, getEvolveCheckpoint, type CheckpointData, agentApi } from "@/lib/api";
import type { BenchmarkResult, ChatMessage, EvolutionTraceEntry, ReplayMode } from "@/lib/types";

function newMessage(role: ChatMessage["role"], content: string, extras: Partial<ChatMessage> = {}): ChatMessage {
  return { id: crypto.randomUUID(), role, content, timestamp: Date.now(), ...extras };
}

export default function Solution4Page() {
  const [mode, setMode] = useState<ReplayMode>("theater");
  const [selected, setSelected] = useState<string | null>(null);
  const [result, setResult] = useState<BenchmarkResult | null>(null);
  const [checkpoint, setCheckpoint] = useState<CheckpointData | null>(null);
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const { data: benchmarks } = useBenchmarks("4-evolve");

  const replay = useReplay<EvolutionTraceEntry>({
    solution: "4-evolve",
    benchmark: selected,
    initialSpeed: 50,
    onEntry: (entry) => {
      setMessages((prev) => {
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
            `iter ${entry.iteration} · island ${entry.island_id} · ${m.mutation_type ?? "?"} · ${m.model_used ?? "?"}  ${deltaText}`,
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

  const [liveRunning, setLiveRunning] = useState(false);

  const runLive = async (name: string) => {
    setLiveRunning(true);
    setMessages((prev) => [
      ...prev,
      newMessage("assistant", `Running FHE-Evolve live on "${name}". This can take a long time (tens of minutes).`),
    ]);
    try {
      const resp = await agentApi.runEvolve(name);
      setMessages((prev) => [
        ...prev,
        newMessage(
          "assistant",
          resp.status === "ok"
            ? `Live evolution complete (${resp.elapsed_seconds?.toFixed(1)}s).`
            : `Live run failed: ${resp.error}`,
        ),
      ]);
      if (resp.status === "ok" && resp.result) {
        setResult(resp.result as unknown as BenchmarkResult);
      }
    } catch (e) {
      const err = e instanceof Error ? e.message : String(e);
      setMessages((prev) => [...prev, newMessage("assistant", `Error: ${err}`)]);
    } finally {
      setLiveRunning(false);
    }
  };

  const loadBenchmark = (name: string) => {
    setSelected(name);
    setMessages([
      newMessage(
        "user",
        mode === "live"
          ? `Run FHE-Evolve live on "${name}".`
          : `Replay the cached evolve run of "${name}".`,
      ),
    ]);
    if (mode === "live") {
      runLive(name);
    } else {
      setTimeout(() => replay.start(), 100);
    }
  };

  const submit = () => {
    const trimmed = input.trim();
    if (!trimmed) return;
    const match = benchmarks.find((b) => b.name === trimmed);
    if (match) loadBenchmark(match.name);
    else if (benchmarks.length > 0) loadBenchmark(benchmarks[0].name);
    setInput("");
  };

  const metricsRows = useMemo(() => {
    if (!result) return [];
    const s = result.metrics.symbolic;
    const e = result.metrics.execution;
    return [
      { label: "Multiplicative depth", before: s.before.multiplicative_depth, after: s.after.multiplicative_depth, digits: 0 },
      { label: "Total operations", before: s.before.total_operations, after: s.after.total_operations, digits: 0 },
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
    <div className="flex flex-col">
      <SolutionHeader
        number={4}
        title="FHE-Evolve"
        tagline="Evolutionary search with MAP-Elites and islands, guided by multiple LLMs"
        right={
          <div className="flex items-center gap-2">
            <Link href="/solutions/4-evolve/dashboard">
              <Button variant="outline" size="sm" className="gap-1.5">
                <BarChart3Icon className="size-3.5" />
                Open dashboard
              </Button>
            </Link>
            <span className="hidden items-center gap-1 rounded-full border bg-background/80 px-2.5 py-1 font-mono text-[11px] text-muted-foreground sm:inline-flex">
              ensemble: deepseek · gemini-flash · gemini-pro
            </span>
            <ModeToggle mode={mode} onChange={setMode} />
          </div>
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
              ? `${replay.currentIndex} / ${replay.totalEntries} iterations`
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
              placeholder="Type benchmark name (e.g. max_3)"
            />
          </ChatPanel>
          {result?.think && (
            <div className="border-t p-3">
              <ThinkBlock content={result.think} defaultOpen={false} title="fhe-evolve summary" />
            </div>
          )}
        </div>

        <div className="flex h-[calc(100vh-14rem)] flex-col">
          <Tabs defaultValue="tree" className="flex h-full flex-col">
            <div className="border-b px-4 pt-2">
              <TabsList>
                <TabsTrigger value="tree">Evolution tree</TabsTrigger>
                <TabsTrigger value="convergence">Convergence</TabsTrigger>
                <TabsTrigger value="map-elites">MAP-Elites</TabsTrigger>
                <TabsTrigger value="metrics">Metrics</TabsTrigger>
              </TabsList>
            </div>
            <TabsContent value="tree" className="flex-1 overflow-hidden p-4">
              <Card className="h-full p-2">
                <EvolutionTree
                  nodes={checkpoint?.nodes ?? []}
                  edges={checkpoint?.edges ?? []}
                  metric="combined_score"
                />
              </Card>
            </TabsContent>
            <TabsContent value="convergence" className="flex-1 overflow-auto p-4">
              <div className="grid grid-cols-1 gap-3">
                <Card className="p-3">
                  <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                    Best score over time
                  </div>
                  <ConvergenceChart
                    data={result?.trace_summary?.convergence_curve ?? []}
                    bestAt={result?.evolution_summary?.best_iteration}
                  />
                </Card>
                <IslandView
                  islandSizes={result?.evolution_summary?.island_sizes ?? []}
                  activity={result?.trace_summary?.island_activity_counts}
                />
                {result?.trace_summary?.model_usage_counts && (
                  <Card className="p-3">
                    <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                      Model usage
                    </div>
                    <div className="flex flex-col gap-2">
                      {Object.entries(result.trace_summary.model_usage_counts).map(([model, count]) => (
                        <div key={model} className="flex items-center gap-2 text-xs">
                          <span className="flex-1 truncate font-mono">{model}</span>
                          <span className="font-mono tabular-nums text-muted-foreground">{count}</span>
                        </div>
                      ))}
                    </div>
                  </Card>
                )}
              </div>
            </TabsContent>
            <TabsContent value="map-elites" className="flex-1 overflow-hidden p-4">
              <Card className="h-full p-2">
                <MapElitesGrid nodes={checkpoint?.nodes ?? []} />
              </Card>
            </TabsContent>
            <TabsContent value="metrics" className="flex-1 overflow-auto p-4">
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                <MetricsCard title="Before / After" rows={metricsRows} />
                {result?.trace_summary && (
                  <Card className="p-3">
                    <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                      Trace summary
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-xs">
                      <Stat label="Total entries" value={result.trace_summary.total_trace_entries} />
                      <Stat label="Successful mutations" value={result.trace_summary.successful_mutations} />
                      <Stat
                        label="Success rate"
                        value={`${(result.trace_summary.success_rate * 100).toFixed(0)}%`}
                      />
                      <Stat
                        label="Mean iter time"
                        value={`${result.trace_summary.mean_iteration_time_s.toFixed(1)}s`}
                      />
                      <Stat
                        label="Best iteration"
                        value={result.trace_summary.first_hit_best_iteration}
                      />
                      <Stat
                        label="Wall-clock to best"
                        value={`${(result.trace_summary.first_hit_best_wall_clock_s / 60).toFixed(1)}m`}
                      />
                    </div>
                  </Card>
                )}
              </div>
            </TabsContent>
          </Tabs>
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string | number | undefined }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-muted-foreground">{label}</div>
      <div className="font-mono font-medium tabular-nums">{value ?? "·"}</div>
    </div>
  );
}
