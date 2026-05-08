"use client";

import Link from "next/link";
import { BarChart3Icon, StopCircleIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { SolutionHeader } from "@/components/shared/solution-header";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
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
import { useEvolveSession } from "./context";

export default function Solution4Page() {
  const {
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
  } = useEvolveSession();

  const viewNodes = mode === "live" ? evolve.nodes : checkpoint?.nodes ?? [];
  const viewEdges = mode === "live" ? evolve.edges : checkpoint?.edges ?? [];
  const viewConvergence =
    mode === "live"
      ? evolve.convergence
      : result?.trace_summary?.convergence_curve ?? [];
  const viewBestAt =
    mode === "live"
      ? evolve.iterations[evolve.iterations.length - 1]?.iteration
      : result?.evolution_summary?.best_iteration;

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={4}
        title="FHE-Evolve"
        tagline="Evolutionary search with MAP-Elites and islands, guided by multiple LLMs"
        right={
          <div className="flex items-center gap-2">
            {liveRunning && (
              <Button
                variant="destructive"
                size="sm"
                className="gap-1.5"
                onClick={() => evolve.stop()}
              >
                <StopCircleIcon className="size-3.5" />
                Stop
              </Button>
            )}
            <Link href="/solutions/4-evolve/dashboard">
              <Button variant="outline" size="sm" className="gap-1.5">
                <BarChart3Icon className="size-3.5" />
                Open dashboard
              </Button>
            </Link>
            <span className="hidden items-center gap-1 rounded-full border bg-background/80 px-2.5 py-1 font-mono text-[11px] text-muted-foreground sm:inline-flex">
              ensemble: deepseek · gemini-flash · gemini-pro
            </span>
            <ModeToggle
              mode={mode}
              onChange={setMode}
              liveActivity={liveRunning}
              theaterActivity={replay.state === "playing" || replay.state === "loading"}
            />
          </div>
        }
      />

      <div className="border-b bg-muted/40">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-2">
          <div className="min-w-0 flex-1 basis-96">
            <GroupedBenchmarkSelector
              benchmarks={benchmarks}
              value={selected}
              onChange={loadBenchmark}
            />
          </div>
          <div className="min-w-0 flex-1">
            <PlaybackControls
              state={replay.state}
              progress={progress}
              speed={replay.speed}
              onPlayPause={() =>
                replay.state === "playing"
                  ? replay.pause()
                  : replay.state === "completed"
                    ? replay.restart()
                    : replay.resume()
              }
              onRestart={replay.restart}
              onSkipToEnd={replay.skipToEnd}
              onSpeedChange={replay.setSpeed}
              onSeek={replay.seek}
              onStepForward={replay.stepForward}
              onStepBack={replay.stepBack}
              stepLabel={
                replay.totalEntries
                  ? `${replay.currentIndex} / ${replay.totalEntries}`
                  : undefined
              }
            />
          </div>
          <div className="text-xs text-muted-foreground">
            {mode === "live"
              ? liveRunning
                ? `${evolve.iterations.length} iterations streamed${evolve.status === "connecting" ? " (connecting…)" : " (live)"}`
                : evolve.iterations.length > 0
                  ? `${evolve.iterations.length} iterations streamed (${evolve.status})`
                  : ""
              : replay.totalEntries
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
              isRunning={isRunning}
              onStop={stopAll}
              placeholder={
                mode === "live"
                  ? "Benchmark name (e.g. max_3) or paste a VecLang expression starting with ("
                  : "Type benchmark name (e.g. max_3)"
              }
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
                <EvolutionTree nodes={viewNodes} edges={viewEdges} metric="combined_score" />
              </Card>
            </TabsContent>
            <TabsContent value="convergence" className="flex-1 overflow-auto p-4">
              <div className="grid grid-cols-1 gap-3">
                <Card className="p-3">
                  <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                    Best score over time
                  </div>
                  <ConvergenceChart data={viewConvergence} bestAt={viewBestAt} />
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
                      {Object.entries(result.trace_summary.model_usage_counts).map(
                        ([model, count]) => (
                          <div key={model} className="flex items-center gap-2 text-xs">
                            <span className="flex-1 truncate font-mono">{model}</span>
                            <span className="font-mono tabular-nums text-muted-foreground">
                              {count}
                            </span>
                          </div>
                        ),
                      )}
                    </div>
                  </Card>
                )}
              </div>
            </TabsContent>
            <TabsContent value="map-elites" className="flex-1 overflow-hidden p-4">
              <Card className="h-full p-2">
                <MapElitesGrid nodes={viewNodes} />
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
                      <Stat
                        label="Total entries"
                        value={result.trace_summary.total_trace_entries}
                      />
                      <Stat
                        label="Successful mutations"
                        value={result.trace_summary.successful_mutations}
                      />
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
