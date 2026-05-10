"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect } from "react";
import { BarChart3Icon, DnaIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  MethodToolbar,
  PillGroup,
  ResetButton,
} from "@/components/shared/method-toolbar";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { ChatPanel } from "@/components/shared/chat-panel";
import { EmptyState } from "@/components/shared/empty-state";
import { MetricsCard } from "@/components/shared/metrics-card";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { CompilerFeedbackPanel } from "@/components/solutions/3-agentic/compiler-feedback-panel";
import { ConvergenceChart } from "@/components/d3/convergence-chart";
import { Card } from "@/components/ui/card";
import { useEvolveSession } from "./context";
import type { EvolveConfig, EvolveVersion } from "@/lib/api";
import { useMemo } from "react";

// Human-readable name for each v2 ablation config. The picker shows these
// instead of the bare ``c3``/``c4``/etc. codes the backend uses.
const CONFIG_LABEL: Record<EvolveConfig, string> = {
  c3: "Reflection only",
  c4: "Reflection + stagnation",
  c5: "Reflection + breakthrough guidance",
  c45: "Reflection + stagnation + guidance",
  c6: "Reflection + skill memory",
  c7: "Full (all features)",
};

export default function Solution4Page() {
  return (
    <Suspense fallback={<div className="p-8 text-sm text-muted-foreground">Loading…</div>}>
      <Solution4Inner />
    </Suspense>
  );
}

function Solution4Inner() {
  const {
    mode,
    setMode,
    selected,
    result,
    messages,
    benchmarks,
    replay,
    evolve,
    isRunning,
    liveRunning,
    loadBenchmark,
    metricsRows,
    progress,
    version,
    setVersion,
    config,
    setConfig,
    availableConfigs,
    cachedBenchmarks,
    reset,
  } = useEvolveSession();

  // Round-trip state from /dashboard's Back link: when the user lands here
  // with ?bench=X[&version=v1|v2][&config=cN], pre-select it so the run
  // panel re-opens the same benchmark without losing context.
  const sp = useSearchParams();
  useEffect(() => {
    const v = sp.get("version");
    if (v === "v1" || v === "v2") setVersion(v);
    const c = sp.get("config");
    if (c && (c === "c3" || c === "c4" || c === "c5" || c === "c6" || c === "c45" || c === "c7")) {
      setConfig(c);
    }
    const bench = sp.get("bench");
    if (bench && bench !== selected) {
      loadBenchmark(bench);
    }
    // Run once on mount; subsequent in-page changes shouldn't refire from
    // the URL params (otherwise the user can't navigate away from the
    // pre-selected benchmark).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Theater mode: only show benchmarks with a cached evolution_trace for
  // the active (version, config) AND that produced an actual measurable
  // result (status==="ok" plus non-null exec time). Live mode shows
  // everything since the user might want to optimize any benchmark.
  const visibleBenchmarks = useMemo(() => {
    if (mode === "live") return benchmarks;
    const allowed = new Set(cachedBenchmarks);
    return benchmarks.filter((b) => {
      if (!allowed.has(b.name)) return false;
      // Drop entries that never produced a result. ``status`` is "ok" or
      // similar when the run completed; some benchmarks have a trace but
      // never reach an exec measurement (compile timeout / crash). We
      // keep them only when at least one of the symbolic / execution
      // metrics is populated.
      const hasMetric =
        (b.exec_ms_after != null && Number.isFinite(b.exec_ms_after)) ||
        (b.mul_depth_after != null && Number.isFinite(b.mul_depth_after)) ||
        (b.total_ops_after != null && Number.isFinite(b.total_ops_after));
      return hasMetric;
    });
  }, [mode, benchmarks, cachedBenchmarks]);

  // Sparkline points fed to the inline ConvergenceChart preview. The cached
  // result ships either an array of numbers (best score per iter) or an
  // array of {iteration, best_score} points; normalise both.
  const convergencePreview = useMemo(() => {
    const raw = result?.trace_summary?.convergence_curve;
    if (!Array.isArray(raw)) return [];
    return raw
      .map((point, idx) => {
        if (typeof point === "number") return { iteration: idx, best_score: point };
        const it = (point as { iteration?: number; best_score?: number }).iteration;
        const s = (point as { iteration?: number; best_score?: number }).best_score;
        if (typeof it === "number" && typeof s === "number") {
          return { iteration: it, best_score: s };
        }
        return null;
      })
      .filter((p): p is { iteration: number; best_score: number } => p != null);
  }, [result]);

  const hasContent = selected != null || messages.length > 0;

  return (
    <div className="flex flex-col">
      <MethodToolbar
        left={
          <>
            <PillGroup<EvolveVersion>
              value={version}
              onChange={setVersion}
              options={[
                { value: "v1", label: "V1" },
                { value: "v2", label: "V2" },
              ]}
              disabled={isRunning}
            />
            {/* Config dropdown is always rendered so the toolbar layout
                stays the same across versions and modes. v1 only has the
                static "Reflection only" option, but the dropdown still
                shows up next to the version pill. */}
            {version === "v2" ? (
              <Select
                value={config}
                onValueChange={(v) => v && setConfig(v as EvolveConfig)}
                disabled={isRunning || availableConfigs.length === 0}
              >
                <SelectTrigger className="h-8 w-56 text-xs">
                  <SelectValue placeholder="Config">
                    {CONFIG_LABEL[config]}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent>
                  {availableConfigs.map((c) => (
                    <SelectItem key={c.label} value={c.label}>
                      {CONFIG_LABEL[c.label] ?? c.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            ) : (
              <Select value="reflection" disabled>
                <SelectTrigger className="h-8 w-56 text-xs">
                  <SelectValue>Reflection only</SelectValue>
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="reflection">Reflection only</SelectItem>
                </SelectContent>
              </Select>
            )}
            <PillGroup
              value={mode}
              onChange={setMode}
              options={[
                { value: "live", label: "Live" },
                { value: "theater", label: "Theater" },
              ]}
            />
          </>
        }
        bottom={
          mode === "theater" ? (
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
          ) : null
        }
        right={
          <>
            <div className="w-[22rem]">
              <GroupedBenchmarkSelector
                benchmarks={visibleBenchmarks}
                value={selected}
                onChange={loadBenchmark}
              />
            </div>
            <ResetButton onClick={reset} visible={hasContent} />
          </>
        }
      />

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex h-[calc(100vh-9rem)] flex-col border-r">
          {messages.length === 0 ? (
            <EmptyState
              Icon={DnaIcon}
              title={
                mode === "theater"
                  ? "Replay an evolutionary search"
                  : "Run an evolutionary search live"
              }
              description={(() => {
                const versionLabel = version === "v1" ? "V1" : "V2";
                const configLabel =
                  version === "v2" ? CONFIG_LABEL[config] : "Reflection only";
                if (mode === "theater") {
                  return `Pick a benchmark from the dropdown above. Theater mode replays the cached ${versionLabel} run with "${configLabel}" iteration by iteration. Open the dashboard for the evolution tree, MAP-Elites archive, and convergence curves.`;
                }
                return `Pick a benchmark from the dropdown above. Live mode runs ${versionLabel} with "${configLabel}" and streams every mutation, evaluation, and reflection in real time.`;
              })()}
            >
              <Link href="/solutions/4-evolve/dashboard">
                <Button variant="outline" size="sm" className="mt-2 gap-1.5">
                  <BarChart3Icon className="size-3.5" />
                  Open the cached results dashboard (V1 + V2)
                </Button>
              </Link>
            </EmptyState>
          ) : (
            <ChatPanel messages={messages} />
          )}
        </div>

        <ScrollArea className="h-[calc(100vh-9rem)]">
          <div className="flex flex-col gap-3 p-4">
            {/* Convergence preview is always present so the panel layout
                doesn't pop when a benchmark is selected. Empty state shows
                a placeholder while the chart is in the same slot. */}
            <Card className="overflow-hidden p-0">
              <div className="flex items-center justify-between border-b bg-muted/30 px-3 py-2">
                <span className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
                  Best score over time
                </span>
                {selected && convergencePreview.length > 1 && (
                  <Link
                    href={`/solutions/4-evolve/dashboard/${encodeURIComponent(selected)}?version=${version}${
                      version === "v2" ? `&config=${config}` : ""
                    }`}
                  >
                    <Button variant="ghost" size="sm" className="h-6 gap-1 px-2 text-[11px]">
                      <BarChart3Icon className="size-3" />
                      Expand
                    </Button>
                  </Link>
                )}
              </div>
              <div className="flex h-[140px] items-center justify-center p-2">
                {selected && convergencePreview.length > 1 ? (
                  <ConvergenceChart
                    data={convergencePreview}
                    bestAt={result?.evolution_summary?.best_iteration}
                    height={120}
                  />
                ) : (
                  <span className="text-[11px] text-muted-foreground">
                    {selected
                      ? "No convergence trace cached for this benchmark."
                      : "Pick a benchmark to see the convergence curve."}
                  </span>
                )}
              </div>
            </Card>

            <CompilerFeedbackPanel
              runs={
                result?.metrics?.execution?.after?.execution_time_ms != null
                  ? [
                      {
                        execMs: result.metrics.execution.after.execution_time_ms,
                        noiseBudget:
                          result.metrics.execution.after.remaining_noise_budget ?? null,
                        label: "best evolved",
                      },
                    ]
                  : []
              }
              referenceMs={result?.metrics?.execution?.before?.execution_time_ms ?? null}
            />
            <MetricsCard title="Before / After" rows={metricsRows} />

            {/* Run summary: surfaces fhe-evolve specifics (mutations, models,
                acceptance rate, reflection / stagnation events) instead of
                the SMT-style verification panel. Only renders when a result
                is loaded so values aren't "PASS" before anything ran. */}
            <RunSummaryPanel result={result} />
          </div>
        </ScrollArea>
      </div>
    </div>
  );
}

/**
 * Cached-run summary card. Replaces the old Verification panel (which was
 * showing PASS for random/symbolic before any benchmark had loaded). Now we
 * surface fhe-evolve specifics from ``result.evolution_summary`` and
 * ``result.trace_summary`` and show "n/a" while ``result`` is still null,
 * so the panel never lies about a benchmark that hasn't run.
 */
function RunSummaryPanel({ result }: { result: import("@/lib/types").BenchmarkResult | null }) {
  const evo = result?.evolution_summary as
    | { total_iterations?: number; best_iteration?: number; num_islands?: number }
    | undefined;
  const trace = result?.trace_summary as
    | {
        total_trace_entries?: number;
        successful_mutations?: number;
        success_rate?: number;
        mean_iteration_time_s?: number;
        first_hit_best_iteration?: number;
        first_hit_best_wall_clock_s?: number;
        model_usage_counts?: Record<string, number>;
      }
    | undefined;

  const fmtN = (n: number | undefined | null, digits = 0) =>
    n == null ? "n/a" : n.toFixed(digits);
  const fmtPct = (n: number | undefined | null) =>
    n == null ? "n/a" : `${(n * 100).toFixed(0)}%`;

  const topModels = trace?.model_usage_counts
    ? Object.entries(trace.model_usage_counts)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
    : [];

  return (
    <div className="flex flex-col gap-2 rounded-md border bg-card p-3">
      <div className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
        Run summary
      </div>
      <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
        <Stat label="Iterations" value={fmtN(evo?.total_iterations)} />
        <Stat label="Islands" value={fmtN(evo?.num_islands)} />
        <Stat label="Successful mutations" value={fmtN(trace?.successful_mutations)} />
        <Stat label="Acceptance rate" value={fmtPct(trace?.success_rate)} />
        <Stat label="Best at iteration" value={fmtN(trace?.first_hit_best_iteration)} />
        <Stat
          label="Wall-clock to best"
          value={
            trace?.first_hit_best_wall_clock_s != null
              ? `${(trace.first_hit_best_wall_clock_s / 60).toFixed(1)}m`
              : "n/a"
          }
        />
      </div>
      {topModels.length > 0 && (
        <div className="mt-1 flex flex-col gap-1 border-t pt-2">
          <div className="text-[10px] uppercase tracking-wider text-muted-foreground">
            Top mutation models
          </div>
          {topModels.map(([model, count]) => (
            <div key={model} className="flex items-center justify-between gap-2 text-[11px]">
              <span className="truncate font-mono text-muted-foreground">{model}</span>
              <span className="font-mono tabular-nums text-foreground">{count}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col">
      <span className="text-[10px] uppercase tracking-wider text-muted-foreground">{label}</span>
      <span className="font-mono tabular-nums">{value}</span>
    </div>
  );
}
