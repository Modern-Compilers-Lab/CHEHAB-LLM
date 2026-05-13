"use client";

import { useMemo, useState } from "react";
import { ChevronsDownUpIcon, ChevronsUpDownIcon, StopCircleIcon } from "lucide-react";
import { MethodToolbar, PillGroup, ResetButton } from "@/components/shared/method-toolbar";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
import { EmptyState } from "@/components/shared/empty-state";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { RuleStepCard } from "@/components/solutions/2-grpo/rule-step-card";
import { useGrpoSession } from "./context";
import type {
  GrpoCachedRun,
  GrpoCachedVariantInfo,
  GrpoCachedVersion,
  GrpoPromptKind,
  GrpoStatus,
} from "@/lib/api";

export default function Solution2Page() {
  const {
    mode,
    setMode,
    replayState,
    steps,
    displayedSteps,
    displayCount,
    speed,
    setSpeed,
    selectedBenchmark,
    setSelectedBenchmark,
    benchmarks,
    isRunning,
    theaterPlay,
    theaterPause,
    theaterResume,
    theaterRestart,
    theaterSkipToEnd,
    theaterStepForward,
    theaterStepBack,
    theaterSeek,
    theaterProgress,
    variant,
    setVariant,
    cachedVersion,
    setCachedVersion,
    cachedVariants,
    cachedRun,
    cachedBenchmarkNames,
    liveAvailableVariants,
    status,
    reset,
    cancel,
    heMetrics,
  } = useGrpoSession();

  // Theater uses on-disk cached runs; live uses currently-loaded backend
  // variants. Both share the same {version, kind, available} shape.
  const activeVariants: GrpoCachedVariantInfo[] =
    mode === "live" ? liveAvailableVariants : cachedVariants;

  const isComboAvailable = (version: GrpoCachedVersion, kind: GrpoPromptKind) =>
    activeVariants.some(
      (v) => v.version === version && v.kind === kind && v.available,
    );

  const [allExprsExpanded, setAllExprsExpanded] = useState(false);

  const shownSteps = mode === "theater" ? displayedSteps : steps;

  // Theater mode: only show benchmarks that have a cached run for the
  // current (version, kind) combo. Live mode shows everything since the
  // user might want to optimise any benchmark on demand.
  const visibleBenchmarks = useMemo(() => {
    if (mode === "live") return benchmarks;
    if (cachedBenchmarkNames.length === 0) return [];
    const allowed = new Set(cachedBenchmarkNames);
    return benchmarks.filter((b) => allowed.has(b.name));
  }, [mode, benchmarks, cachedBenchmarkNames]);

  // V2 plus No-CoT was never trained, so that combo is structurally invalid.
  // Everything else is always offered: even if the SLURM backend hasn't
  // currently loaded the matching variant, the user can still pick it; the
  // submit handler reports a clear toast in that case.
  // No structural disables on the V1/V2 + CoT/No-CoT pickers — the
  // context's setVariant / setCachedVersion auto-snap to the other axis
  // when the user picks the invalid combo (e.g. picking No-CoT while in V2
  // snaps version back to V1). Earlier we hard-disabled the invalid pill
  // which made the user transit through CoT-V1 every time they wanted to
  // cross from CoT-V2 to No-CoT-V1.
  const versionDisabled = (v: GrpoCachedVersion): boolean => {
    if (mode === "theater" && !isComboAvailable(v, variant)) return true;
    return false;
  };
  const kindDisabled = (k: GrpoPromptKind): boolean => {
    if (mode === "theater" && !isComboAvailable(cachedVersion, k)) return true;
    return false;
  };

  const hasContent = steps.length > 0 || selectedBenchmark != null;

  return (
    <div className="flex h-[calc(100vh-7rem)] flex-col">
      <MethodToolbar
        left={
          <>
            <Select
              value={variant}
              onValueChange={(v) => v && setVariant(v as GrpoPromptKind)}
            >
              <SelectTrigger className="h-8 w-32 text-xs">
                <SelectValue placeholder="Model">
                  {variant === "cot" ? "CoT" : "No-CoT"}
                </SelectValue>
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="cot" disabled={kindDisabled("cot")}>
                  CoT
                </SelectItem>
                <SelectItem value="no_cot" disabled={kindDisabled("no_cot")}>
                  No-CoT
                </SelectItem>
              </SelectContent>
            </Select>
            <PillGroup<GrpoCachedVersion>
              value={cachedVersion}
              onChange={setCachedVersion}
              options={[
                { value: "v1", label: "V1", disabled: versionDisabled("v1") },
                { value: "v2", label: "V2", disabled: versionDisabled("v2") },
              ]}
            />
            <PillGroup
              value={mode}
              onChange={(m) => {
                setMode(m);
                if (m === "theater" && steps.length > 0) theaterPlay();
              }}
              options={[
                { value: "live", label: "Live" },
                { value: "theater", label: "Theater" },
              ]}
            />
          </>
        }
        center={
          mode === "live" ? <BackendStatusPill status={status} /> : null
        }
        bottom={
          mode === "theater" ? (
            <PlaybackControls
              state={replayState}
              progress={theaterProgress}
              speed={speed}
              onPlayPause={() =>
                replayState === "playing"
                  ? theaterPause()
                  : replayState === "completed"
                    ? theaterRestart()
                    : theaterResume()
              }
              onRestart={theaterRestart}
              onSkipToEnd={theaterSkipToEnd}
              onSpeedChange={setSpeed}
              onSeek={theaterSeek}
              onStepForward={theaterStepForward}
              onStepBack={theaterStepBack}
              stepLabel={
                steps.length > 0
                  ? `${displayCount} / ${steps.length}`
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
                value={selectedBenchmark}
                onChange={setSelectedBenchmark}
              />
            </div>
            {isRunning && (
              <Button
                variant="ghost"
                size="sm"
                onClick={cancel}
                className="h-7 gap-1 px-2 text-[11px]"
              >
                <StopCircleIcon className="size-3" />
                Stop
              </Button>
            )}
            {/* Keep Expand visible as long as the user has a benchmark in
                focus. ``steps.length`` briefly drops to 0 during the
                live↔theater transition while the cached run is fetched —
                tying visibility to ``selectedBenchmark`` prevents the
                button from flickering away. */}
            {(steps.length > 0 || selectedBenchmark != null) && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 gap-1 px-2 text-[11px]"
                onClick={() => setAllExprsExpanded((v) => !v)}
                disabled={steps.length === 0}
                title={allExprsExpanded ? "Collapse all expressions" : "Expand all expressions"}
              >
                {allExprsExpanded ? (
                  <ChevronsDownUpIcon className="size-3" />
                ) : (
                  <ChevronsUpDownIcon className="size-3" />
                )}
                {allExprsExpanded ? "Collapse" : "Expand"}
              </Button>
            )}
            <ResetButton onClick={reset} visible={hasContent} />
          </>
        }
      />

      <div className="mx-auto grid min-h-0 w-full max-w-7xl flex-1 grid-cols-1 gap-0">
        <div className="flex min-h-0 flex-col">
          <ScrollArea className="min-h-0 flex-1">
            <div className="flex flex-col gap-3 p-4">
              {mode === "theater" && cachedRun && (
                <CachedRunBanner
                  run={cachedRun}
                  version={cachedVersion}
                  kind={variant}
                  heMetrics={heMetrics}
                />
              )}
              {shownSteps.length === 0 && mode === "live" && isRunning && (
                <PendingStepSkeleton label="Generating step 1…" />
              )}
              {shownSteps.length === 0 && !isRunning && !selectedBenchmark && (
                <EmptyState
                  title={`Pick a benchmark to ${mode === "theater" ? "replay" : "optimize"}`}
                  description={(() => {
                    const versionLabel = cachedVersion === "v1" ? "V1" : "V2";
                    const kindLabel = variant === "cot" ? "CoT" : "No-CoT";
                    if (mode === "theater") {
                      return `Theater mode replays the cached ${versionLabel} ${kindLabel} GRPO run for the chosen benchmark, step by step.`;
                    }
                    return `The ${versionLabel} ${kindLabel} GRPO model will fetch the expression and start the live optimization the moment you pick a benchmark.`;
                  })()}
                />
              )}
              {shownSteps.length === 0 && !isRunning && selectedBenchmark && (
                <Card className="p-6 text-center text-sm text-muted-foreground">
                  {mode === "theater"
                    ? "Press play to replay the optimization steps."
                    : "Loading cached expression and submitting to GRPO…"}
                </Card>
              )}
              {shownSteps.map((s) => (
                <RuleStepCard
                  key={s.step}
                  step={s}
                  expressionsExpanded={allExprsExpanded}
                />
              ))}
              {mode === "live" && isRunning && shownSteps.length > 0 && (
                <PendingStepSkeleton
                  label={`Generating step ${shownSteps.length + 1}…`}
                />
              )}
            </div>
          </ScrollArea>
        </div>
      </div>
    </div>
  );
}

/** Streaming placeholder for a step the GRPO backend hasn't produced yet.
 *  Mirrors the rough shape of a ``RuleStepCard`` (header row + action +
 *  before/after expressions) so the layout doesn't shift when the real
 *  step arrives. The animated dot signals it's actively waiting on the
 *  model rather than just an empty card. */
function PendingStepSkeleton({ label }: { label: string }) {
  return (
    <Card className="p-3">
      <div className="mb-3 flex items-center gap-2">
        <span className="inline-block size-2 animate-pulse rounded-full bg-primary" />
        <span className="font-mono text-xs text-muted-foreground">{label}</span>
      </div>
      <div className="mb-2 flex items-center gap-2">
        <Skeleton className="h-4 w-20" />
        <Skeleton className="h-4 w-24" />
      </div>
      <div className="grid grid-cols-1 gap-2">
        <Skeleton className="h-7 w-full" />
        <Skeleton className="h-7 w-full" />
      </div>
    </Card>
  );
}

function CachedRunBanner({
  run,
  version,
  kind,
  heMetrics,
}: {
  run: GrpoCachedRun;
  version: GrpoCachedVersion;
  kind: GrpoPromptKind;
  heMetrics?: import("@/lib/api").GrpoHeMetrics | null;
}) {
  const delta = run.cost_delta;
  const improved = delta != null && delta < 0;
  const sign = delta == null ? "" : delta > 0 ? "+" : "";
  const fmt = (n: number | null | undefined) =>
    n == null ? "?" : n.toFixed(3);
  return (
    <Card className="flex flex-col gap-2 px-4 py-3 text-xs">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="flex items-center gap-2">
          <span className="font-mono font-semibold">{run.name}</span>
          <span className="rounded-sm border bg-muted px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-muted-foreground">
            {version} · {kind === "cot" ? "CoT" : "No-CoT"}
          </span>
        </div>
        <div className="flex items-center gap-1 text-muted-foreground">
          <span>{run.steps_taken} step{run.steps_taken !== 1 ? "s" : ""}</span>
          <span>·</span>
          <span>stopped: {run.stopped_reason}</span>
        </div>
        <div className="ml-auto flex items-center gap-2 font-mono tabular-nums">
          <span className="text-muted-foreground">cost</span>
          <span>{fmt(run.initial_cost)}</span>
          <span className="text-muted-foreground">→</span>
          <span>{fmt(run.final_cost)}</span>
          <span
            className={cn(
              "rounded-sm px-1.5 py-0.5 text-[10px]",
              improved ? "bg-emerald-500/15 text-emerald-400" : "bg-red-500/15 text-red-400",
            )}
          >
            {sign}
            {fmt(delta)}
            {improved ? " ↓" : ""}
          </span>
        </div>
      </div>
      {/* HE-exec metrics row: only rendered when the 2026-05-11 full
          comparison CSV has a row for this (benchmark, variant). GRPO
          itself only reports proxy cost — exec time / noise / mul depth
          come from a separate compile+run pass. */}
      {heMetrics?.available && (
        <div className="flex flex-wrap items-center gap-3 border-t pt-2 font-mono tabular-nums text-[11px]">
          {heMetrics.execution_time_ms != null && (
            <span>
              <span className="text-muted-foreground">exec </span>
              {heMetrics.execution_time_ms.toFixed(1)} ms
            </span>
          )}
          {heMetrics.remaining_noise_budget != null && (
            <span>
              <span className="text-muted-foreground">noise </span>
              {heMetrics.remaining_noise_budget}
            </span>
          )}
          {heMetrics.multiplicative_depth != null && (
            <span>
              <span className="text-muted-foreground">mul depth </span>
              {heMetrics.multiplicative_depth}
            </span>
          )}
          {heMetrics.compile_time_s != null && (
            <span>
              <span className="text-muted-foreground">compile </span>
              {heMetrics.compile_time_s.toFixed(2)} s
            </span>
          )}
          {heMetrics.timed_out && (
            <span className="rounded-sm bg-amber-500/15 px-1.5 py-0.5 text-amber-500">timeout</span>
          )}
        </div>
      )}
    </Card>
  );
}

/** Compact inline pill for the top toolbar: red/green dot + reachable label
 *  + the resolved backend URL. Single source of truth for backend state. */
function BackendStatusPill({ status }: { status: GrpoStatus | null }) {
  if (status === null) {
    return (
      <span className="inline-flex items-center gap-1.5 text-[11px] text-muted-foreground">
        <span className="inline-block size-1.5 rounded-full bg-muted-foreground/50" />
        Backend: checking…
      </span>
    );
  }
  const reachable = status.reachable;
  const dotColor = reachable
    ? status.ready
      ? "bg-emerald-500"
      : "bg-amber-500"
    : "bg-red-500";
  const label = reachable
    ? status.ready
      ? "ready"
      : "reachable, no model"
    : "unreachable";
  return (
    <span
      className="inline-flex items-center gap-1.5 text-[11px]"
      title={status.backend_url}
    >
      <span className={cn("inline-block size-1.5 rounded-full", dotColor)} />
      <span className="text-muted-foreground">Backend:</span>
      <span>{label}</span>
      <span className="font-mono text-[10px] text-muted-foreground/70">
        {status.backend_url}
      </span>
    </span>
  );
}


