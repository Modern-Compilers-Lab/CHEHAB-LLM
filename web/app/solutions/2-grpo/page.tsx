"use client";

import { useState } from "react";
import { ChevronsDownUpIcon, ChevronsUpDownIcon } from "lucide-react";
import { SolutionHeader } from "@/components/shared/solution-header";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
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
    input,
    setInput,
    speed,
    setSpeed,
    selectedBenchmark,
    setSelectedBenchmark,
    benchmarks,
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
    variant,
    setVariant,
    cachedVersion,
    setCachedVersion,
    cachedVariants,
    cachedRun,
    liveAvailableVariants,
    status,
  } = useGrpoSession();

  // Theater uses on-disk cached runs; live uses currently-loaded backend
  // variants. Both share the same {version, kind, available} shape.
  const activeVariants: GrpoCachedVariantInfo[] =
    mode === "live" ? liveAvailableVariants : cachedVariants;

  // Flat list of every (version, kind) the UI knows about, in display order.
  // V2·No-CoT was never trained, so it's omitted from the picker entirely.
  const ALL_COMBOS: Array<{
    version: GrpoCachedVersion;
    kind: GrpoPromptKind;
    label: string;
  }> = [
    { version: "v1", kind: "cot", label: "V1 · CoT" },
    { version: "v1", kind: "no_cot", label: "V1 · No-CoT" },
    { version: "v2", kind: "cot", label: "V2 · CoT" },
  ];
  const comboKey = (version: GrpoCachedVersion, kind: GrpoPromptKind) =>
    `${version}-${kind}`;
  const isComboAvailable = (version: GrpoCachedVersion, kind: GrpoPromptKind) =>
    activeVariants.some(
      (v) => v.version === version && v.kind === kind && v.available,
    );

  const [allExprsExpanded, setAllExprsExpanded] = useState(false);

  const shownSteps = mode === "theater" ? displayedSteps : steps;

  return (
    <div className="flex h-[calc(100vh-3.5rem-3rem)] flex-col">
      <SolutionHeader
        number={2}
        title="GRPO Model"
        tagline="Fine-tuned model picks rewriting rules step-by-step"
        right={
          <>
            <div
              key="model-toggles"
              className="flex items-center gap-2 animate-in fade-in duration-200"
            >
              <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                Model
              </span>
              <Select
                value={comboKey(cachedVersion, variant)}
                onValueChange={(v) => {
                  if (!v) return;
                  const combo = ALL_COMBOS.find(
                    (c) => comboKey(c.version, c.kind) === v,
                  );
                  if (!combo) return;
                  setCachedVersion(combo.version);
                  setVariant(combo.kind);
                }}
              >
                <SelectTrigger className="h-8 w-44">
                  <SelectValue placeholder="Select a model…">
                    {ALL_COMBOS.find(
                      (c) => c.version === cachedVersion && c.kind === variant,
                    )?.label}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent>
                  {ALL_COMBOS.map((c) => {
                    const avail = isComboAvailable(c.version, c.kind);
                    const status = avail
                      ? "ready"
                      : mode === "live"
                        ? "not loaded"
                        : "no cache";
                    return (
                      <SelectItem
                        key={comboKey(c.version, c.kind)}
                        value={comboKey(c.version, c.kind)}
                        disabled={!avail}
                      >
                        <span
                          className={cn(
                            "inline-block size-1.5 rounded-full",
                            avail ? "bg-emerald-500" : "bg-muted-foreground/40",
                          )}
                        />
                        <span className="font-medium">{c.label}</span>
                        <span className="ml-auto text-[10px] text-muted-foreground">
                          {status}
                        </span>
                      </SelectItem>
                    );
                  })}
                </SelectContent>
              </Select>
            </div>
            <ModeToggle
              mode={mode}
              onChange={(m) => {
                setMode(m);
                if (m === "theater" && steps.length > 0) theaterPlay();
              }}
              liveActivity={isRunning}
            />
          </>
        }
      />

      <div className="border-b bg-muted/40">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-2">
          <div className="min-w-0 flex-1 basis-96">
            <GroupedBenchmarkSelector
              benchmarks={benchmarks}
              value={selectedBenchmark}
              onChange={setSelectedBenchmark}
            />
          </div>
          {mode === "live" ? (
            <div
              key="live-status"
              className="flex min-w-0 flex-1 flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground animate-in fade-in duration-200"
            >
              <BackendStatusPill status={status} />
              {isRunning ? (
                <span className="inline-flex items-center gap-1.5">
                  <span className="inline-block size-2 animate-pulse rounded-full bg-red-500" />
                  Live · {steps.length} step{steps.length !== 1 ? "s" : ""}
                </span>
              ) : steps.length > 0 ? (
                <span>
                  {steps.length} step{steps.length !== 1 ? "s" : ""} · done
                </span>
              ) : selectedBenchmark ? (
                <span>Submit to run live</span>
              ) : null}
            </div>
          ) : (
            <div key="theater-controls" className="min-w-0 flex-1 animate-in fade-in duration-200">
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
            </div>
          )}
        </div>
      </div>

      <div className="mx-auto grid min-h-0 w-full max-w-7xl flex-1 grid-cols-1 gap-0">
        <div className="flex min-h-0 flex-col">
          <div className="flex items-center justify-between gap-2 border-b bg-muted/30 px-4 py-2">
            <div className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
              Rule trace
            </div>
            <div className="flex items-center gap-3">
              {steps.length > 0 && (
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-6 gap-1 px-2 text-[10px]"
                  onClick={() => setAllExprsExpanded((v) => !v)}
                  title={allExprsExpanded ? "Collapse all expressions" : "Expand all expressions"}
                >
                  {allExprsExpanded ? (
                    <ChevronsDownUpIcon className="size-3" />
                  ) : (
                    <ChevronsUpDownIcon className="size-3" />
                  )}
                  {allExprsExpanded ? "Collapse all" : "Expand all"}
                </Button>
              )}
              {steps.length > 0 && (
                <div className="font-mono text-[10px] text-muted-foreground">
                  {mode === "theater"
                    ? `${displayCount} / ${steps.length}`
                    : `${steps.length} step${steps.length !== 1 ? "s" : ""}`}
                </div>
              )}
            </div>
          </div>
          <ScrollArea className="min-h-0 flex-1">
            <div className="flex flex-col gap-3 p-4">
              {mode === "live" && status && !status.ready && (
                <BackendStatusBanner status={status} />
              )}
              {mode === "theater" && cachedRun && (
                <CachedRunBanner
                  run={cachedRun}
                  version={cachedVersion}
                  kind={variant}
                />
              )}
              {shownSteps.length === 0 && mode === "live" && isRunning && (
                <PendingStepSkeleton label="Generating step 1…" />
              )}
              {shownSteps.length === 0 && !(mode === "live" && isRunning) && (
                <Card className="p-8 text-center text-sm text-muted-foreground">
                  {mode === "theater"
                    ? steps.length > 0
                      ? "Press play to replay the optimization steps."
                      : selectedBenchmark
                        ? "Loading cached run…"
                        : "Pick a benchmark to replay a cached GRPO run."
                    : "Submit an expression to see the GRPO model select and apply rewriting rules."}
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
          {mode === "live" && (
            <div className="border-t bg-background/80 p-3 backdrop-blur">
              <ExpressionInput
                value={input}
                onChange={setInput}
                onSubmit={submit}
                isRunning={isRunning}
                onStop={cancel}
                placeholder="(Vec (+ (* o1 c1) (* o2 c2)))"
              />
            </div>
          )}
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
}: {
  run: GrpoCachedRun;
  version: GrpoCachedVersion;
  kind: GrpoPromptKind;
}) {
  const delta = run.cost_delta;
  const improved = delta != null && delta < 0;
  const sign = delta == null ? "" : delta > 0 ? "+" : "";
  const fmt = (n: number | null | undefined) =>
    n == null ? "?" : n.toFixed(3);
  return (
    <Card className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3 text-xs">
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
    </Card>
  );
}

/** Compact inline pill for the top toolbar: red/green dot + reachable label
 *  + the resolved backend URL. Detail (per-model loaded state, health) is
 *  shown by ``BackendStatusBanner`` in the rule-trace pane. */
function BackendStatusPill({ status }: { status: GrpoStatus | null }) {
  if (status === null) {
    return (
      <span className="inline-flex items-center gap-1.5">
        <span className="inline-block size-2 rounded-full bg-muted-foreground/50" />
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
      ? "Backend: ready"
      : "Backend: reachable, no model loaded"
    : "Backend: unreachable";
  return (
    <span
      className="inline-flex items-center gap-1.5"
      title={status.backend_url}
    >
      <span className={cn("inline-block size-2 rounded-full", dotColor)} />
      {label}
      <span className="font-mono text-[10px] opacity-70">
        {status.backend_url}
      </span>
    </span>
  );
}

/** Compact one-line live-mode banner. Only rendered when the backend is
 *  not ready (unreachable or reachable-but-no-model-loaded) — when ready,
 *  the toolbar pill already conveys the state. Health/readiness payloads
 *  are tucked behind a `<details>` so error spew doesn't dominate the
 *  trace pane. */
function BackendStatusBanner({ status }: { status: GrpoStatus }) {
  const reachable = status.reachable;
  const dotColor = reachable ? "bg-amber-500" : "bg-red-500";
  const heading = reachable
    ? "Backend reachable — no model loaded"
    : "Backend unreachable";

  const flatten = (
    payload: Record<string, unknown> | undefined,
  ): Array<[string, string]> => {
    if (!payload) return [];
    const out: Array<[string, string]> = [];
    for (const [k, v] of Object.entries(payload)) {
      if (k === "variants") continue;
      if (v === null || v === undefined) continue;
      if (typeof v === "object") continue;
      out.push([k, String(v)]);
    }
    return out;
  };
  const fields = [
    ...flatten(status.health).map(([k, v]) => [`health.${k}`, v] as const),
    ...flatten(status.readiness).map(([k, v]) => [`readiness.${k}`, v] as const),
  ];

  return (
    <Card className="px-3 py-2 text-xs">
      <div className="flex items-center gap-2">
        <span className={cn("inline-block size-2 shrink-0 rounded-full", dotColor)} />
        <span className="font-medium">{heading}</span>
        {fields.length > 0 && (
          <details className="ml-auto group">
            <summary className="cursor-pointer text-[10px] text-muted-foreground hover:text-foreground">
              details
            </summary>
            <div className="mt-2 grid grid-cols-1 gap-x-6 gap-y-1 font-mono text-[10px] text-muted-foreground sm:grid-cols-2">
              {fields.map(([k, v]) => (
                <div key={k} className="flex justify-between gap-2">
                  <span className="opacity-70">{k}</span>
                  <span className="truncate text-foreground">{v}</span>
                </div>
              ))}
            </div>
          </details>
        )}
      </div>
    </Card>
  );
}

