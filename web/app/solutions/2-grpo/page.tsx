"use client";

import { useState } from "react";
import { toast } from "sonner";
import { ChevronsDownUpIcon, ChevronsUpDownIcon } from "lucide-react";
import { SolutionHeader } from "@/components/shared/solution-header";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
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
    messages,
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

  const isComboAvailable = (version: GrpoCachedVersion, kind: GrpoPromptKind) =>
    activeVariants.some(
      (v) => v.version === version && v.kind === kind && v.available,
    );
  const allVersions: GrpoCachedVersion[] = ["v1", "v2"];

  const [allExprsExpanded, setAllExprsExpanded] = useState(false);

  const unavailableMsg = (label: string) =>
    mode === "live"
      ? `${label} is not loaded on the GRPO backend.`
      : `${label} is not available in cached runs.`;

  const tryPickVariant = (next: GrpoPromptKind) => {
    if (next === variant) return;
    if (!isComboAvailable(cachedVersion, next)) {
      toast.message(
        unavailableMsg(
          `${cachedVersion.toUpperCase()} · ${next === "no_cot" ? "No-CoT" : "CoT"}`,
        ),
      );
      return;
    }
    setVariant(next);
  };
  const tryPickVersion = (next: GrpoCachedVersion) => {
    if (next === cachedVersion) return;
    if (!isComboAvailable(next, variant)) {
      toast.message(
        unavailableMsg(
          `${next.toUpperCase()} · ${variant === "no_cot" ? "No-CoT" : "CoT"}`,
        ),
      );
      return;
    }
    setCachedVersion(next);
  };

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
              <PillToggle
                label="Version"
                options={allVersions.map((v) => ({
                  value: v,
                  label: v.toUpperCase(),
                  disabled: !isComboAvailable(v, variant),
                }))}
                value={cachedVersion}
                onChange={(v) => tryPickVersion(v as GrpoCachedVersion)}
              />
              <PillToggle
                label="Prompt"
                options={[
                  {
                    value: "cot",
                    label: "CoT",
                    disabled: !isComboAvailable(cachedVersion, "cot"),
                  },
                  {
                    value: "no_cot",
                    label: "No-CoT",
                    disabled: !isComboAvailable(cachedVersion, "no_cot"),
                  },
                ]}
                value={variant}
                onChange={(v) => tryPickVariant(v as GrpoPromptKind)}
              />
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

      <div
        className={cn(
          "mx-auto grid min-h-0 w-full max-w-7xl flex-1 gap-0",
          mode === "live"
            ? "grid-cols-1 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]"
            : "grid-cols-1",
        )}
      >
        {mode === "live" && (
          <div className="flex min-h-0 flex-col border-r">
            <ChatPanel messages={messages}>
              <ExpressionInput
                value={input}
                onChange={setInput}
                onSubmit={submit}
                isRunning={isRunning}
                onStop={cancel}
                placeholder="(Vec (+ (* o1 c1) (* o2 c2)))"
              />
            </ChatPanel>
          </div>
        )}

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
              {shownSteps.length === 0 && (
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
            </div>
          </ScrollArea>
        </div>
      </div>
    </div>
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

interface PillToggleOption {
  value: string;
  label: string;
  disabled?: boolean;
}

function PillToggle({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: PillToggleOption[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div className="flex items-center gap-1.5">
      <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
        {label}
      </span>
      <div className="inline-flex rounded-md border bg-background p-0.5">
        {options.map((o) => {
          const isActive = value === o.value;
          return (
            <Button
              key={o.value}
              type="button"
              size="sm"
              variant="ghost"
              className={cn(
                "h-7 rounded-sm px-2.5 text-xs",
                isActive && "bg-primary text-primary-foreground hover:bg-primary/90",
                // Visually muted but still clickable — the parent intercepts
                // the click to surface a "not available" toast.
                o.disabled && "opacity-40",
              )}
              onClick={() => onChange(o.value)}
              title={o.disabled ? `${o.label} not available` : undefined}
            >
              {o.label}
            </Button>
          );
        })}
      </div>
    </div>
  );
}
