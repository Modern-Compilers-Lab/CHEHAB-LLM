"use client";

import { useMemo } from "react";
import { ChevronsDownUpIcon, ChevronsUpDownIcon, StopCircleIcon } from "lucide-react";
import { MethodToolbar, PillGroup, ResetButton } from "@/components/shared/method-toolbar";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { ChatPanel } from "@/components/shared/chat-panel";
import { EmptyState } from "@/components/shared/empty-state";
import { MetricsCard } from "@/components/shared/metrics-card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Button } from "@/components/ui/button";
import { VerificationPanel } from "@/components/solutions/3-agentic/verification-panel";
import { CompilerFeedbackPanel } from "@/components/solutions/3-agentic/compiler-feedback-panel";
import { CostBreakdownPanel } from "@/components/solutions/3-agentic/cost-breakdown-panel";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { AgenticExecMode, AgenticVariantId } from "@/lib/api";
import { useAgenticSession } from "./context";

export default function Solution3Page() {
  const {
    mode,
    setMode,
    selected,
    result,
    messages,
    replay,
    benchmarks,
    loadBenchmark,
    isRunning,
    metricsRows,
    verification,
    compilerRuns,
    progress,
    liveAnswerJson,
    stream,
    agenticVariant,
    setAgenticVariant,
    agenticVariants,
    activeVariantInfo,
    expandAll,
    setExpandAll,
    stopAll,
    reset,
  } = useAgenticSession();

  // Group variants by model_id so the model dropdown has one entry per
  // distinct model (with-exec / no-exec collapse into a single dropdown
  // option). Variants without model metadata are skipped.
  const models = useMemo(() => {
    const map = new Map<string, { id: string; label: string }>();
    for (const v of agenticVariants) {
      if (!v.model_id) continue;
      if (!map.has(v.model_id)) {
        map.set(v.model_id, { id: v.model_id, label: v.model_label ?? v.model_id });
      }
    }
    return Array.from(map.values());
  }, [agenticVariants]);

  // Static fallback labels so the toolbar shows a sensible model name
  // before the /api/agentic/variants response lands. Mirrors the labels
  // declared in server/config.py.
  const FALLBACK_MODEL_LABEL: Record<string, string> = {
    claude_with_exec: "Sonnet 4.6",
    claude_no_exec: "Sonnet 4.6",
    haiku_no_exec: "Haiku 4.5",
    codex_v3: "Codex 5.3",
    kimi: "Kimi K2",
  };
  const FALLBACK_MODEL_ID: Record<string, string> = {
    claude_with_exec: "claude_sonnet",
    claude_no_exec: "claude_sonnet",
    haiku_no_exec: "claude_haiku",
    codex_v3: "codex",
    kimi: "kimi",
  };

  const currentModelId =
    activeVariantInfo?.model_id ?? FALLBACK_MODEL_ID[agenticVariant] ?? null;
  const currentModelLabel =
    activeVariantInfo?.model_label ?? FALLBACK_MODEL_LABEL[agenticVariant] ?? agenticVariant;
  const currentExecMode: AgenticExecMode =
    activeVariantInfo?.exec_mode ?? "with_exec";

  // Only enable an exec pill when at least one variant exists for the
  // current model with that exec mode.
  const execAvailable = (m: AgenticExecMode): boolean =>
    agenticVariants.some(
      (v) => v.model_id === currentModelId && v.exec_mode === m,
    );

  // Static (modelId, execMode) -> variantId map. Used when the live variants
  // list hasn't resolved yet so the picker still dispatches a sane variant.
  const FALLBACK_VARIANT_ID: Record<string, AgenticVariantId> = {
    "claude_sonnet|with_exec": "claude_with_exec",
    "claude_sonnet|no_exec": "claude_no_exec",
    "claude_haiku|no_exec": "haiku_no_exec",
    "codex|with_exec": "codex_v3",
    "codex|no_exec": "codex_no_exec",
    "kimi|with_exec": "kimi",
  };
  const pickModel = (modelId: string) => {
    const candidate =
      agenticVariants.find(
        (v) => v.model_id === modelId && v.exec_mode === currentExecMode,
      ) ?? agenticVariants.find((v) => v.model_id === modelId);
    if (candidate) {
      setAgenticVariant(candidate.id as AgenticVariantId);
      return;
    }
    const fb =
      FALLBACK_VARIANT_ID[`${modelId}|${currentExecMode}`] ??
      FALLBACK_VARIANT_ID[`${modelId}|with_exec`] ??
      FALLBACK_VARIANT_ID[`${modelId}|no_exec`];
    if (fb) setAgenticVariant(fb);
  };
  const pickExec = (m: AgenticExecMode) => {
    const candidate = agenticVariants.find(
      (v) => v.model_id === currentModelId && v.exec_mode === m,
    );
    if (candidate) {
      setAgenticVariant(candidate.id as AgenticVariantId);
      return;
    }
    const fb = currentModelId ? FALLBACK_VARIANT_ID[`${currentModelId}|${m}`] : undefined;
    if (fb) setAgenticVariant(fb);
  };

  const hasContent = selected != null || messages.length > 0;

  // Theater mode: drop benchmarks that never produced a measurable run for
  // the active variant (compile/codegen failures). The backend already
  // scopes the benchmark list per variant, so we only need to filter out
  // entries with no metric data.
  const visibleBenchmarks = useMemo(() => {
    if (mode === "live") return benchmarks;
    return benchmarks.filter((b) => {
      const hasMetric =
        (b.exec_ms_after != null && Number.isFinite(b.exec_ms_after)) ||
        (b.mul_depth_after != null && Number.isFinite(b.mul_depth_after)) ||
        (b.total_ops_after != null && Number.isFinite(b.total_ops_after));
      return hasMetric;
    });
  }, [mode, benchmarks]);

  return (
    <div className="flex flex-col">
      <MethodToolbar
        left={
          <>
            <Select
              value={currentModelId ?? ""}
              onValueChange={(v) => v && pickModel(v)}
            >
              <SelectTrigger className="h-8 w-32 text-xs">
                <SelectValue placeholder="Model">{currentModelLabel}</SelectValue>
              </SelectTrigger>
              <SelectContent>
                {(() => {
                  if (models.length > 0) return models;
                  // Brief fallback while /api/agentic/variants resolves.
                  // Dedup by model_id since claude_sonnet appears twice
                  // (with-exec / no-exec).
                  const seen = new Set<string>();
                  const fallback: Array<{ id: string; label: string }> = [];
                  for (const variantId of Object.keys(FALLBACK_MODEL_LABEL)) {
                    const id = FALLBACK_MODEL_ID[variantId];
                    if (!id || seen.has(id)) continue;
                    seen.add(id);
                    fallback.push({ id, label: FALLBACK_MODEL_LABEL[variantId] });
                  }
                  return fallback;
                })().map((m) => (
                  <SelectItem key={m.id} value={m.id}>
                    {m.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <PillGroup<AgenticExecMode>
              value={currentExecMode}
              onChange={pickExec}
              options={[
                {
                  value: "with_exec",
                  label: "With exec",
                  disabled: !execAvailable("with_exec"),
                },
                {
                  value: "no_exec",
                  label: "No exec",
                  disabled: !execAvailable("no_exec"),
                },
              ]}
            />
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
            {isRunning && (
              <Button
                variant="ghost"
                size="sm"
                onClick={stopAll}
                className="h-7 gap-1 px-2 text-[11px]"
              >
                <StopCircleIcon className="size-3" />
                Stop
              </Button>
            )}
            {hasContent && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 gap-1 px-2 text-[11px]"
                onClick={() => setExpandAll(!expandAll)}
                title={expandAll ? "Collapse all steps" : "Expand all steps"}
              >
                {expandAll ? (
                  <ChevronsDownUpIcon className="size-3" />
                ) : (
                  <ChevronsUpDownIcon className="size-3" />
                )}
                {expandAll ? "Collapse" : "Expand"}
              </Button>
            )}
            <ResetButton onClick={reset} visible={hasContent} />
          </>
        }
      />

      {mode !== "live" && activeVariantInfo && !activeVariantInfo.has_trace && (
        <div className="border-b bg-amber-500/5 text-xs text-amber-700 dark:text-amber-400">
          <div className="mx-auto max-w-7xl px-4 py-2">
            <span className="font-medium">{activeVariantInfo.label}</span> ships
            aggregated benchmark results only. No per-step tool trace was captured for this run, so the chat panel will display the saved summary instead of an interactive replay.
          </div>
        </div>
      )}

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex h-[calc(100vh-9rem)] flex-col border-r">
          {messages.length === 0 ? (
            <EmptyState
              title={
                mode === "theater"
                  ? "Replay an agentic run"
                  : "Run the agentic pipeline live"
              }
              description={(() => {
                const execLabel =
                  currentExecMode === "with_exec" ? "with HE execution" : "without HE execution";
                const variantLabel = activeVariantInfo?.label ?? `${currentModelLabel} (${execLabel})`;
                if (mode === "theater") {
                  return `Pick a benchmark from the dropdown above. Theater mode replays the cached tool trace for ${variantLabel}.`;
                }
                return `Pick a benchmark from the dropdown above. ${currentModelLabel} runs ${execLabel}: it plans, calls tools, verifies equivalence, and reports metrics in real time.`;
              })()}
            />
          ) : (
            <ChatPanel messages={messages} />
          )}
        </div>

        <ScrollArea className="h-[calc(100vh-9rem)]">
          <div className="flex flex-col gap-3 p-4">
            <VerificationPanel results={verification} />
            <CompilerFeedbackPanel
              runs={compilerRuns}
              referenceMs={result?.metrics.execution.before.execution_time_ms ?? null}
              liveCompleted={mode === "live" && stream.status === "completed"}
            />
            <CostBreakdownPanel
              operationCounts={
                (result?.metrics?.symbolic?.after?.operation_counts ??
                  ((liveAnswerJson?.metrics as Record<string, Record<string, unknown>> | undefined)
                    ?.symbolic?.after as Record<string, unknown> | undefined)
                    ?.operation_counts) as Record<string, number> | undefined
              }
            />
            <MetricsCard title="Metrics" rows={metricsRows} />
          </div>
        </ScrollArea>
      </div>
    </div>
  );
}
