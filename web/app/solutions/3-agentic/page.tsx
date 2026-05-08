"use client";

import { SolutionHeader } from "@/components/shared/solution-header";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { ModelPill } from "@/components/shared/model-pill";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { MetricsCard } from "@/components/shared/metrics-card";
import { ScrollArea } from "@/components/ui/scroll-area";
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
import { useAgenticSession, CUSTOM_MODEL_VALUE, DEFAULT_MODEL_VALUE } from "./context";

export default function Solution3Page() {
  const {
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
    metricsRows,
    verification,
    compilerRuns,
    progress,
    currentProvider,
    resolvedModel,
    liveAnswerJson,
  } = useAgenticSession();

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={3}
        title="FHE-Agentic"
        tagline="Claude Code with tools, compiler feedback, and SMT verification"
        right={
          <>
            <div
              key={mode === "live" ? "live-controls" : "theater-pill"}
              className="flex items-center gap-1.5 animate-in fade-in duration-200"
            >
              {mode === "live" ? (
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
              ) : (
                <ModelPill />
              )}
            </div>
            <ModeToggle
              mode={mode}
              onChange={setMode}
              liveActivity={
                stream.status === "connecting" ||
                stream.status === "thinking" ||
                stream.status === "streaming"
              }
              theaterActivity={replay.state === "playing" || replay.state === "loading"}
            />
          </>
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
          {mode === "live" ? (
            <div
              key="live-status"
              className="flex min-w-0 flex-1 items-center gap-2 text-xs text-muted-foreground animate-in fade-in duration-200"
            >
              {stream.status === "connecting" ||
              stream.status === "streaming" ||
              stream.status === "thinking" ? (
                <>
                  <span className="inline-block size-2 animate-pulse rounded-full bg-red-500" />
                  <span>
                    Live · {stream.toolCalls.length} tool call
                    {stream.toolCalls.length !== 1 ? "s" : ""}
                  </span>
                </>
              ) : stream.status === "completed" ? (
                <span>
                  {stream.toolCalls.length} tool call
                  {stream.toolCalls.length !== 1 ? "s" : ""} · done
                </span>
              ) : stream.status === "error" ? (
                <span className="text-destructive">Error · {stream.errorMessage}</span>
              ) : selected ? (
                <span>Select a benchmark to run live</span>
              ) : null}
            </div>
          ) : (
            <div key="theater-controls" className="min-w-0 flex-1 animate-in fade-in duration-200">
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
          )}
          <div className="text-xs text-muted-foreground">
            {mode !== "live" &&
              (replay.totalEntries
                ? `${replay.currentIndex} / ${replay.totalEntries} tool calls`
                : selected
                  ? "Loading…"
                  : "")}
          </div>
        </div>
      </div>

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex h-[calc(100vh-14rem)] flex-col border-r">
          <ChatPanel messages={messages}>
            <ExpressionInput
              value={input}
              onChange={setInput}
              onSubmit={submit}
              isRunning={isRunning}
              onStop={stopAll}
              placeholder="Type benchmark name (e.g. max_3) or a VecLang expression"
            />
          </ChatPanel>
        </div>

        <ScrollArea className="h-[calc(100vh-14rem)]">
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
