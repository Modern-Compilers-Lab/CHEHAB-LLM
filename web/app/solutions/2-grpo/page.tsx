"use client";

import { SolutionHeader } from "@/components/shared/solution-header";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { GroupedBenchmarkSelector } from "@/components/shared/grouped-benchmark-selector";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { RuleStepCard } from "@/components/solutions/2-grpo/rule-step-card";
import { VariantPicker } from "@/components/solutions/2-grpo/variant-picker";
import { useGrpoSession } from "./context";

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
    status,
    variant,
    setVariant,
    maxIters,
    setMaxIters,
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
  } = useGrpoSession();

  const ready = !!status?.ready;
  const anyLoaded = (status?.variants ?? []).some((v) => v.loaded);
  const shownSteps = mode === "theater" ? displayedSteps : steps;
  const total = Math.max(steps.length, maxIters, 1);

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={2}
        title="GRPO Model"
        tagline="Fine-tuned model picks rewriting rules step-by-step"
        right={
          <ModeToggle
            mode={mode}
            onChange={(m) => {
              setMode(m);
              if (m === "theater" && steps.length > 0) theaterPlay();
            }}
            liveActivity={isRunning}
          />
        }
      />

      <div className="border-b bg-muted/30">
        <div className="mx-auto flex w-full max-w-7xl flex-wrap items-center gap-4 px-4 py-2">
          <VariantPicker
            value={variant}
            onChange={setVariant}
            variants={status?.variants ?? []}
            defaultVariant={status?.default_variant}
            disabled={isRunning}
          />

          <div className="flex items-center gap-1.5">
            <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
              Max iters
            </span>
            <input
              type="number"
              min={1}
              max={50}
              value={maxIters}
              onChange={(e) =>
                setMaxIters(Math.max(1, Math.min(50, Number(e.target.value) || 1)))
              }
              className="h-7 w-14 rounded border bg-background px-2 font-mono text-xs"
              disabled={isRunning}
            />
          </div>

          <div className="ml-auto flex items-center gap-2">
            <Badge variant={ready ? "default" : "secondary"} className="text-[10px] uppercase">
              {status === null ? "…" : ready ? "ready" : anyLoaded ? "partial" : "offline"}
            </Badge>
            {status?.backend_url && (
              <code className="text-[10px] text-muted-foreground">{status.backend_url}</code>
            )}
          </div>
        </div>
      </div>

      {mode === "theater" && (
        <div className="border-b bg-muted/40">
          <div className="mx-auto max-w-7xl px-4 py-2">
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
        </div>
      )}

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex h-[calc(100vh-12rem)] flex-col border-r">
          <ChatPanel messages={messages}>
            <div className="flex flex-col gap-2">
              <div className="flex items-center gap-2">
                <span className="whitespace-nowrap text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                  Pick benchmark
                </span>
                <GroupedBenchmarkSelector
                  benchmarks={benchmarks}
                  value={selectedBenchmark}
                  onChange={setSelectedBenchmark}
                />
              </div>
              <ExpressionInput
                value={input}
                onChange={setInput}
                onSubmit={submit}
                isRunning={isRunning}
                onStop={cancel}
                placeholder="(Vec (+ (* o1 c1) (* o2 c2)))"
              />
            </div>
          </ChatPanel>
        </div>

        <div className="flex h-[calc(100vh-12rem)] flex-col">
          <div className="flex items-center justify-between border-b bg-muted/30 px-4 py-2">
            <div className="text-xs font-medium uppercase tracking-wider text-muted-foreground">
              Rule trace
            </div>
            {steps.length > 0 && (
              <div className="font-mono text-[10px] text-muted-foreground">
                {mode === "theater" ? `${displayCount} / ${steps.length}` : `${steps.length} / ${total}`} steps
              </div>
            )}
          </div>
          <ScrollArea className="flex-1">
            <div className="flex flex-col gap-3 p-4">
              {shownSteps.length === 0 && (
                <Card className="p-8 text-center text-sm text-muted-foreground">
                  {mode === "theater" && steps.length > 0
                    ? "Press play to replay the optimization steps."
                    : anyLoaded
                      ? "Submit an expression to see the GRPO model select and apply rewriting rules."
                      : "GRPO backend is not loaded yet. Start the SLURM job and ensure GRPO_MODEL_DIR_COT or GRPO_MODEL_DIR_NO_COT is set."}
                </Card>
              )}
              {shownSteps.map((s) => (
                <RuleStepCard key={s.step} step={s} />
              ))}
            </div>
          </ScrollArea>
        </div>
      </div>
    </div>
  );
}
