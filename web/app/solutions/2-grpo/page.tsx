"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { SolutionHeader } from "@/components/shared/solution-header";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { BenchmarkSelector } from "@/components/shared/benchmark-selector";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { RuleStepCard, type RuleStep } from "@/components/solutions/2-grpo/rule-step-card";
import { VariantPicker } from "@/components/solutions/2-grpo/variant-picker";
import { useBenchmarks } from "@/lib/hooks/use-benchmarks";
import {
  getResult,
  grpoApi,
  openGrpoOptimizeStream,
  type GrpoOptimizeResult,
  type GrpoOptimizeStep,
  type GrpoStatus,
  type GrpoVariant,
} from "@/lib/api";
import type { ChatMessage, ReplayMode, ReplayState } from "@/lib/types";

function newMessage(
  role: ChatMessage["role"],
  content: string,
  extras: Partial<ChatMessage> = {},
): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    timestamp: Date.now(),
    ...extras,
  };
}

function toRuleStep(s: GrpoOptimizeStep, total?: number): RuleStep {
  return {
    step: s.step,
    total,
    rule: s.rule,
    target_id: s.target_id,
    direction: s.direction,
    expressionBefore: s.expr_before,
    expressionAfter: s.expr_after,
    costBefore: s.cost_before,
    costAfter: s.cost_after,
    generateSeconds: s.generate_seconds ?? null,
    parsedActionIndex: s.parsed_action_index ?? null,
  };
}

export default function Solution2Page() {
  const [mode, setMode] = useState<ReplayMode>("live");
  const [replayState, setReplayState] = useState<ReplayState>("idle");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [steps, setSteps] = useState<RuleStep[]>([]);
  const [input, setInput] = useState("");
  const [speed, setSpeed] = useState(10);
  const [selectedBenchmark, setSelectedBenchmark] = useState<string | null>(null);
  const { data: benchmarks } = useBenchmarks("3-agentic");

  // GRPO backend state
  const [status, setStatus] = useState<GrpoStatus | null>(null);
  const [variant, setVariant] = useState<GrpoVariant>("cot");
  const [maxIters, setMaxIters] = useState<number>(5);
  const abortRef = useRef<(() => void) | null>(null);

  // Load benchmark into input on selection
  useEffect(() => {
    if (!selectedBenchmark) return;
    getResult("3-agentic", selectedBenchmark)
      .then((r) => setInput(r.expressions.actual_expression))
      .catch(() => {});
  }, [selectedBenchmark]);

  // Poll backend status every 10s so the variant picker reflects reality.
  useEffect(() => {
    let alive = true;
    const fetchOnce = async () => {
      try {
        const s = await grpoApi.status();
        if (!alive) return;
        setStatus(s);
        // Snap the picker to whichever variant is actually loaded if the
        // current selection isn't available. This prevents sending a
        // request the backend will reject.
        const loaded = s.variants.filter((v) => v.loaded).map((v) => v.variant);
        if (loaded.length > 0 && !loaded.includes(variant)) {
          setVariant((s.default_variant && loaded.includes(s.default_variant))
            ? s.default_variant
            : loaded[0]!);
        }
      } catch {
        // Swallow: status is best-effort; the UI handles reachable=false
        // below by disabling the submit button.
      }
    };
    fetchOnce();
    const id = setInterval(fetchOnce, 10_000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [variant]);

  const cancel = useCallback(() => {
    abortRef.current?.();
    abortRef.current = null;
    setReplayState("idle");
  }, []);

  const submit = async () => {
    if (!input.trim()) return;
    if (!status?.reachable) {
      toast.error("GRPO backend not reachable. Check that the SLURM job is running.");
      return;
    }
    const loadedVariants = status.variants.filter((v) => v.loaded).map((v) => v.variant);
    if (loadedVariants.length === 0) {
      toast.error("No GRPO variants loaded. Edit GRPO_MODEL_DIR_COT / GRPO_MODEL_DIR_NO_COT.");
      return;
    }
    if (!loadedVariants.includes(variant)) {
      toast.error(`Variant "${variant}" not loaded. Choose ${loadedVariants.join(" or ")}.`);
      return;
    }

    const expression = input.trim();
    setMessages((prev) => [
      ...prev,
      newMessage("user", expression),
      newMessage("assistant", `Running GRPO optimization (${variant}, max_iters=${maxIters})…`, {
        pending: true,
      }),
    ]);
    setInput("");
    setSteps([]);
    setReplayState("playing");

    let finalResult: GrpoOptimizeResult | null = null;
    const streamHandle = openGrpoOptimizeStream(
      {
        expression,
        variant,
        max_iters: maxIters,
        include_prompts: false,
        include_raw_output: false,
      },
      {
        onStep: (s) => {
          setSteps((prev) => [...prev, toRuleStep(s, maxIters)]);
        },
        onResult: (r) => {
          finalResult = r;
        },
        onError: (err) => {
          toast.error(`GRPO error: ${err.error}${err.detail ? ` — ${JSON.stringify(err.detail).slice(0, 200)}` : ""}`);
        },
      },
    );
    abortRef.current = streamHandle.abort;

    try {
      await streamHandle.done;
    } finally {
      abortRef.current = null;
    }

    // Replace the pending assistant message with the summary.
    setMessages((prev) => {
      const without = prev.filter((m) => !m.pending);
      const summary = finalResult
        ? summarize(finalResult)
        : `Optimization finished with no result (cancelled or errored).`;
      return [...without, newMessage("assistant", summary)];
    });
    setReplayState("completed");
  };

  const total = Math.max(maxIters, 1);
  const progress = steps.length / total;
  const ready = !!status?.ready;
  const anyLoaded = (status?.variants ?? []).some((v) => v.loaded);

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={2}
        title="GRPO Model"
        tagline="Fine-tuned model picks rewriting rules step-by-step"
        right={<ModeToggle mode={mode} onChange={setMode} />}
      />

      <div className="border-b bg-muted/30">
        <div className="mx-auto flex w-full max-w-7xl flex-wrap items-center gap-4 px-4 py-2">
          <VariantPicker
            value={variant}
            onChange={setVariant}
            variants={status?.variants ?? []}
            defaultVariant={status?.default_variant}
            disabled={replayState === "playing"}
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
              onChange={(e) => setMaxIters(Math.max(1, Math.min(50, Number(e.target.value) || 1)))}
              className="h-7 w-14 rounded border bg-background px-2 font-mono text-xs"
              disabled={replayState === "playing"}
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
              progress={progress}
              speed={speed}
              onPlayPause={() => setReplayState((s) => (s === "playing" ? "paused" : "playing"))}
              onRestart={() => {
                setSteps([]);
                setReplayState("idle");
              }}
              onSkipToEnd={() => setReplayState("completed")}
              onSpeedChange={setSpeed}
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
                <BenchmarkSelector
                  benchmarks={benchmarks}
                  value={selectedBenchmark}
                  onChange={setSelectedBenchmark}
                  placeholder="Search or type your own expression…"
                />
              </div>
              <ExpressionInput
                value={input}
                onChange={setInput}
                onSubmit={submit}
                placeholder="(Vec (+ (* o1 c1) (* o2 c2)))"
                disabled={replayState === "playing"}
              />
              {replayState === "playing" && (
                <button
                  type="button"
                  onClick={cancel}
                  className="self-end text-xs text-muted-foreground hover:text-foreground"
                >
                  Cancel
                </button>
              )}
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
                {steps.length}/{total} steps
              </div>
            )}
          </div>
          <ScrollArea className="flex-1">
            <div className="flex flex-col gap-3 p-4">
              {steps.length === 0 && (
                <Card className="p-8 text-center text-sm text-muted-foreground">
                  {anyLoaded
                    ? "Submit an expression to see the GRPO model select and apply rewriting rules."
                    : "GRPO backend is not loaded yet. Start the SLURM job and ensure GRPO_MODEL_DIR_COT or GRPO_MODEL_DIR_NO_COT is set."}
                </Card>
              )}
              {steps.map((s) => (
                <RuleStepCard key={s.step} step={s} />
              ))}
            </div>
          </ScrollArea>
        </div>
      </div>
    </div>
  );
}

function summarize(r: GrpoOptimizeResult): string {
  const delta = r.cost_delta;
  const improved = delta != null && delta < 0;
  const sign = delta == null ? "?" : delta > 0 ? "+" : "";
  return (
    `[${r.variant}${r.prompt_include_cot ? " · CoT" : " · no-CoT"}] ` +
    `${r.stopped_reason} after ${r.steps_taken} step(s). ` +
    `initial_cost=${r.initial_cost?.toFixed(3) ?? "?"} → final_cost=${r.final_cost?.toFixed(3) ?? "?"} ` +
    `(${sign}${delta?.toFixed(3) ?? "?"}${improved ? " ↓ improved" : ""}). ` +
    `${r.total_seconds.toFixed(1)}s`
  );
}
