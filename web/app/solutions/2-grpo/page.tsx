"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { SolutionHeader } from "@/components/shared/solution-header";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { PlaybackControls } from "@/components/shared/playback-controls";
import { BenchmarkSelector } from "@/components/shared/benchmark-selector";
import { ScrollArea } from "@/components/ui/scroll-area";
import { RuleStepCard, type RuleStep } from "@/components/solutions/2-grpo/rule-step-card";
import { useBenchmarks } from "@/lib/hooks/use-benchmarks";
import { getResult } from "@/lib/api";
import type { ChatMessage, ReplayMode, ReplayState } from "@/lib/types";
import { Card } from "@/components/ui/card";

function newMessage(role: ChatMessage["role"], content: string, extras: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    timestamp: Date.now(),
    ...extras,
  };
}

const DEMO_STEPS: RuleStep[] = [
  {
    step: 1,
    total: 4,
    expressionBefore: "(Vec (+ (* o1 c1) (* o2 c2)))",
    expressionAfter: "(Vec (+ (* c1 o1) (* c2 o2)))",
    candidateRules: ["commutativity", "associativity", "identity"],
    selectedRule: "commutativity",
    scoreBefore: 42.1,
    scoreAfter: 43.5,
  },
  {
    step: 2,
    total: 4,
    expressionBefore: "(Vec (+ (* c1 o1) (* c2 o2)))",
    expressionAfter: "(Vec (* c1 (+ o1 (* (/ c2 c1) o2))))",
    candidateRules: ["distributivity", "factoring"],
    selectedRule: "factoring",
    scoreBefore: 43.5,
    scoreAfter: 51.2,
  },
];

export default function Solution2Page() {
  const [mode, setMode] = useState<ReplayMode>("live");
  const [replayState, setReplayState] = useState<ReplayState>("idle");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [steps, setSteps] = useState<RuleStep[]>([]);
  const [input, setInput] = useState("");
  const [speed, setSpeed] = useState(10);
  const [selectedBenchmark, setSelectedBenchmark] = useState<string | null>(null);
  const { data: benchmarks } = useBenchmarks("3-agentic");

  useEffect(() => {
    if (!selectedBenchmark) return;
    getResult("3-agentic", selectedBenchmark)
      .then((r) => {
        setInput(r.expressions.actual_expression);
      })
      .catch(() => {});
  }, [selectedBenchmark]);

  const submit = async () => {
    if (!input.trim()) return;
    setMessages((prev) => [...prev, newMessage("user", input.trim())]);
    setInput("");
    setReplayState("playing");

    if (mode === "live") {
      toast.info("GRPO live inference: connect the GRPO service to enable");
    }

    // Demo: animate through DEMO_STEPS
    setSteps([]);
    for (const step of DEMO_STEPS) {
      await new Promise((r) => setTimeout(r, 1200));
      setSteps((prev) => [...prev, step]);
    }
    setReplayState("completed");
    setMessages((prev) => [
      ...prev,
      newMessage("assistant", "Converged after 4 rewrites. Final score: 51.2 (+9.1)."),
    ]);
  };

  const progress = DEMO_STEPS.length === 0 ? 0 : steps.length / DEMO_STEPS.length;

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={2}
        title="GRPO Model"
        tagline="A fine-tuned model picks rewriting rules step-by-step"
        right={<ModeToggle mode={mode} onChange={setMode} />}
      />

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
              onSkipToEnd={() => {
                setSteps(DEMO_STEPS);
                setReplayState("completed");
              }}
              onSpeedChange={setSpeed}
            />
          </div>
        </div>
      )}

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="flex h-[calc(100vh-10rem)] flex-col border-r">
          <ChatPanel messages={messages}>
            <div className="flex flex-col gap-2">
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground whitespace-nowrap">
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
            </div>
          </ChatPanel>
        </div>

        <div className="flex h-[calc(100vh-10rem)] flex-col">
          <div className="border-b bg-muted/30 px-4 py-2">
            <div className="text-xs font-medium uppercase tracking-wider text-muted-foreground">Rule trace</div>
          </div>
          <ScrollArea className="flex-1">
            <div className="flex flex-col gap-3 p-4">
              {steps.length === 0 && (
                <Card className="p-8 text-center text-sm text-muted-foreground">
                  Submit an expression to see the GRPO model select and apply rewriting rules.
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
