"use client";

import { useEffect, useMemo, useState } from "react";
import { XIcon, SendIcon, Loader2Icon, ArrowRightIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { LiveBenchmarkPicker } from "./live-benchmark-picker";
import { agentApi } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { Functionality } from "./capability-tiles";

type StrategyValue = "stage_a" | "ofat" | "full";

interface StrategyOption {
  value: StrategyValue;
  label: string;
  description: string;
  tag?: string;
}

const STRATEGY_OPTIONS: StrategyOption[] = [
  {
    value: "stage_a",
    label: "Two-stage sweep",
    tag: "Recommended",
    description:
      "Structural flags first (vectorize, optimization_method, window), then secondary tuning.",
  },
  {
    value: "ofat",
    label: "One factor at a time",
    description:
      "Vary one flag while holding others at the baseline.",
  },
  {
    value: "full",
    label: "Full grid",
    tag: "Slow",
    description:
      "Exhaustively combine every flag value.",
  },
];

const STRATEGY_LABEL: Record<StrategyValue, string> = Object.fromEntries(
  STRATEGY_OPTIONS.map((o) => [o.value, o.label]),
) as Record<StrategyValue, string>;

export interface FormValues {
  benchmark?: string;
  slot_count?: number;
  strategy?: "stage_a" | "ofat" | "full";
  expression?: string;
  question?: string;
  max_iterations?: number;
  max_candidates?: number;
  use_smt?: boolean;
  measure_execution?: boolean;
}

interface FunctionalityFormProps {
  functionality: Functionality;
  onSubmit: (values: FormValues) => void;
  onCancel: () => void;
  running?: boolean;
  /** Optional pre-fill from the orchestrator's classify payload. */
  initialValues?: FormValues;
}

export function FunctionalityForm({
  functionality,
  onSubmit,
  onCancel,
  running,
  initialValues,
}: FunctionalityFormProps) {
  const [benchmark, setBenchmark] = useState(initialValues?.benchmark ?? "");
  const [benchmarks, setBenchmarks] = useState<string[]>([]);
  const [slotCount, setSlotCount] = useState(initialValues?.slot_count ?? 4);
  const [strategy, setStrategy] = useState<StrategyValue>(
    (initialValues?.strategy as StrategyValue | undefined) ?? "stage_a",
  );
  const [expression, setExpression] = useState(initialValues?.expression ?? "");
  const [question, setQuestion] = useState(initialValues?.question ?? "");
  const [maxIterations, setMaxIterations] = useState(initialValues?.max_iterations ?? 2);
  const [maxCandidates, setMaxCandidates] = useState(initialValues?.max_candidates ?? 5);
  const [useSmt, setUseSmt] = useState(initialValues?.use_smt ?? true);
  const [measureExecution, setMeasureExecution] = useState(
    initialValues?.measure_execution ?? true,
  );

  useEffect(() => {
    if (functionality.id === "generate-dsl" || functionality.id === "optimize-config") {
      agentApi.listBenchmarks().then((r) => setBenchmarks(r.benchmarks)).catch(() => {});
    }
  }, [functionality.id]);

  const canSubmit =
    (functionality.id === "generate-dsl" && benchmark) ||
    (functionality.id === "verify-veclang" && expression.trim().length > 0) ||
    (functionality.id === "optimize-config" && benchmark) ||
    (functionality.id === "optimize-llm" && expression.trim().length > 0) ||
    (functionality.id === "explain-chehab" && question.trim().length > 0);

  const currentValues: FormValues = useMemo(() => {
    switch (functionality.id) {
      case "generate-dsl":
        return { benchmark, slot_count: slotCount };
      case "verify-veclang":
        return { expression: expression.trim() };
      case "optimize-config":
        return { benchmark, slot_count: slotCount, strategy };
      case "optimize-llm":
        return {
          expression: expression.trim(),
          max_iterations: maxIterations,
          max_candidates: maxCandidates,
          use_smt: useSmt,
          measure_execution: measureExecution,
        };
      case "explain-chehab":
        return { question: question.trim() };
    }
  }, [
    functionality.id,
    benchmark,
    slotCount,
    strategy,
    expression,
    question,
    maxIterations,
    maxCandidates,
    useSmt,
    measureExecution,
  ]);

  // Mirror context.tsx::buildPromptFromValues so the user sees the exact
  // prompt the orchestrator will receive. Kept here (rather than imported)
  // to avoid a context dependency from a presentational component.
  const previewPrompt = useMemo(
    () => previewFor(functionality.id, currentValues),
    [functionality.id, currentValues],
  );

  const submit = () => {
    if (!canSubmit) return;
    onSubmit(currentValues);
  };

  return (
    <Card className="mx-auto w-full max-w-2xl p-4 animate-in fade-in slide-in-from-bottom-2 duration-300 shadow-sm">
      <div className="mb-3 flex items-start justify-between gap-2">
        <div>
          <span className="font-medium">{functionality.title}</span>
          <p className="mt-1 text-xs text-muted-foreground">{functionality.description}</p>
        </div>
        <Button variant="ghost" size="icon" onClick={onCancel} className="size-7">
          <XIcon className="size-3.5" />
        </Button>
      </div>

      <div className="flex flex-col gap-3">
        {(functionality.id === "generate-dsl" || functionality.id === "optimize-config") && (
          <div className="flex flex-col gap-1.5">
            <Label className="text-xs">Benchmark</Label>
            <LiveBenchmarkPicker
              available={benchmarks}
              type={benchmark || null}
              slotCount={slotCount}
              onChange={(t, s) => {
                setBenchmark(t);
                setSlotCount(s);
              }}
            />
            {benchmarks.length === 0 && (
              <p className="text-[10px] text-muted-foreground">
                No benchmarks loaded. Is the backend running?
              </p>
            )}
          </div>
        )}

        {functionality.id === "optimize-config" && (
          <div className="flex flex-col gap-1.5">
            <Label className="text-xs">Search strategy</Label>
            <Select value={strategy} onValueChange={(v) => v && setStrategy(v as typeof strategy)}>
              <SelectTrigger className="h-9">
                <SelectValue>{STRATEGY_LABEL[strategy]}</SelectValue>
              </SelectTrigger>
              <SelectContent className="max-h-72 scroll-smooth py-1">
                {STRATEGY_OPTIONS.map((opt) => (
                  <SelectItem
                    key={opt.value}
                    value={opt.value}
                    className="items-start gap-2 py-1.5"
                  >
                    <div className="flex flex-col gap-0.5">
                      <span className="text-[12px] font-medium leading-tight">
                        {opt.label}
                        {opt.tag && (
                          <span className="ml-1.5 rounded bg-primary/10 px-1 py-px text-[9px] font-medium uppercase tracking-wider text-primary">
                            {opt.tag}
                          </span>
                        )}
                      </span>
                      <span className="text-[10px] leading-snug text-muted-foreground">
                        {opt.description}
                      </span>
                    </div>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        )}

        {(functionality.id === "verify-veclang" || functionality.id === "optimize-llm") && (
          <div className="flex flex-col gap-1.5">
            <Label className="text-xs">VecLang expression</Label>
            <Textarea
              value={expression}
              onChange={(e) => setExpression(e.target.value)}
              rows={4}
              className="font-mono text-xs"
              placeholder="(Vec (+ (* o1 c1) (* o2 c2)))"
            />
          </div>
        )}

        {functionality.id === "explain-chehab" && (
          <div className="flex flex-col gap-3">
            <div className="flex flex-col gap-1.5">
              <Label className="text-xs">Your question about Chehab</Label>
              <Textarea
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                rows={4}
                className="text-xs"
                placeholder="e.g. What does optimization_method=1 do? What benchmarks exist? How does the SMT verifier work?"
              />
              <p className="text-[10px] text-muted-foreground">
                The explainer has read-only access to the MCP server (benchmarks, flags, parse check, repo reads) and returns markdown.
              </p>
            </div>
          </div>
        )}

        {functionality.id === "optimize-llm" && (
          <div className="flex flex-col gap-3">
            <div className="grid grid-cols-2 gap-3">
              <div className="flex flex-col gap-1.5">
                <Label className="text-xs">Max iterations</Label>
                <Input
                  type="number"
                  min={1}
                  max={10}
                  value={maxIterations}
                  onChange={(e) => setMaxIterations(parseInt(e.target.value || "1", 10))}
                  className="h-9"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label className="text-xs">Candidates per iteration</Label>
                <Input
                  type="number"
                  min={1}
                  max={20}
                  value={maxCandidates}
                  onChange={(e) => setMaxCandidates(parseInt(e.target.value || "1", 10))}
                  className="h-9"
                />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() => setUseSmt(!useSmt)}
                className={cn(
                  "flex items-center justify-between rounded-md border px-3 py-2 text-xs transition-colors",
                  useSmt
                    ? "border-primary/40 bg-primary/10 text-primary"
                    : "border-border text-muted-foreground hover:text-foreground",
                )}
              >
                <span className="flex items-center gap-2">
                  <span
                    className={cn(
                      "inline-block size-1.5 rounded-full",
                      useSmt ? "bg-emerald-500" : "bg-muted-foreground/40",
                    )}
                  />
                  SMT verification (Z3)
                </span>
                <span className="font-mono text-[10px] uppercase">
                  {useSmt ? "on" : "off"}
                </span>
              </button>
              <button
                type="button"
                onClick={() => setMeasureExecution(!measureExecution)}
                className={cn(
                  "flex items-center justify-between rounded-md border px-3 py-2 text-xs transition-colors",
                  measureExecution
                    ? "border-primary/40 bg-primary/10 text-primary"
                    : "border-border text-muted-foreground hover:text-foreground",
                )}
              >
                <span className="flex items-center gap-2">
                  <span
                    className={cn(
                      "inline-block size-1.5 rounded-full",
                      measureExecution ? "bg-emerald-500" : "bg-muted-foreground/40",
                    )}
                  />
                  Measure HE execution
                </span>
                <span className="font-mono text-[10px] uppercase">
                  {measureExecution ? "on" : "off"}
                </span>
              </button>
            </div>
          </div>
        )}

        {canSubmit && (
          <div className="rounded-md border border-dashed bg-muted/30 px-3 py-2 text-[11px] animate-in fade-in duration-200">
            <div className="mb-1 flex items-center gap-1.5 text-[9px] font-medium uppercase tracking-wider text-muted-foreground/70">
              <ArrowRightIcon className="size-2.5" />
              <span>Prompt sent to router</span>
            </div>
            <div className="font-mono leading-snug text-muted-foreground">
              {previewPrompt}
            </div>
          </div>
        )}

        <div className="flex items-center justify-end gap-2 border-t pt-3">
          <Button variant="ghost" onClick={onCancel} disabled={running}>
            Cancel
          </Button>
          <Button onClick={submit} disabled={!canSubmit || running} className="gap-2">
            {running ? (
              <>
                <Loader2Icon className="size-3.5 animate-spin" />
                Routing
              </>
            ) : (
              <>
                <SendIcon className="size-3.5" />
                Send
              </>
            )}
          </Button>
        </div>
      </div>
    </Card>
  );
}

function previewFor(fid: Functionality["id"], v: FormValues): string {
  switch (fid) {
    case "generate-dsl": {
      const slot = v.slot_count != null ? ` with slot_count=${v.slot_count}` : "";
      return `Compile and verify the Chehab DSL for benchmark "${v.benchmark}"${slot}.`;
    }
    case "verify-veclang":
      return `Verify this VecLang expression: ${(v.expression ?? "").trim()}`;
    case "optimize-config": {
      const parts: string[] = [];
      if (v.slot_count != null) parts.push(`slot_count=${v.slot_count}`);
      if (v.strategy) parts.push(`strategy=${v.strategy}`);
      const tail = parts.length ? ` (${parts.join(", ")})` : "";
      return `Find the best compiler configuration for "${v.benchmark}"${tail}.`;
    }
    case "optimize-llm": {
      const opts: string[] = [];
      if (v.max_iterations != null) opts.push(`max_iterations=${v.max_iterations}`);
      if (v.max_candidates != null)
        opts.push(`max_candidates_per_iteration=${v.max_candidates}`);
      if (v.use_smt != null) opts.push(`use_smt=${v.use_smt}`);
      if (v.measure_execution != null)
        opts.push(`measure_execution=${v.measure_execution}`);
      const tail = opts.length ? ` (${opts.join(", ")})` : "";
      return `Use the LLM optimizer to rewrite this VecLang expression${tail}: ${(v.expression ?? "").trim()}`;
    }
    case "explain-chehab":
      return (v.question ?? "").trim();
  }
}
