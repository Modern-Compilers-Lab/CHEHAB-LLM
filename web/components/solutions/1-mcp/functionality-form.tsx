"use client";

import { useEffect, useState } from "react";
import { XIcon, PlayIcon, Loader2Icon } from "lucide-react";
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
import { agentApi } from "@/lib/api";
import type { Functionality } from "./capability-tiles";

export interface FormValues {
  benchmark?: string;
  slot_count?: number;
  strategy?: "stage_a" | "ofat" | "full";
  expression?: string;
  model?: string;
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
}

export function FunctionalityForm({
  functionality,
  onSubmit,
  onCancel,
  running,
}: FunctionalityFormProps) {
  const [benchmark, setBenchmark] = useState("");
  const [benchmarks, setBenchmarks] = useState<string[]>([]);
  const [slotCount, setSlotCount] = useState(4);
  const [strategy, setStrategy] = useState<"stage_a" | "ofat" | "full">("stage_a");
  const [expression, setExpression] = useState("");
  const [model, setModel] = useState("anthropic:claude-opus-4-6");
  const [maxIterations, setMaxIterations] = useState(2);
  const [maxCandidates, setMaxCandidates] = useState(5);
  const [useSmt, setUseSmt] = useState(true);
  const [measureExecution, setMeasureExecution] = useState(true);

  useEffect(() => {
    if (functionality.id === "generate-dsl" || functionality.id === "optimize-config") {
      agentApi.listBenchmarks().then((r) => setBenchmarks(r.benchmarks)).catch(() => {});
    }
  }, [functionality.id]);

  const canSubmit =
    (functionality.id === "generate-dsl" && benchmark) ||
    (functionality.id === "verify-veclang" && expression.trim().length > 0) ||
    (functionality.id === "optimize-config" && benchmark) ||
    (functionality.id === "optimize-llm" && expression.trim().length > 0);

  const submit = () => {
    if (!canSubmit) return;
    switch (functionality.id) {
      case "generate-dsl":
        onSubmit({ benchmark, slot_count: slotCount });
        break;
      case "verify-veclang":
        onSubmit({ expression: expression.trim() });
        break;
      case "optimize-config":
        onSubmit({ benchmark, slot_count: slotCount, strategy });
        break;
      case "optimize-llm":
        onSubmit({
          expression: expression.trim(),
          slot_count: slotCount,
          model: model || undefined,
          max_iterations: maxIterations,
          max_candidates: maxCandidates,
          use_smt: useSmt,
          measure_execution: measureExecution,
        });
        break;
    }
  };

  return (
    <Card className="mx-auto w-full max-w-2xl p-4">
      <div className="mb-3 flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <functionality.Icon className="size-4 text-primary" />
            <span className="font-medium">{functionality.title}</span>
          </div>
          <p className="mt-1 text-xs text-muted-foreground">{functionality.description}</p>
        </div>
        <Button variant="ghost" size="icon" onClick={onCancel} className="size-7">
          <XIcon className="size-3.5" />
        </Button>
      </div>

      <div className="flex flex-col gap-3">
        {(functionality.id === "generate-dsl" || functionality.id === "optimize-config") && (
          <div className="grid grid-cols-2 gap-3">
            <div className="flex flex-col gap-1.5">
              <Label className="text-xs">Benchmark</Label>
              <Select value={benchmark} onValueChange={(v) => setBenchmark(v ?? "")}>
                <SelectTrigger className="h-9">
                  <SelectValue placeholder="Select a benchmark" />
                </SelectTrigger>
                <SelectContent>
                  {benchmarks.length === 0 && (
                    <SelectItem value="__none" disabled>
                      No benchmarks (backend not running?)
                    </SelectItem>
                  )}
                  {benchmarks.map((b) => (
                    <SelectItem key={b} value={b}>
                      {b}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="flex flex-col gap-1.5">
              <Label className="text-xs">Slot count</Label>
              <Input
                type="number"
                min={1}
                max={32768}
                value={slotCount}
                onChange={(e) => setSlotCount(parseInt(e.target.value || "1", 10))}
                className="h-9"
              />
            </div>
          </div>
        )}

        {functionality.id === "optimize-config" && (
          <div className="flex flex-col gap-1.5">
            <Label className="text-xs">Search strategy</Label>
            <Select value={strategy} onValueChange={(v) => v && setStrategy(v as typeof strategy)}>
              <SelectTrigger className="h-9">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="stage_a">Stage A (recommended)</SelectItem>
                <SelectItem value="ofat">One factor at a time</SelectItem>
                <SelectItem value="full">Full grid (slow)</SelectItem>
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

        {functionality.id === "optimize-llm" && (
          <div className="flex flex-col gap-3">
            <div className="grid grid-cols-2 gap-3">
              <div className="flex flex-col gap-1.5">
                <Label className="text-xs">Slot count</Label>
                <Input
                  type="number"
                  min={1}
                  value={slotCount}
                  onChange={(e) => setSlotCount(parseInt(e.target.value || "1", 10))}
                  className="h-9"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <Label className="text-xs">Model</Label>
                <Input
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="anthropic:claude-opus-4-6 or openrouter:anthropic/claude-3.5-sonnet"
                  className="h-9 font-mono text-xs"
                />
              </div>
            </div>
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
                <Label className="text-xs">Max candidates / iter</Label>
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
            <div className="flex flex-wrap gap-4">
              <label className="flex items-center gap-2 text-xs">
                <Switch checked={useSmt} onCheckedChange={setUseSmt} />
                <span>SMT verification (Z3)</span>
              </label>
              <label className="flex items-center gap-2 text-xs">
                <Switch checked={measureExecution} onCheckedChange={setMeasureExecution} />
                <span>Measure HE execution</span>
              </label>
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
                Running
              </>
            ) : (
              <>
                <PlayIcon className="size-3.5" />
                Run
              </>
            )}
          </Button>
        </div>
      </div>
    </Card>
  );
}
