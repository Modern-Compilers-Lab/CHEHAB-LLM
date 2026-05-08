"use client";

import { useEffect, useMemo, useState } from "react";
import { ScaleIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { ScrollArea } from "@/components/ui/scroll-area";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { getAllResults } from "@/lib/api";
import type { BenchmarkResult, SolutionId } from "@/lib/types";
import { formatDuration, formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

interface MethodCell {
  key: string;
  name: string;
  kind: "baseline" | "llm";
  accent: string;
  result: BenchmarkResult | null;
}

const COLUMN_DEFS: Array<{ key: string; name: string; kind: "baseline" | "llm"; accent: string; source?: SolutionId }> = [
  { key: "egraph", name: "egraph", kind: "baseline", accent: "text-slate-400" },
  { key: "rl", name: "RL", kind: "baseline", accent: "text-slate-400" },
  { key: "1-mcp", name: "FHE-Assistant", kind: "llm", accent: "text-sky-500" },
  { key: "2-grpo", name: "GRPO", kind: "llm", accent: "text-violet-500" },
  { key: "3-agentic", name: "FHE-Agentic", kind: "llm", accent: "text-amber-500", source: "3-agentic" },
  { key: "4-evolve", name: "FHE-Evolve", kind: "llm", accent: "text-emerald-500", source: "4-evolve" },
];

export default function ComparePage() {
  const [agentic, setAgentic] = useState<BenchmarkResult[]>([]);
  const [evolve, setEvolve] = useState<BenchmarkResult[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.allSettled([getAllResults("3-agentic"), getAllResults("4-evolve")]).then(([a, e]) => {
      if (a.status === "fulfilled") setAgentic(a.value);
      if (e.status === "fulfilled") setEvolve(e.value);
      if (a.status === "rejected" && e.status === "rejected") setError("Failed to load comparison data");
    });
  }, []);

  const allBenchmarks = useMemo(() => {
    const names = new Set<string>();
    agentic.forEach((r) => names.add(r.benchmark_name));
    evolve.forEach((r) => names.add(r.benchmark_name));
    return Array.from(names).sort();
  }, [agentic, evolve]);

  useEffect(() => {
    if (!selected && allBenchmarks.length > 0) setSelected(allBenchmarks[0]);
  }, [allBenchmarks, selected]);

  const filtered = allBenchmarks.filter((n) => n.toLowerCase().includes(search.toLowerCase()));

  const cells: MethodCell[] = COLUMN_DEFS.map((def) => {
    let result: BenchmarkResult | null = null;
    if (def.source === "3-agentic") result = agentic.find((r) => r.benchmark_name === selected) ?? null;
    else if (def.source === "4-evolve") result = evolve.find((r) => r.benchmark_name === selected) ?? null;
    return { key: def.key, name: def.name, kind: def.kind, accent: def.accent, result };
  });

  return (
    <div className="flex flex-col">
      <div className="border-b bg-card/50">
        <div className="mx-auto flex max-w-7xl items-center gap-3 px-4 py-3">
          <ScaleIcon className="size-5 text-primary" />
          <h1 className="text-lg font-semibold">Compare methods</h1>
          <span className="hidden text-sm text-muted-foreground md:inline">
            4 LLM solutions and 2 baselines
          </span>
          <div className="ml-auto w-64">
            <Input
              placeholder="Search benchmarks…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="h-8"
            />
          </div>
        </div>
      </div>

      {error && (
        <div className="mx-auto max-w-7xl px-4 py-4 text-sm text-rose-500">{error}</div>
      )}

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,240px)_minmax(0,1fr)]">
        <ScrollArea className="h-[calc(100vh-8rem)] border-r">
          <div className="flex flex-col gap-0.5 p-2">
            {filtered.map((name) => (
              <button
                key={name}
                onClick={() => setSelected(name)}
                className={cn(
                  "rounded-md border bg-transparent px-2 py-1.5 text-left text-xs font-mono transition-colors hover:bg-muted/50",
                  selected === name && "border-primary bg-primary/5",
                )}
              >
                {name}
              </button>
            ))}
          </div>
        </ScrollArea>

        <ScrollArea className="h-[calc(100vh-8rem)]">
          <div className="p-4">
            <div className="mb-3 flex items-center gap-2">
              <div className="text-lg font-semibold font-mono">{selected ?? "·"}</div>
              <Separator orientation="vertical" className="h-6" />
              <LegendDot color="bg-slate-400" label="Baseline" />
              <LegendDot color="bg-primary" label="LLM-based" />
            </div>

            <div className="mb-4 overflow-auto rounded-md border">
              <table className="w-full text-xs">
                <thead className="bg-muted/40">
                  <tr>
                    <th className="px-2 py-2 text-left font-medium">Metric</th>
                    {cells.map((c) => (
                      <th key={c.key} className={cn("px-2 py-2 text-right font-medium", c.accent)}>
                        <div className="flex flex-col items-end gap-0.5">
                          <span>{c.name}</span>
                          <span className="text-[9px] font-normal uppercase tracking-wider text-muted-foreground">
                            {c.kind}
                          </span>
                        </div>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <MetricRow label="Mul depth" cells={cells} getValue={(r) => r.metrics.symbolic.after.multiplicative_depth} lowerIsBetter />
                  <MetricRow label="Total operations" cells={cells} getValue={(r) => r.metrics.symbolic.after.total_operations} lowerIsBetter />
                  <MetricRow label="Expression depth" cells={cells} getValue={(r) => r.metrics.symbolic.after.expression_depth} lowerIsBetter />
                  <MetricRow label="Execution time (ms)" cells={cells} getValue={(r) => r.metrics.execution.after.execution_time_ms} lowerIsBetter digits={1} />
                  <MetricRow label="Noise budget" cells={cells} getValue={(r) => r.metrics.execution.after.remaining_noise_budget} />
                  <MetricRow label="Computation time" cells={cells} getValue={(r) => r.elapsed_seconds} lowerIsBetter formatAs="duration" />
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {cells.map((c) => (
                <Card key={c.key} className="flex flex-col gap-2 p-3">
                  <div className="flex items-center gap-2">
                    <div className={cn("size-2 rounded-full", c.accent.replace("text-", "bg-"))} />
                    <div className="font-medium">{c.name}</div>
                    <span className="ml-auto text-[9px] uppercase tracking-wider text-muted-foreground">
                      {c.kind}
                    </span>
                  </div>
                  {c.result ? (
                    <ExpressionDisplay
                      expression={c.result.expressions.optimized_expression}
                      label="Optimized expression"
                    />
                  ) : (
                    <div className="rounded-md border border-dashed bg-muted/20 p-4 text-center text-xs text-muted-foreground">
                      {c.kind === "baseline"
                        ? "Baseline data source not wired up yet"
                        : "No cached result for this method"}
                    </div>
                  )}
                </Card>
              ))}
            </div>
          </div>
        </ScrollArea>
      </div>
    </div>
  );
}

function MetricRow({
  label,
  cells,
  getValue,
  lowerIsBetter = false,
  digits = 0,
  formatAs,
}: {
  label: string;
  cells: MethodCell[];
  getValue: (r: BenchmarkResult) => number | null | undefined;
  lowerIsBetter?: boolean;
  digits?: number;
  formatAs?: "duration";
}) {
  const values = cells.map((c) => (c.result ? getValue(c.result) ?? null : null));
  const numeric = values.filter((v): v is number => typeof v === "number");
  const best = numeric.length > 0 ? (lowerIsBetter ? Math.min(...numeric) : Math.max(...numeric)) : null;

  return (
    <tr className="border-t">
      <td className="px-2 py-1.5 text-muted-foreground">{label}</td>
      {cells.map((c, i) => {
        const v = values[i];
        const isBest = best != null && v === best;
        const display =
          v == null
            ? "·"
            : formatAs === "duration"
              ? formatDuration(v)
              : formatNumber(v, digits);
        return (
          <td
            key={c.key}
            className={cn(
              "px-2 py-1.5 text-right font-mono tabular-nums",
              isBest && "bg-emerald-500/10 font-medium text-emerald-500",
            )}
          >
            {display}
          </td>
        );
      })}
    </tr>
  );
}

function LegendDot({ color, label }: { color: string; label: string }) {
  return (
    <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
      <div className={cn("size-2 rounded-full", color)} />
      <span>{label}</span>
    </div>
  );
}
