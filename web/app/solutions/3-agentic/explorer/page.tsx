"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowLeftIcon, ListFilterIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { ScrollArea } from "@/components/ui/scroll-area";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { MetricsCard } from "@/components/shared/metrics-card";
import { ThinkBlock } from "@/components/shared/think-block";
import { CostBreakdownPanel } from "@/components/solutions/3-agentic/cost-breakdown-panel";
import { getAllResults } from "@/lib/api";
import type { BenchmarkResult } from "@/lib/types";
import { formatDuration, formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

type SortKey = "name" | "exec_ms" | "mul_depth" | "total_ops" | "noise";

export default function AgenticExplorerPage() {
  const [results, setResults] = useState<BenchmarkResult[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({ key: "exec_ms", dir: "asc" });
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getAllResults("3-agentic")
      .then((r) => {
        setResults(r);
        if (r.length > 0) setSelected(r[0].benchmark_name);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const filtered = useMemo(() => {
    const term = search.toLowerCase();
    const matched = results.filter((r) => r.benchmark_name.toLowerCase().includes(term));
    const dir = sort.dir === "asc" ? 1 : -1;
    return [...matched].sort((a, b) => {
      const va = getValue(a, sort.key);
      const vb = getValue(b, sort.key);
      if (va == null) return 1;
      if (vb == null) return -1;
      return va < vb ? -dir : va > vb ? dir : 0;
    });
  }, [results, search, sort]);

  const selectedResult = results.find((r) => r.benchmark_name === selected) ?? null;

  const rows = useMemo(() => {
    if (!selectedResult) return [];
    const s = selectedResult.metrics.symbolic;
    const e = selectedResult.metrics.execution;
    return [
      { label: "Mul depth", before: s.before.multiplicative_depth, after: s.after.multiplicative_depth, digits: 0 },
      { label: "Expr depth", before: s.before.expression_depth, after: s.after.expression_depth, digits: 0 },
      { label: "Total ops", before: s.before.total_operations, after: s.after.total_operations, digits: 0 },
      {
        label: "Execution time",
        before: e.before.execution_time_ms,
        after: e.after.execution_time_ms,
        digits: 1,
        unit: "ms",
      },
      {
        label: "Noise budget",
        before: e.before.remaining_noise_budget,
        after: e.after.remaining_noise_budget,
        lowerIsBetter: false,
        digits: 0,
      },
    ];
  }, [selectedResult]);

  return (
    <div className="flex flex-col">
      <div className="border-b bg-card/50">
        <div className="mx-auto flex max-w-7xl items-center gap-3 px-4 py-3">
          <Link href="/solutions/3-agentic">
            <Button variant="ghost" size="sm" className="gap-1 -ml-2">
              <ArrowLeftIcon className="size-3.5" />
              Back
            </Button>
          </Link>
          <Separator orientation="vertical" className="h-6" />
          <ListFilterIcon className="size-5 text-primary" />
          <h1 className="text-lg font-semibold">FHE-Agentic Explorer</h1>
          <span className="hidden text-sm text-muted-foreground md:inline">{results.length} benchmarks</span>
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

      {error && <div className="mx-auto max-w-7xl px-4 py-4 text-sm text-rose-500">{error}</div>}

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,360px)_minmax(0,1fr)]">
        <ScrollArea className="h-[calc(100vh-8rem)] border-r">
          <div className="p-2">
            <div className="mb-2 grid grid-cols-[1fr_auto_auto] items-center gap-2 px-2 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
              <SortBtn curr={sort} set={setSort} keyName="name" label="Name" />
              <SortBtn curr={sort} set={setSort} keyName="exec_ms" label="ms" />
              <SortBtn curr={sort} set={setSort} keyName="mul_depth" label="depth" />
            </div>
            <div className="flex flex-col gap-0.5">
              {filtered.map((r) => (
                <button
                  key={r.benchmark_name}
                  onClick={() => setSelected(r.benchmark_name)}
                  className={cn(
                    "grid grid-cols-[1fr_auto_auto] items-center gap-2 rounded-md border bg-transparent px-2 py-1.5 text-left text-xs transition-colors hover:bg-muted/50",
                    selected === r.benchmark_name && "border-primary bg-primary/5",
                  )}
                >
                  <span className="truncate font-mono">{r.benchmark_name}</span>
                  <span className="font-mono text-muted-foreground tabular-nums">
                    {formatNumber(r.metrics.execution.after.execution_time_ms, 0)}
                  </span>
                  <span className="font-mono text-muted-foreground tabular-nums">
                    {formatNumber(r.metrics.symbolic.after.multiplicative_depth, 0)}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </ScrollArea>

        <ScrollArea className="h-[calc(100vh-8rem)]">
          {selectedResult ? (
            <div className="grid grid-cols-1 gap-3 p-4 md:grid-cols-2">
              <Card className="col-span-full p-3">
                <div className="mb-1 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                  {selectedResult.benchmark_name}
                </div>
                <div className="text-sm text-muted-foreground">
                  Status: {selectedResult.status} · Wall-clock {formatDuration(selectedResult.elapsed_seconds)}
                </div>
              </Card>
              <ExpressionDisplay expression={selectedResult.expressions.actual_expression} label="Original" />
              <ExpressionDisplay expression={selectedResult.expressions.optimized_expression} label="Optimized" />
              {selectedResult.think && (
                <div className="col-span-full">
                  <ThinkBlock content={selectedResult.think} defaultOpen title="LLM reasoning" />
                </div>
              )}
              <MetricsCard rows={rows} />
              <CostBreakdownPanel
                operationCounts={selectedResult.metrics.symbolic.after.operation_counts as Record<string, number> | undefined}
              />
            </div>
          ) : (
            <div className="flex h-full items-center justify-center p-4 text-sm text-muted-foreground">
              Select a benchmark to see details.
            </div>
          )}
        </ScrollArea>
      </div>
    </div>
  );
}

function getValue(r: BenchmarkResult, key: SortKey): number | string | null {
  switch (key) {
    case "name":
      return r.benchmark_name;
    case "exec_ms":
      return r.metrics.execution.after.execution_time_ms ?? null;
    case "mul_depth":
      return r.metrics.symbolic.after.multiplicative_depth ?? null;
    case "total_ops":
      return r.metrics.symbolic.after.total_operations ?? null;
    case "noise":
      return r.metrics.execution.after.remaining_noise_budget ?? null;
  }
}

function SortBtn({
  curr,
  set,
  keyName,
  label,
}: {
  curr: { key: SortKey; dir: "asc" | "desc" };
  set: (s: { key: SortKey; dir: "asc" | "desc" }) => void;
  keyName: SortKey;
  label: string;
}) {
  const active = curr.key === keyName;
  return (
    <button
      className={cn("text-right hover:text-foreground", active && "text-foreground")}
      onClick={() => set({ key: keyName, dir: active && curr.dir === "desc" ? "asc" : "desc" })}
    >
      {label} {active ? (curr.dir === "desc" ? "↓" : "↑") : ""}
    </button>
  );
}
