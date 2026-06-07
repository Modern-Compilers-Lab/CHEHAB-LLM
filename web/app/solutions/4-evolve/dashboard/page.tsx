"use client";

import { Suspense, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeftIcon, BarChart3Icon, SearchIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { MetricsCard } from "@/components/shared/metrics-card";
import { MethodToolbar, PillGroup } from "@/components/shared/method-toolbar";
import { ConvergenceChart } from "@/components/d3/convergence-chart";
import { EvolutionTree } from "@/components/d3/evolution-tree";
import { MapElitesGrid } from "@/components/d3/map-elites-grid";
import { PerformanceScatter } from "@/components/d3/performance-scatter";
import { ProgramSidebar, type ProgramNode } from "@/components/solutions/4-evolve/program-sidebar";
import {
  getAllResults,
  getEvolveCheckpoint,
  getEvolveCachedConfigs,
  type CheckpointData,
  type EvolveVersion,
  type EvolveConfig,
  type EvolveConfigInfo,
} from "@/lib/api";
import type { BenchmarkResult } from "@/lib/types";
import { formatDuration, formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

type SortKey =
  | "name"
  | "combined_score"
  | "mul_depth"
  | "total_ops"
  | "exec_ms"
  | "noise_budget"
  | "elapsed";

// Same naming used by the FHE-Evolve method toolbar. Keep these in sync if
// the source-of-truth list of v2 ablations grows.
const DASH_CONFIG_LABEL: Record<EvolveConfig, string> = {
  c3: "Reflection only",
  c4: "Reflection + stagnation",
  c5: "Reflection + breakthrough guidance",
  c45: "Reflection + stagnation + guidance",
  c6: "Reflection + skill memory",
  c7: "Full (all features)",
};

type HighlightMode = "none" | "top" | "first-gen" | "failed" | "unset" | "archive";

// Wrap the inner component in Suspense because ``useSearchParams`` opts the
// page into client-only rendering. Without this Next.js 15's static export
// pass throws when it tries to prerender at build time.
export default function DashboardPage() {
  return (
    <Suspense fallback={<div className="p-8 text-sm text-muted-foreground">Loading dashboard…</div>}>
      <DashboardInner />
    </Suspense>
  );
}

function DashboardInner() {
  // Read pre-selection from query params (e.g. when arriving from the
  // method page's "Expand to dashboard" link). Falls back to v2 / c3 / no
  // benchmark when the params are missing.
  const sp = useSearchParams();
  const initialVersion = (sp.get("version") === "v1" ? "v1" : "v2") as EvolveVersion;
  const validConfigs = ["c3", "c4", "c5", "c6", "c45", "c7"] as const;
  const initialConfig = (() => {
    const c = sp.get("config");
    return validConfigs.includes(c as (typeof validConfigs)[number])
      ? (c as EvolveConfig)
      : "c3";
  })();
  const initialBench = sp.get("bench");
  // ``single`` mode hides the benchmark sidebar (used by the per-benchmark
  // dashboard route at /dashboard/[benchmark]). It still uses the rest of
  // the dashboard machinery so we don't duplicate ~400 lines of charts.
  const singleMode = sp.get("single") === "1";

  const [version, setVersion] = useState<EvolveVersion>(initialVersion);
  const [config, setConfig] = useState<EvolveConfig>(initialConfig);
  const [availableConfigs, setAvailableConfigs] = useState<EvolveConfigInfo[]>([]);
  const [results, setResults] = useState<BenchmarkResult[]>([]);
  const [selected, setSelected] = useState<string | null>(initialBench);
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({
    key: "combined_score",
    dir: "desc",
  });
  const [checkpoint, setCheckpoint] = useState<CheckpointData | null>(null);
  const [metric, setMetric] = useState("combined_score");
  const [highlightMode, setHighlightMode] = useState<HighlightMode>("none");
  const [activeTab, setActiveTab] = useState<string>("graph");
  // Tabs that actually use highlightMode. Convergence + Summary ignore it,
  // so the Highlight selector is hidden there to avoid the impression of a
  // global filter when it doesn't apply.
  const HIGHLIGHT_TABS = new Set(["graph", "performance", "list", "archive"]);
  const [selectedProgramId, setSelectedProgramId] = useState<string | null>(null);
  const [nodeSearch, setNodeSearch] = useState("");
  const [nodeSort, setNodeSort] = useState<"id" | "score" | "generation" | "island">("score");
  const [error, setError] = useState<string | null>(null);

  // Fetch the v2 ablation config catalogue so the picker only shows
  // configs that actually have an aggregated JSON on disk.
  useEffect(() => {
    let cancelled = false;
    getEvolveCachedConfigs(version)
      .then((res) => {
        if (cancelled) return;
        setAvailableConfigs(res.configs);
      })
      .catch(() => {
        if (cancelled) return;
        setAvailableConfigs([]);
      });
    return () => {
      cancelled = true;
    };
  }, [version]);

  // Reset config to c3 whenever version flips (avoids landing on a config
  // that only exists for v2 while looking at v1).
  useEffect(() => {
    setConfig("c3");
  }, [version]);

  // Both v1 and v2 ship a rich aggregated results JSON; the backend serves
  // the right one based on (version, config). When the URL pre-selected a
  // benchmark we keep it instead of snapping to row 0.
  useEffect(() => {
    setError(null);
    setCheckpoint(null);
    setSelectedProgramId(null);
    const cfgArg = version === "v2" ? config : undefined;
    getAllResults("4-evolve", version, cfgArg)
      .then((r) => {
        setResults(r);
        setSelected((prev) => {
          if (prev && r.some((x) => x.benchmark_name === prev)) return prev;
          return r[0]?.benchmark_name ?? null;
        });
      })
      .catch((e) => setError(String(e)));
  }, [version, config]);

  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    setCheckpoint(null);
    setSelectedProgramId(null);
    const cfgArg = version === "v2" ? config : undefined;
    getEvolveCheckpoint(selected, version, cfgArg)
      .then((c) => {
        if (cancelled) return;
        setCheckpoint(c);
      })
      // 404s are expected during transient (selected, version, config) tuples
      // that don't actually exist together (e.g. mid-config-switch the prior
      // selection lingers for one render). Silently swallow.
      .catch(() => {
        if (cancelled) return;
        setCheckpoint(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selected, version, config]);

  const selectedResult = useMemo(
    () => results.find((r) => r.benchmark_name === selected) ?? null,
    [results, selected],
  );

  const filtered = useMemo(() => {
    const term = search.toLowerCase();
    const matched = results.filter((r) => r.benchmark_name.toLowerCase().includes(term));
    const dir = sort.dir === "asc" ? 1 : -1;
    return [...matched].sort((a, b) => {
      const va = getBenchmarkValue(a, sort.key);
      const vb = getBenchmarkValue(b, sort.key);
      if (va == null) return 1;
      if (vb == null) return -1;
      return va < vb ? -dir : va > vb ? dir : 0;
    });
  }, [results, search, sort]);

  // Metric options inferred from the nodes
  const metricOptions = useMemo(() => {
    const seen = new Set<string>();
    (checkpoint?.nodes ?? []).forEach((n) => {
      if (n.metrics) {
        Object.entries(n.metrics).forEach(([k, v]) => {
          if (typeof v === "number") seen.add(k);
        });
      }
    });
    const preferred = ["combined_score", "raw_weighted_cost", "raw_mul_depth", "raw_total_ops", "execution_time_ms", "remaining_noise_budget"];
    const sortedList = Array.from(seen).sort((a, b) => {
      const ia = preferred.indexOf(a);
      const ib = preferred.indexOf(b);
      if (ia >= 0 && ib >= 0) return ia - ib;
      if (ia >= 0) return -1;
      if (ib >= 0) return 1;
      return a.localeCompare(b);
    });
    return sortedList.length > 0 ? sortedList : ["combined_score"];
  }, [checkpoint]);

  // Highlight set based on current mode
  const highlightedIds = useMemo(() => {
    const nodes = checkpoint?.nodes ?? [];
    const set = new Set<string>();
    if (highlightMode === "none") return undefined;
    if (highlightMode === "archive") {
      (checkpoint?.archive ?? []).forEach((id) => set.add(id));
      return set;
    }
    if (highlightMode === "first-gen") {
      nodes.forEach((n) => {
        if (n.generation === 0) set.add(n.id);
      });
      return set;
    }
    if (highlightMode === "failed") {
      nodes.forEach((n) => {
        const correctness = n.metrics?.correctness;
        if (typeof correctness === "number" && correctness < 1) set.add(n.id);
      });
      return set;
    }
    if (highlightMode === "unset") {
      nodes.forEach((n) => {
        const v = n.metrics?.[metric];
        if (v == null || typeof v !== "number" || Number.isNaN(v)) set.add(n.id);
      });
      return set;
    }
    if (highlightMode === "top") {
      const scored = nodes
        .map((n) => ({ id: n.id, val: n.metrics?.[metric] }))
        .filter((n) => typeof n.val === "number") as Array<{ id: string; val: number }>;
      scored.sort((a, b) => b.val - a.val);
      scored.slice(0, Math.max(1, Math.ceil(scored.length * 0.1))).forEach((n) => set.add(n.id));
      return set;
    }
    return undefined;
  }, [highlightMode, metric, checkpoint]);

  const sortedNodes = useMemo(() => {
    const nodes = checkpoint?.nodes ?? [];
    const term = nodeSearch.toLowerCase();
    const filteredNodes = nodes.filter((n) => n.id.toLowerCase().includes(term));
    return [...filteredNodes].sort((a, b) => {
      switch (nodeSort) {
        case "id":
          return a.id.localeCompare(b.id);
        case "generation":
          return (b.generation ?? 0) - (a.generation ?? 0);
        case "island":
          return (a.island ?? 0) - (b.island ?? 0);
        case "score":
        default: {
          const va = typeof a.metrics?.[metric] === "number" ? (a.metrics[metric] as number) : -Infinity;
          const vb = typeof b.metrics?.[metric] === "number" ? (b.metrics[metric] as number) : -Infinity;
          return vb - va;
        }
      }
    });
  }, [checkpoint, nodeSearch, nodeSort, metric]);

  const selectedProgram = useMemo(
    () => (checkpoint?.nodes ?? []).find((n) => n.id === selectedProgramId) ?? null,
    [checkpoint, selectedProgramId],
  );

  const archiveSet = useMemo(() => new Set(checkpoint?.archive ?? []), [checkpoint]);

  const metricsRows = useMemo(() => {
    if (!selectedResult) return [];
    const s = selectedResult.metrics.symbolic;
    const e = selectedResult.metrics.execution;
    return [
      { label: "Mul depth", before: s.before.multiplicative_depth, after: s.after.multiplicative_depth, digits: 0 },
      { label: "Total ops", before: s.before.total_operations, after: s.after.total_operations, digits: 0 },
      { label: "Exec ms", before: e.before.execution_time_ms, after: e.after.execution_time_ms, digits: 1 },
      {
        label: "Noise",
        before: e.before.remaining_noise_budget,
        after: e.after.remaining_noise_budget,
        lowerIsBetter: false,
        digits: 0,
      },
    ];
  }, [selectedResult]);

  const { nodeMetricMin, nodeMetricMax } = useMemo(() => {
    const vals: number[] = [];
    (checkpoint?.nodes ?? []).forEach((n) => {
      const v = n.metrics?.[metric];
      if (typeof v === "number" && !Number.isNaN(v)) vals.push(v);
    });
    if (vals.length === 0) return { nodeMetricMin: 0, nodeMetricMax: 1 };
    return { nodeMetricMin: Math.min(...vals), nodeMetricMax: Math.max(...vals) };
  }, [checkpoint, metric]);

  return (
    <div className="flex flex-col">
      <MethodToolbar
        left={
          <>
            {/* The Back link round-trips bench/version/config so the method
                page reopens with the same selection still loaded. */}
            <Link
              href={(() => {
                const params = new URLSearchParams();
                if (selected) params.set("bench", selected);
                params.set("version", version);
                if (version === "v2") params.set("config", config);
                return `/solutions/4-evolve?${params.toString()}`;
              })()}
            >
              <Button variant="ghost" size="sm" className="-ml-2 h-7 gap-1 px-2 text-xs text-muted-foreground hover:text-foreground">
                <ArrowLeftIcon className="size-3.5" />
                Back
              </Button>
            </Link>
            <Separator orientation="vertical" className="h-5" />
            <BarChart3Icon className="size-4 text-primary" />
            {singleMode && selectedResult ? (
              // Per-benchmark dashboard: surface the benchmark name + status
              // line directly in the toolbar so there's no second sub-row.
              <>
                <span className="font-mono text-sm font-semibold">
                  {selectedResult.benchmark_name}
                </span>
                <span className="text-[11px] text-muted-foreground">
                  {selectedResult.status} ·{" "}
                  {formatDuration(selectedResult.elapsed_seconds)} ·{" "}
                  {selectedResult.evolution_summary?.total_programs ?? "?"}{" "}
                  programs ·{" "}
                  {selectedResult.evolution_summary?.num_islands ?? "?"} islands
                </span>
                <span className="ml-2 inline-flex items-center gap-2 rounded-md border bg-background px-2.5 py-1 text-[11px] text-muted-foreground">
                  <span className="font-mono">{version === "v1" ? "Scalar" : "MOQD"}</span>
                  {version === "v2" && (
                    <>
                      <span className="text-muted-foreground/40">·</span>
                      <span>{DASH_CONFIG_LABEL[config] ?? config}</span>
                    </>
                  )}
                </span>
              </>
            ) : singleMode ? (
              // singleMode but selectedResult still loading.
              <>
                <span className="text-sm font-semibold tracking-tight">
                  Run dashboard
                </span>
                <span className="ml-2 inline-flex items-center gap-2 rounded-md border bg-background px-2.5 py-1 text-[11px] text-muted-foreground">
                  <span className="font-mono">{version === "v1" ? "Scalar" : "MOQD"}</span>
                  {version === "v2" && (
                    <>
                      <span className="text-muted-foreground/40">·</span>
                      <span>{DASH_CONFIG_LABEL[config] ?? config}</span>
                    </>
                  )}
                </span>
              </>
            ) : (
              <>
                <span className="text-sm font-semibold tracking-tight">
                  FHE-Evolve Dashboard
                </span>
                <PillGroup<EvolveVersion>
                  value={version}
                  onChange={setVersion}
                  options={[
                    { value: "v1", label: "Scalar" },
                    { value: "v2", label: "MOQD" },
                  ]}
                />
                {version === "v2" ? (
                  <Select
                    value={config}
                    onValueChange={(v) => v && setConfig(v as EvolveConfig)}
                    disabled={availableConfigs.length === 0}
                  >
                    <SelectTrigger className="h-8 w-56 text-xs">
                      <SelectValue placeholder="Config">
                        {DASH_CONFIG_LABEL[config]}
                      </SelectValue>
                    </SelectTrigger>
                    <SelectContent>
                      {availableConfigs.map((c) => (
                        <SelectItem key={c.label} value={c.label}>
                          {DASH_CONFIG_LABEL[c.label] ?? c.label}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                ) : (
                  <Select value="reflection" disabled>
                    <SelectTrigger className="h-8 w-56 text-xs">
                      <SelectValue>Reflection only</SelectValue>
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="reflection">Reflection only</SelectItem>
                    </SelectContent>
                  </Select>
                )}
              </>
            )}
          </>
        }
      />

      {error && (
        <div className="mx-auto max-w-7xl px-4 py-4 text-sm text-rose-500">
          Failed to load results: {error}. Is the backend running on {process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000"}?
        </div>
      )}

      <div
        className={cn(
          "mx-auto grid w-full max-w-[1600px] grid-cols-1 gap-0",
          !singleMode && "lg:grid-cols-[minmax(0,280px)_minmax(0,1fr)]",
        )}
      >
        {!singleMode && (
          <ScrollArea className="h-[calc(100vh-7rem)] border-r">
            <div className="p-2">
              <div className="mb-2 grid grid-cols-[1fr_auto_auto] items-center gap-2 px-2 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                <SortBtn curr={sort} set={setSort} keyName="name" label="Name" />
                <SortBtn curr={sort} set={setSort} keyName="combined_score" label="Score" />
                <SortBtn curr={sort} set={setSort} keyName="exec_ms" label="ms" />
              </div>
              <div className="flex flex-col gap-0.5">
                {filtered.map((r) => {
                  const score = r.fhe_evolve_metrics?.combined_score as number | undefined;
                  const execMs = r.metrics.execution.after.execution_time_ms;
                  return (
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
                        {formatNumber(score, 1)}
                      </span>
                      <span className="font-mono text-muted-foreground tabular-nums">
                        {formatNumber(execMs, 0)}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </ScrollArea>
        )}

        <div className="flex h-[calc(100vh-7rem)] flex-col overflow-hidden">
          {selectedResult ? (
            <>
              {/* In singleMode the bench name + status are in the toolbar
                  already, so we hide the left half here. The Metric +
                  Highlight selectors stay because they affect multiple tabs. */}
              {!singleMode && (
                <div className="flex flex-wrap items-center gap-3 border-b bg-muted/30 px-4 py-2">
                  <div className="min-w-0">
                    <div className="font-mono text-sm">{selectedResult.benchmark_name}</div>
                    <div className="text-[11px] text-muted-foreground">
                      {selectedResult.status} · {formatDuration(selectedResult.elapsed_seconds)} ·{" "}
                      {selectedResult.evolution_summary?.total_programs ?? "?"} programs ·{" "}
                      {selectedResult.evolution_summary?.num_islands ?? "?"} islands
                    </div>
                  </div>
                </div>
              )}

              <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,320px)]">
                <Tabs
                  defaultValue="graph"
                  value={activeTab}
                  onValueChange={setActiveTab}
                  className="flex min-h-0 flex-col"
                >
                  <div className="flex flex-wrap items-center gap-3 border-b px-4 pt-2 pb-2">
                    <TabsList>
                      <TabsTrigger value="graph">Branching</TabsTrigger>
                      <TabsTrigger value="performance">Performance</TabsTrigger>
                      <TabsTrigger value="list">List</TabsTrigger>
                      <TabsTrigger value="archive">MAP-Elites</TabsTrigger>
                      <TabsTrigger value="convergence">Convergence</TabsTrigger>
                      <TabsTrigger value="summary">Summary</TabsTrigger>
                    </TabsList>
                    <div className="ml-auto flex items-center gap-3">
                      <ControlGroup label="Metric">
                        <Select value={metric} onValueChange={(v) => v && setMetric(v)}>
                          <SelectTrigger className="h-7 w-44 text-xs">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            {metricOptions.map((m) => (
                              <SelectItem key={m} value={m} className="text-xs">
                                {m}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      </ControlGroup>
                      {HIGHLIGHT_TABS.has(activeTab) && (
                        <ControlGroup label="Highlight">
                          <Select
                            value={highlightMode}
                            onValueChange={(v) => v && setHighlightMode(v as HighlightMode)}
                          >
                            <SelectTrigger className="h-7 w-40 text-xs">
                              <SelectValue />
                            </SelectTrigger>
                            <SelectContent>
                              <SelectItem value="none" className="text-xs">None</SelectItem>
                              <SelectItem value="top" className="text-xs">Top 10% by metric</SelectItem>
                              <SelectItem value="first-gen" className="text-xs">First generation</SelectItem>
                              <SelectItem value="failed" className="text-xs">Failed (correctness)</SelectItem>
                              <SelectItem value="unset" className="text-xs">Metric unset</SelectItem>
                              <SelectItem value="archive" className="text-xs">MAP-Elites archive</SelectItem>
                            </SelectContent>
                          </Select>
                        </ControlGroup>
                      )}
                    </div>
                  </div>

                  <TabsContent value="graph" className="min-h-0 flex-1 overflow-hidden p-3">
                    <Card className="h-full p-2">
                      <EvolutionTree
                        nodes={(checkpoint?.nodes ?? []) as never}
                        edges={checkpoint?.edges ?? []}
                        metric={metric}
                        selectedId={selectedProgramId}
                        onSelect={setSelectedProgramId}
                      />
                    </Card>
                  </TabsContent>

                  <TabsContent value="performance" className="min-h-0 flex-1 overflow-hidden p-3">
                    <Card className="h-full p-2">
                      <PerformanceScatter
                        nodes={checkpoint?.nodes ?? []}
                        metric={metric}
                        highlightedIds={highlightedIds}
                        selectedId={selectedProgramId}
                        onSelect={setSelectedProgramId}
                      />
                    </Card>
                  </TabsContent>

                  <TabsContent value="list" className="min-h-0 flex-1 overflow-hidden p-3">
                    <Card className="flex h-full flex-col overflow-hidden p-2">
                      <div className="flex items-center gap-2 border-b pb-2">
                        <div className="relative flex-1">
                          <SearchIcon className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
                          <Input
                            placeholder="Search node id"
                            value={nodeSearch}
                            onChange={(e) => setNodeSearch(e.target.value)}
                            className="h-7 pl-8 text-xs"
                          />
                        </div>
                        <Select value={nodeSort} onValueChange={(v) => v && setNodeSort(v as typeof nodeSort)}>
                          <SelectTrigger className="h-7 w-32 text-xs">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="score" className="text-xs">Sort by score</SelectItem>
                            <SelectItem value="id" className="text-xs">Sort by id</SelectItem>
                            <SelectItem value="generation" className="text-xs">Sort by gen</SelectItem>
                            <SelectItem value="island" className="text-xs">Sort by island</SelectItem>
                          </SelectContent>
                        </Select>
                      </div>
                      <div className="flex items-center justify-between border-b px-1 py-1 text-[10px] uppercase tracking-wider text-muted-foreground">
                        <span>{sortedNodes.length} programs</span>
                        <span>
                          range: {formatNumber(nodeMetricMin, 2)} to {formatNumber(nodeMetricMax, 2)}
                        </span>
                      </div>
                      <ScrollArea className="flex-1">
                        <div className="flex flex-col gap-0.5 p-1">
                          {sortedNodes.map((n, i) => {
                            const val = n.metrics?.[metric];
                            const valNum = typeof val === "number" ? val : null;
                            const pct =
                              valNum != null && nodeMetricMax > nodeMetricMin
                                ? ((valNum - nodeMetricMin) / (nodeMetricMax - nodeMetricMin)) * 100
                                : 0;
                            const isHi = highlightedIds?.has(n.id);
                            return (
                              <button
                                key={n.id}
                                onClick={() => setSelectedProgramId(n.id)}
                                className={cn(
                                  "flex flex-col gap-1 rounded border bg-transparent px-2 py-1.5 text-left text-xs transition-colors hover:bg-muted/40",
                                  selectedProgramId === n.id && "border-primary bg-primary/5",
                                  isHi && "ring-1 ring-primary/40",
                                )}
                              >
                                <div className="flex items-center gap-2">
                                  <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                                    #{i + 1}
                                  </span>
                                  <span className="font-mono">{n.id.slice(0, 10)}</span>
                                  {archiveSet.has(n.id) && (
                                    <span className="text-amber-500" title="In archive">
                                      ★
                                    </span>
                                  )}
                                  <span className="ml-auto font-mono text-muted-foreground tabular-nums">
                                    gen {n.generation ?? "?"} · i{n.island ?? "?"}
                                  </span>
                                </div>
                                <div className="flex items-center gap-2">
                                  <div className="h-1 flex-1 rounded-full bg-muted">
                                    <div
                                      className="h-full rounded-full bg-primary/70"
                                      style={{ width: `${pct}%` }}
                                    />
                                  </div>
                                  <span className="w-14 text-right font-mono tabular-nums">
                                    {valNum != null ? formatNumber(valNum, 2) : "·"}
                                  </span>
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </ScrollArea>
                    </Card>
                  </TabsContent>

                  <TabsContent value="archive" className="min-h-0 flex-1 overflow-hidden p-3">
                    <Card className="h-full p-2">
                      <MapElitesGrid
                        nodes={(checkpoint?.nodes ?? []) as never}
                        metric={metric}
                      />
                    </Card>
                  </TabsContent>

                  <TabsContent value="convergence" className="min-h-0 flex-1 overflow-auto p-3">
                    <div className="grid grid-cols-1 gap-3">
                      <Card className="p-3">
                        <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                          Best score over time
                        </div>
                        <ConvergenceChart
                          data={selectedResult.trace_summary?.convergence_curve ?? []}
                          bestAt={selectedResult.evolution_summary?.best_iteration}
                        />
                      </Card>
                      {selectedResult.trace_summary?.model_usage_counts && (
                        <Card className="p-3">
                          <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                            Model usage
                          </div>
                          <div className="flex flex-col gap-2">
                            {Object.entries(selectedResult.trace_summary.model_usage_counts).map(
                              ([model, count]) => (
                                <div key={model} className="flex items-center gap-2 text-xs">
                                  <span className="flex-1 truncate font-mono">{model}</span>
                                  <span className="font-mono tabular-nums text-muted-foreground">{count}</span>
                                </div>
                              ),
                            )}
                          </div>
                        </Card>
                      )}
                    </div>
                  </TabsContent>

                  <TabsContent value="summary" className="min-h-0 flex-1 overflow-auto p-3">
                    <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
                      <ExpressionDisplay
                        expression={selectedResult.expressions.actual_expression}
                        label="Original"
                      />
                      <ExpressionDisplay
                        expression={selectedResult.expressions.optimized_expression}
                        label="Optimized"
                      />
                      <MetricsCard title="Before / after" rows={metricsRows} />
                      {selectedResult.trace_summary && (
                        <Card className="p-3">
                          <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
                            Trace summary
                          </div>
                          <div className="grid grid-cols-2 gap-2 text-xs">
                            <Stat label="Total entries" value={selectedResult.trace_summary.total_trace_entries} />
                            <Stat label="Successful mutations" value={selectedResult.trace_summary.successful_mutations} />
                            <Stat
                              label="Success rate"
                              value={`${(selectedResult.trace_summary.success_rate * 100).toFixed(0)}%`}
                            />
                            <Stat
                              label="Mean iter time"
                              value={`${selectedResult.trace_summary.mean_iteration_time_s.toFixed(1)}s`}
                            />
                            <Stat
                              label="Best iteration"
                              value={selectedResult.trace_summary.first_hit_best_iteration}
                            />
                            <Stat
                              label="Wall-clock to best"
                              value={`${(selectedResult.trace_summary.first_hit_best_wall_clock_s / 60).toFixed(1)}m`}
                            />
                          </div>
                        </Card>
                      )}
                    </div>
                  </TabsContent>
                </Tabs>

                <div className="hidden border-l bg-card/30 p-3 lg:block">
                  <ProgramSidebar
                    program={selectedProgram}
                    nodes={checkpoint?.nodes ?? []}
                    isInArchive={selectedProgramId ? archiveSet.has(selectedProgramId) : false}
                    onSelect={setSelectedProgramId}
                    onClose={() => setSelectedProgramId(null)}
                  />
                </div>
              </div>
            </>
          ) : selected ? (
            <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
              Loading {selected}…
            </div>
          ) : (
            <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
              {singleMode ? "Loading run…" : "Select a benchmark to see details."}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function ControlGroup({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">{label}</span>
      {children}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string | number | undefined }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-muted-foreground">{label}</div>
      <div className="font-mono font-medium tabular-nums">{value ?? "·"}</div>
    </div>
  );
}

function getBenchmarkValue(r: BenchmarkResult, key: SortKey): number | string | null {
  switch (key) {
    case "name":
      return r.benchmark_name;
    case "combined_score":
      return (r.fhe_evolve_metrics?.combined_score as number | undefined) ?? null;
    case "mul_depth":
      return r.metrics.symbolic.after.multiplicative_depth ?? null;
    case "total_ops":
      return r.metrics.symbolic.after.total_operations ?? null;
    case "exec_ms":
      return r.metrics.execution.after.execution_time_ms ?? null;
    case "noise_budget":
      return r.metrics.execution.after.remaining_noise_budget ?? null;
    case "elapsed":
      return r.elapsed_seconds ?? null;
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
      className={cn("text-right transition-colors hover:text-foreground", active && "text-foreground")}
      onClick={() => set({ key: keyName, dir: active && curr.dir === "desc" ? "asc" : "desc" })}
    >
      {label} {active ? (curr.dir === "desc" ? "↓" : "↑") : ""}
    </button>
  );
}
