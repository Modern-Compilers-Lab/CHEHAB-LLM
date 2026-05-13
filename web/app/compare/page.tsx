"use client";

import { useEffect, useMemo, useState } from "react";
import { Card } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { API_BASE, getAllResults } from "@/lib/api";
import type { BenchmarkResult } from "@/lib/types";
import { formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

interface CompareVariantRow {
  variant_id: string;
  method_id:
    | "baseline-egraph"
    | "baseline-rl"
    | "2-grpo"
    | "3-agentic"
    | "4-evolve";
  method_label: string;
  variant_label?: string | null;
  exec_ms: number | null;
  compile_s: number | null;
  mul_depth: number | null;
  noise_budget: number | null;
  status: string | null;
  timed_out?: boolean;
  // Extended metrics (added so the Compare table can surface every column
  // we have for each method). Optional because legacy CSV rows didn't have
  // these fields broken out.
  depth?: number | null;
  ops_add?: number | null;
  ops_sub?: number | null;
  ops_multiply_plain?: number | null;
  ops_rotate?: number | null;
  ops_negate?: number | null;
  ops_multiply?: number | null;
  total_ops?: number | null;
  compile_samples?: number | null;
  execution_samples?: number | null;
  noise_samples?: number | null;
  error?: string | null;
}

interface CompareBenchmark {
  name: string;
  bench_name: string | null;
  slot_count: number | null;
  variants: CompareVariantRow[];
  /** Pre-baked optimized expressions for the baseline columns (egraph, RL).
   *  Sourced from results/optimized_expressions_RL_egraph.json by the
   *  backend so the cards aren't stuck on the "not cached" placeholder. */
  egraph_expression?: string | null;
  rl_expression?: string | null;
}

interface GrpoCompareEntry {
  name: string;
  best_variant_id?: string;
  best_variant_label?: string;
  initial_cost: number | null;
  final_cost: number | null;
  cost_delta: number | null;
  steps_taken: number | null;
  stopped_reason: string | null;
  initial_expr: string | null;
  final_expr: string | null;
}

const COLUMNS: Array<{
  method_id: CompareVariantRow["method_id"];
  label: string;
}> = [
  { method_id: "baseline-egraph", label: "egraph" },
  { method_id: "baseline-rl", label: "RL" },
  { method_id: "2-grpo", label: "GRPO" },
  { method_id: "3-agentic", label: "FHE-Agentic" },
  { method_id: "4-evolve", label: "FHE-Evolve" },
];

interface ColumnPayload {
  /** Best variant for this method on this benchmark (or null if no data). */
  winner: CompareVariantRow | null;
  /** Optimized expression to render, when available. */
  optimizedExpression: string | null;
  /** Custom note (e.g. proxy-cost units for GRPO). */
  note?: string;
}

export default function ComparePage() {
  const [benchmarks, setBenchmarks] = useState<CompareBenchmark[]>([]);
  const [evolveResults, setEvolveResults] = useState<BenchmarkResult[]>([]);
  const [grpoEntries, setGrpoEntries] = useState<GrpoCompareEntry[]>([]);
  const [agenticDetails, setAgenticDetails] = useState<Map<string, BenchmarkResult>>(new Map());
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`${API_BASE}/api/compare/all`, { cache: "no-store" })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<{ benchmarks: CompareBenchmark[] }>;
      })
      .then((j) => {
        if (cancelled) return;
        setBenchmarks(j.benchmarks);
        if (j.benchmarks.length > 0 && !selected) {
          setSelected(j.benchmarks[0].name);
        }
      })
      .catch((e: unknown) => {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
      });
    fetch(`${API_BASE}/api/compare/grpo`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((j: { benchmarks: GrpoCompareEntry[] }) => {
        if (cancelled) return;
        setGrpoEntries(j.benchmarks ?? []);
      })
      .catch(() => {
        /* GRPO data is optional; degrade gracefully. */
      });
    getAllResults("4-evolve")
      .then((rows) => {
        if (cancelled) return;
        setEvolveResults(rows);
      })
      .catch(() => {
        if (cancelled) return;
        setEvolveResults([]);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const evolveByBench = useMemo(() => {
    const map = new Map<string, BenchmarkResult>();
    for (const r of evolveResults) if (r.benchmark_name) map.set(r.benchmark_name, r);
    return map;
  }, [evolveResults]);

  const grpoByBench = useMemo(() => {
    const map = new Map<string, GrpoCompareEntry>();
    for (const g of grpoEntries) map.set(g.name, g);
    return map;
  }, [grpoEntries]);

  // For the agentic detail card we want the optimized expression of the
  // winning variant. The compare CSV doesn't include expressions, so we
  // fetch the per-benchmark agent.json on demand for the selected
  // benchmark + winning variant id.
  useEffect(() => {
    if (!selected) return;
    const bench = benchmarks.find((b) => b.name === selected);
    if (!bench) return;
    // Pick the agentic winner for this benchmark to fetch its expression.
    const agenticVariants = bench.variants.filter((v) => v.method_id === "3-agentic");
    const winner = pickFastest(agenticVariants);
    if (!winner) return;
    const variantId = mapCsvVariantToBackend(winner.variant_id);
    if (!variantId) return;
    if (agenticDetails.has(`${selected}/${variantId}`)) return;
    let cancelled = false;
    fetch(
      `${API_BASE}/api/results/3-agentic/${encodeURIComponent(selected)}?agentic_variant=${variantId}`,
      { cache: "no-store" },
    )
      .then((r) => (r.ok ? r.json() : null))
      .then((data: BenchmarkResult | null) => {
        if (cancelled || !data) return;
        setAgenticDetails((prev) => {
          const next = new Map(prev);
          next.set(`${selected}/${variantId}`, data);
          return next;
        });
      })
      .catch(() => {
        /* swallow; the card just shows no expression */
      });
    return () => {
      cancelled = true;
    };
  }, [selected, benchmarks, agenticDetails]);

  const selectedBench = useMemo(
    () => benchmarks.find((b) => b.name === selected) ?? null,
    [benchmarks, selected],
  );

  // Build per-method payload (winner + optimized expression) for the active
  // benchmark. Expression strings come from per-method endpoints.
  const columns = useMemo<Map<string, ColumnPayload>>(() => {
    const out = new Map<string, ColumnPayload>();
    if (!selectedBench) return out;
    const byMethod = new Map<CompareVariantRow["method_id"], CompareVariantRow[]>();
    for (const v of selectedBench.variants) {
      const arr = byMethod.get(v.method_id) ?? [];
      arr.push(v);
      byMethod.set(v.method_id, arr);
    }
    // Egraph + RL: single row each. The backend now ships pre-baked
    // optimized expressions for these baselines via egraph_expression /
    // rl_expression on the benchmark payload.
    for (const id of ["baseline-egraph", "baseline-rl"] as const) {
      const winner = pickFastest(byMethod.get(id) ?? []);
      const expr =
        id === "baseline-egraph"
          ? selectedBench.egraph_expression ?? null
          : selectedBench.rl_expression ?? null;
      out.set(id, { winner, optimizedExpression: expr });
    }
    // FHE-Agentic: pick fastest variant from the CSV. The CSV doesn't ship
    // multiplicative_depth for agentic rows but the per-benchmark
    // agent.json does, so we override that one field from the lazily
    // fetched detail.
    const agenticWinner = pickFastest(byMethod.get("3-agentic") ?? []);
    let agenticExpr: string | null = null;
    let agenticWinnerWithMul: CompareVariantRow | null = agenticWinner;
    if (agenticWinner) {
      const variantId = mapCsvVariantToBackend(agenticWinner.variant_id);
      const detail = variantId ? agenticDetails.get(`${selectedBench.name}/${variantId}`) : null;
      agenticExpr = detail?.expressions?.optimized_expression ?? null;
      const symAfter = detail?.metrics?.symbolic?.after as
        | { multiplicative_depth?: number; expression_depth?: number }
        | undefined;
      const detailMulDepth = symAfter?.multiplicative_depth ?? null;
      const detailExprDepth = symAfter?.expression_depth ?? null;
      agenticWinnerWithMul = {
        ...agenticWinner,
        ...(detailMulDepth != null && agenticWinner.mul_depth == null
          ? { mul_depth: detailMulDepth }
          : {}),
        ...(detailExprDepth != null && agenticWinner.depth == null
          ? { depth: detailExprDepth }
          : {}),
      };
    }
    out.set("3-agentic", { winner: agenticWinnerWithMul, optimizedExpression: agenticExpr });
    // FHE-Evolve: prefer the CSV row (has compile_s + variant_label etc.)
    // and fall back to the cached aggregated result for the optimized
    // expression. Picking fastest also lets v2 ablations win over v1.
    // The CSV's "Multplicative Depth" column is N/A for every fhe_evolve
    // row, so we merge mul_depth from the aggregated result JSON.
    const evolveResult = evolveByBench.get(selectedBench.name);
    const evolveCsvWinner = pickFastest(byMethod.get("4-evolve") ?? []);
    const evolveSymAfter = evolveResult?.metrics?.symbolic?.after as
      | { multiplicative_depth?: number; expression_depth?: number }
      | undefined;
    const evolveMulDepth = evolveSymAfter?.multiplicative_depth ?? null;
    const evolveExprDepth = evolveSymAfter?.expression_depth ?? null;
    const evolveWinnerBase: CompareVariantRow | null =
      evolveCsvWinner ??
      (evolveResult
        ? {
            variant_id: "fhe-evolve-v1",
            method_id: "4-evolve",
            method_label: "FHE-Evolve",
            variant_label: "V1 ensemble",
            exec_ms: evolveResult.metrics?.execution?.after?.execution_time_ms ?? null,
            compile_s: null,
            mul_depth: null,
            noise_budget: evolveResult.metrics?.execution?.after?.remaining_noise_budget ?? null,
            status: evolveResult.status ?? null,
          }
        : null);
    const evolveWinner =
      evolveWinnerBase
        ? {
            ...evolveWinnerBase,
            ...(evolveWinnerBase.mul_depth == null && evolveMulDepth != null
              ? { mul_depth: evolveMulDepth }
              : {}),
            ...(evolveWinnerBase.depth == null && evolveExprDepth != null
              ? { depth: evolveExprDepth }
              : {}),
          }
        : null;
    out.set("4-evolve", {
      winner: evolveWinner,
      optimizedExpression: evolveResult?.expressions?.optimized_expression ?? null,
    });
    // GRPO: the new full_comparison CSV ships real HE-exec rows for the
    // three GRPO variants (grpo_v1_cod_stable / grpo_v1_nocod /
    // grpo_v2_cod_structural), so we can pick the fastest variant just
    // like the other methods. Fall back to the cost-only opt_loop_multi
    // entry if the CSV row is missing.
    const grpoEntry = grpoByBench.get(selectedBench.name);
    const grpoCsvWinner = pickFastest(byMethod.get("2-grpo") ?? []);
    const grpoWinner: CompareVariantRow | null =
      grpoCsvWinner ??
      (grpoEntry
        ? {
            variant_id: grpoEntry.best_variant_id ?? "grpo-best",
            method_id: "2-grpo",
            method_label: "GRPO",
            variant_label: grpoEntry.best_variant_label ?? "best",
            exec_ms: null,
            compile_s: null,
            mul_depth: null,
            noise_budget: null,
            status: grpoEntry.stopped_reason,
          }
        : null);
    const grpoNote = grpoEntry
      ? `cost ${formatNumber(grpoEntry.initial_cost ?? 0, 1)} → ${formatNumber(grpoEntry.final_cost ?? 0, 1)} · ${grpoEntry.steps_taken ?? "?"} steps`
      : undefined;
    // GRPO mul_depth + depth: neither the CSV nor opt_loop_multi.json carries
    // them — compute from the optimized expression directly.
    const grpoExpr = grpoEntry?.final_expr ?? null;
    const grpoMulDepth = grpoExpr ? mulDepthFromSexpr(grpoExpr) : null;
    const grpoExprDepth = grpoExpr ? exprDepthFromSexpr(grpoExpr) : null;
    const grpoWinnerWithMul =
      grpoWinner
        ? {
            ...grpoWinner,
            ...(grpoWinner.mul_depth == null && grpoMulDepth != null
              ? { mul_depth: grpoMulDepth }
              : {}),
            ...(grpoWinner.depth == null && grpoExprDepth != null
              ? { depth: grpoExprDepth }
              : {}),
          }
        : null;
    out.set("2-grpo", {
      winner: grpoWinnerWithMul,
      optimizedExpression: grpoExpr,
      note: grpoNote,
    });
    return out;
  }, [selectedBench, evolveByBench, grpoByBench, agenticDetails]);

  return (
    <div className="flex flex-col">
      {error && (
        <div className="mx-auto max-w-7xl px-4 py-2 text-xs text-rose-500">
          Failed to load comparison data: {error}
        </div>
      )}

      <div className="mx-auto grid w-full max-w-7xl grid-cols-1 gap-0 md:grid-cols-[minmax(0,240px)_minmax(0,1fr)]">
        <ScrollArea className="h-[calc(100vh-3.5rem)] border-r">
          <div className="flex flex-col gap-0.5 p-2">
            {benchmarks.map((b) => (
              <button
                key={b.name}
                onClick={() => setSelected(b.name)}
                className={cn(
                  "rounded-md border bg-transparent px-2 py-1.5 text-left font-mono text-xs transition-colors hover:bg-muted/60",
                  selected === b.name && "border-primary bg-primary/5 text-foreground",
                )}
              >
                {b.name}
              </button>
            ))}
            {benchmarks.length === 0 && !error && (
              <div className="px-2 py-3 text-xs text-muted-foreground">Loading…</div>
            )}
          </div>
        </ScrollArea>

        <ScrollArea className="h-[calc(100vh-3.5rem)]">
          <div className="p-4">
            <div className="mb-1 text-[10px] uppercase tracking-wider text-muted-foreground">
              Cached best result per method
            </div>
            <div className="mb-3 flex items-center gap-3">
              <div className="font-mono text-base font-semibold">{selected ?? "·"}</div>
              <span className="text-[10px] uppercase tracking-wider text-muted-foreground">
                {selectedBench?.bench_name ?? ""}
              </span>
            </div>

            <div className="mb-4 overflow-auto rounded-md border">
              <table className="w-full text-xs">
                <thead className="bg-muted/40">
                  <tr>
                    <th className="px-2 py-2 text-left font-medium">Metric</th>
                    {COLUMNS.map((c) => (
                      <th
                        key={c.method_id}
                        className="px-2 py-2 text-right font-medium"
                      >
                        {c.label}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <MetricRow
                    label="Execution time (ms)"
                    columns={columns}
                    pick={(p) => p.winner?.exec_ms ?? null}
                    digits={1}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Multiplicative depth"
                    columns={columns}
                    pick={(p) => p.winner?.mul_depth ?? null}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Expression depth"
                    columns={columns}
                    pick={(p) => p.winner?.depth ?? null}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Compile time (s)"
                    columns={columns}
                    pick={(p) => p.winner?.compile_s ?? null}
                    digits={2}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Noise budget"
                    columns={columns}
                    pick={(p) => p.winner?.noise_budget ?? null}
                  />
                  <MetricRow
                    label="Total operations"
                    columns={columns}
                    pick={(p) => p.winner?.total_ops ?? null}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Ciphertext multiplications"
                    columns={columns}
                    pick={(p) => p.winner?.ops_multiply ?? null}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Plaintext multiplications"
                    columns={columns}
                    pick={(p) => p.winner?.ops_multiply_plain ?? null}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Rotations"
                    columns={columns}
                    pick={(p) => p.winner?.ops_rotate ?? null}
                    lowerIsBetter
                  />
                  <MetricRow
                    label="Additions"
                    columns={columns}
                    pick={(p) => p.winner?.ops_add ?? null}
                  />
                  <MetricRow
                    label="Subtractions"
                    columns={columns}
                    pick={(p) => p.winner?.ops_sub ?? null}
                  />
                  <MetricRow
                    label="Negations"
                    columns={columns}
                    pick={(p) => p.winner?.ops_negate ?? null}
                  />
                  <tr className="border-t">
                    <td className="px-2 py-1.5 text-muted-foreground">Best variant</td>
                    {COLUMNS.map((c) => {
                      const payload = columns.get(c.method_id);
                      return (
                        <td
                          key={c.method_id}
                          className="px-2 py-1.5 text-right text-[10px] text-muted-foreground"
                        >
                          {payload?.winner?.variant_label ?? "·"}
                        </td>
                      );
                    })}
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {COLUMNS.map((c) => {
                const payload = columns.get(c.method_id);
                return (
                  <Card key={c.method_id} className="flex flex-col gap-2 p-3">
                    <div className="flex items-center gap-2">
                      <div className="font-medium">{c.label}</div>
                      {payload?.winner?.variant_label && (
                        <span className="ml-auto text-[10px] text-muted-foreground">
                          {payload.winner.variant_label}
                        </span>
                      )}
                    </div>
                    {payload?.note && (
                      <div className="text-[10px] text-muted-foreground">{payload.note}</div>
                    )}
                    {payload?.optimizedExpression ? (
                      <ExpressionDisplay
                        expression={payload.optimizedExpression}
                        label="Optimized expression"
                      />
                    ) : (
                      <div className="rounded-md border border-dashed bg-muted/20 p-3 text-center text-[10px] text-muted-foreground">
                        {payload?.winner
                          ? "Expression not cached for this column"
                          : "No data for this benchmark"}
                      </div>
                    )}
                  </Card>
                );
              })}
            </div>
          </div>
        </ScrollArea>
      </div>
    </div>
  );
}

/** Compute the maximum nesting depth of a VecLang S-expression (all nodes
 *  count, unlike mulDepth which counts only mul nodes). */
function exprDepthFromSexpr(expr: string): number | null {
  const tokens: string[] = [];
  let i = 0;
  while (i < expr.length) {
    const c = expr[i];
    if (c === "(" || c === ")") { tokens.push(c); i++; }
    else if (/\s/.test(c)) { i++; }
    else {
      let j = i;
      while (j < expr.length && !/[\s()]/.test(expr[j])) j++;
      tokens.push(expr.slice(i, j));
      i = j;
    }
  }
  if (tokens.length === 0) return null;
  let pos = 0;
  function parseNode(): number {
    if (pos >= tokens.length) return 0;
    const tok = tokens[pos];
    if (tok !== "(") { pos++; return 0; }
    pos++; // skip (
    if (pos >= tokens.length) return 0;
    pos++; // skip head
    let maxChild = 0;
    while (pos < tokens.length && tokens[pos] !== ")") {
      const d = parseNode();
      if (d > maxChild) maxChild = d;
    }
    if (pos < tokens.length && tokens[pos] === ")") pos++;
    return maxChild + 1;
  }
  try { return parseNode(); } catch { return null; }
}

/** Compute multiplicative depth of a VecLang S-expression.
 *
 *  Mul-depth = longest chain of ``*`` / ``VecMul`` nodes from any leaf to
 *  the root. For non-multiplicative parents we propagate the max of
 *  children unchanged. Plaintext multiplications (``multiply_plain``) do
 *  not count under FHE/SEAL conventions, only ciphertext-ciphertext
 *  multiplications do — but in VecLang the head is just ``*`` and the
 *  AST doesn't tag operand types, so we count every ``*``. This matches
 *  the heuristic in fheco / chehab.run_veclang_expression_repeated for
 *  purely-symbolic inputs without operand-type metadata. */
function mulDepthFromSexpr(expr: string): number | null {
  // Tokenize: (, ), and atoms. Skip whitespace.
  const tokens: string[] = [];
  let i = 0;
  while (i < expr.length) {
    const c = expr[i];
    if (c === "(" || c === ")") {
      tokens.push(c);
      i++;
    } else if (/\s/.test(c)) {
      i++;
    } else {
      let j = i;
      while (j < expr.length && !/[\s()]/.test(expr[j])) j++;
      tokens.push(expr.slice(i, j));
      i = j;
    }
  }
  if (tokens.length === 0) return null;

  let pos = 0;
  const MUL_HEADS = new Set(["*", "VecMul", "mul", "multiply"]);

  function parseNode(): number {
    if (pos >= tokens.length) return 0;
    const tok = tokens[pos];
    if (tok !== "(") {
      pos++;
      return 0; // leaf
    }
    pos++; // skip (
    if (pos >= tokens.length) return 0;
    const head = tokens[pos];
    pos++; // skip head
    const isMul = MUL_HEADS.has(head);
    let maxChild = 0;
    while (pos < tokens.length && tokens[pos] !== ")") {
      const d = parseNode();
      if (d > maxChild) maxChild = d;
    }
    if (pos < tokens.length && tokens[pos] === ")") pos++;
    return isMul ? maxChild + 1 : maxChild;
  }

  try {
    return parseNode();
  } catch {
    return null;
  }
}

function pickFastest(rows: CompareVariantRow[]): CompareVariantRow | null {
  return rows.reduce<CompareVariantRow | null>((acc, v) => {
    if (v.exec_ms == null) return acc ?? v;
    if (acc == null || acc.exec_ms == null) return v;
    return v.exec_ms < acc.exec_ms ? v : acc;
  }, null);
}

/** Map the raw CSV variant id (snake-case provider name) to the backend
 *  ``agentic_variant`` query value. Covers both the legacy
 *  ``claude_sonnet__real_execution`` style and the new 2026-05-11 sweep's
 *  ``agentic_real_execution`` style. */
function mapCsvVariantToBackend(csvId: string): string | null {
  switch (csvId) {
    // legacy names
    case "claude_sonnet__real_execution":
      return "claude_with_exec";
    case "claude_sonnet__without_execution":
      return "claude_no_exec";
    case "haiku__without_execution":
      return "haiku_no_exec";
    case "codex__v3":
      return "codex_v3";
    case "opencode_kimi":
      return "kimi";
    // new 2026-05-11 sweep names
    case "agentic_real_execution":
      return "claude_with_exec";
    case "agentic_without_execution":
      return "claude_no_exec";
    case "agentic_haiku_without_execution":
      return "haiku_no_exec";
    case "agentic_codex_real_execution":
      return "codex_v3";
    case "agentic_codex_without_execution":
      return "codex_no_exec";
    case "agentic_opencode_real_execution":
      return "kimi";
    default:
      return null;
  }
}

interface MetricRowProps {
  label: string;
  columns: Map<string, ColumnPayload>;
  pick: (p: ColumnPayload) => number | null;
  digits?: number;
  lowerIsBetter?: boolean;
}

function MetricRow({ label, columns, pick, digits = 0, lowerIsBetter = false }: MetricRowProps) {
  const values = COLUMNS.map((c) => {
    const p = columns.get(c.method_id);
    return p ? pick(p) : null;
  });
  const numeric = values.filter((v): v is number => typeof v === "number");
  const best =
    numeric.length > 0 ? (lowerIsBetter ? Math.min(...numeric) : Math.max(...numeric)) : null;
  return (
    <tr className="border-t">
      <td className="px-2 py-1.5 text-muted-foreground">{label}</td>
      {COLUMNS.map((c, i) => {
        const v = values[i];
        const isBest = best != null && v === best;
        const payload = columns.get(c.method_id);
        // When the metric is null we differentiate failure modes from
        // "method doesn't track this metric" so the user sees why a cell
        // is empty. RL with status compile_failed reads "fail"; GRPO,
        // which doesn't run HE execution at all, reads "n/a".
        const fallback = (() => {
          if (!payload?.winner) return "·";
          // GRPO only skips HE-execution metrics (exec_ms, noise_budget);
          // structural metrics (mul_depth, expression_depth, ops) are computable.
          if (c.method_id === "2-grpo") {
            const execMetrics = ["Execution time (ms)", "Compile time (s)", "Noise budget"];
            if (execMetrics.some((m) => label.startsWith(m))) return "n/a";
          }
          const status = payload.winner.status ?? "";
          if (status.toLowerCase().includes("fail")) return "fail";
          if (payload.winner.timed_out) return "timeout";
          return "·";
        })();
        return (
          <td
            key={c.method_id}
            className={cn(
              "px-2 py-1.5 text-right font-mono tabular-nums",
              isBest && "bg-emerald-500/10 font-medium text-emerald-600 dark:text-emerald-400",
              v == null && "text-muted-foreground",
            )}
            title={
              v == null && payload?.winner?.status
                ? String(payload.winner.status)
                : undefined
            }
          >
            {v == null ? fallback : formatNumber(v, digits)}
          </td>
        );
      })}
    </tr>
  );
}

