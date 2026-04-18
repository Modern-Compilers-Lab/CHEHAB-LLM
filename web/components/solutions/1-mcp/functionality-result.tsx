"use client";

import { BookOpenIcon, CheckCircle2Icon, XCircleIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { McpToolCall } from "./mcp-tool-call";
import type {
  ClassifyResponse,
  ExplainResponse,
  GenerateDslResponse,
  VerifyVeclangResponse,
  OptimizeConfigResponse,
  OptimizeLlmResponse,
} from "@/lib/api";
import { formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

export function DslResultCard({ result }: { result: GenerateDslResponse }) {
  const ok = result.status === "ok" && result.compile_ok;
  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center gap-2">
        {ok ? (
          <CheckCircle2Icon className="size-4 text-emerald-500" />
        ) : (
          <XCircleIcon className="size-4 text-rose-500" />
        )}
        <span className="font-medium">
          {ok ? "Compile succeeded" : "Compile failed"}:{" "}
          <span className="font-mono">{result.benchmark}</span>
        </span>
        <span className="ml-auto font-mono text-[10px] text-muted-foreground">
          slot_count = {result.slot_count}
        </span>
      </div>
      <McpToolCall
        tool="chehab.compile_benchmark"
        args={{ benchmark: result.benchmark, slot_count: result.slot_count }}
        status={ok ? "success" : "error"}
        result={{
          compile_ok: result.compile_ok,
          stdout_tail: result.stdout_tail.slice(-800),
          stderr_tail: result.stderr_tail.slice(-800),
          error: result.error,
        }}
      />
    </Card>
  );
}

export function VeclangVerifyResultCard({ result }: { result: VerifyVeclangResponse }) {
  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center gap-2">
        {result.ok ? (
          <CheckCircle2Icon className="size-4 text-emerald-500" />
        ) : (
          <XCircleIcon className="size-4 text-rose-500" />
        )}
        <span className="font-medium">
          {result.ok ? "Valid VecLang" : "Invalid VecLang"}
        </span>
        {result.head && (
          <span className="font-mono text-[10px] text-muted-foreground">
            head={result.head} arity={result.arity}
          </span>
        )}
      </div>
      <ExpressionDisplay expression={result.expression} label="Expression" />
      {result.error && (
        <div className="mt-2 rounded-md border border-rose-500/40 bg-rose-500/5 p-2 font-mono text-xs text-rose-500">
          {result.error}
        </div>
      )}
      <div className="mt-2 text-[11px] text-muted-foreground">
        Stage: <span className="font-mono">{result.stage}</span>
      </div>
    </Card>
  );
}

export function OptimizeConfigResultCard({ result }: { result: OptimizeConfigResponse }) {
  if (result.status !== "ok" || !result.result) {
    return (
      <Card className="p-3">
        <div className="flex items-center gap-2 text-rose-500">
          <XCircleIcon className="size-4" />
          <span className="font-medium">Optimization failed</span>
        </div>
        {result.error && <div className="mt-2 text-sm text-muted-foreground">{result.error}</div>}
        {result.stderr_tail && (
          <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded border bg-muted/30 p-2 font-mono text-[10px]">
            {result.stderr_tail}
          </pre>
        )}
      </Card>
    );
  }
  const r = result.result as {
    benchmark?: string;
    baseline?: { config?: Record<string, unknown>; metrics?: Record<string, unknown> };
    best?: { config?: Record<string, unknown>; metrics?: Record<string, unknown> };
    evaluated?: Array<{ config?: Record<string, unknown>; metrics?: Record<string, unknown>; error?: string | null }>;
  };
  const baselineMs = (r.baseline?.metrics?.execution_time_ms as number | undefined) ?? null;
  const bestMs = (r.best?.metrics?.execution_time_ms as number | undefined) ?? null;
  const delta = baselineMs != null && bestMs != null ? bestMs - baselineMs : null;

  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center gap-2">
        <CheckCircle2Icon className="size-4 text-emerald-500" />
        <span className="font-medium">Best config found</span>
        <span className="ml-auto font-mono text-[10px] text-muted-foreground">
          benchmark = {r.benchmark}
        </span>
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ConfigCard title="Baseline" cfg={r.baseline?.config} metrics={r.baseline?.metrics} />
        <ConfigCard title="Best" cfg={r.best?.config} metrics={r.best?.metrics} highlight />
      </div>
      {delta != null && (
        <div className="mt-2 text-xs">
          Exec time:{" "}
          <span className="font-mono tabular-nums">{formatNumber(baselineMs, 1)}</span> →{" "}
          <span className="font-mono tabular-nums">{formatNumber(bestMs, 1)}</span> ms{" "}
          <span
            className={cn(
              "font-mono tabular-nums",
              delta < 0 ? "text-emerald-500" : "text-muted-foreground",
            )}
          >
            ({delta >= 0 ? "+" : ""}
            {delta.toFixed(1)} ms)
          </span>
        </div>
      )}
      {r.evaluated && r.evaluated.length > 0 && (
        <div className="mt-3 text-[11px] text-muted-foreground">
          Evaluated {r.evaluated.length} configurations.
        </div>
      )}
    </Card>
  );
}

export function OptimizeLlmResultCard({ result }: { result: OptimizeLlmResponse }) {
  if (result.status !== "ok" || !result.result) {
    return (
      <Card className="p-3">
        <div className="flex items-center gap-2 text-rose-500">
          <XCircleIcon className="size-4" />
          <span className="font-medium">Optimization failed</span>
        </div>
        {result.error && <div className="mt-2 text-sm text-muted-foreground">{result.error}</div>}
        {result.stderr_tail && (
          <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded border bg-muted/30 p-2 font-mono text-[10px]">
            {result.stderr_tail}
          </pre>
        )}
      </Card>
    );
  }
  const r = result.result as {
    baseline_expression?: string;
    chosen_expression?: string;
    baseline_objective?: Record<string, number>;
    baseline_execution?: Record<string, number>;
    verified_candidates?: Array<{
      expression: string;
      parse_ok: boolean;
      random_testing_ok: boolean;
      smt_ok?: boolean | null;
      objective?: Record<string, number>;
      execution?: Record<string, number> | null;
    }>;
    rejected_candidates?: Array<{ expression: string; verification_notes?: string }>;
    selection?: { choice_index: number; rationale?: string };
    iterations?: number;
  };
  const verified = r.verified_candidates ?? [];
  const rejected = r.rejected_candidates ?? [];

  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center gap-2">
        <CheckCircle2Icon className="size-4 text-emerald-500" />
        <span className="font-medium">LLM optimization complete</span>
        <span className="ml-auto font-mono text-[10px] text-muted-foreground">
          {r.iterations} iteration(s) · {verified.length} verified · {rejected.length} rejected
        </span>
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        {r.baseline_expression && (
          <ExpressionDisplay expression={r.baseline_expression} label="Baseline" />
        )}
        {r.chosen_expression && (
          <ExpressionDisplay expression={r.chosen_expression} label="Chosen" />
        )}
      </div>
      {r.selection?.rationale && (
        <div className="mt-3 rounded-md border bg-muted/30 p-2 text-xs">
          <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            Selector rationale
          </div>
          <div className="leading-relaxed">{r.selection.rationale}</div>
        </div>
      )}
      {verified.length > 0 && (
        <div className="mt-3">
          <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            Verified candidates
          </div>
          <div className="flex flex-col gap-1.5">
            {verified.map((v, i) => (
              <div key={i} className="flex items-center gap-2 rounded-md border bg-muted/20 px-2 py-1 text-xs">
                <span className="font-mono tabular-nums text-muted-foreground">#{i + 1}</span>
                <span className="truncate font-mono">{v.expression.slice(0, 60)}…</span>
                <span className="ml-auto flex gap-1">
                  <VerifyTag label="parse" ok={v.parse_ok} />
                  <VerifyTag label="rand" ok={v.random_testing_ok} />
                  {v.smt_ok != null && <VerifyTag label="smt" ok={v.smt_ok} />}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </Card>
  );
}

function ConfigCard({
  title,
  cfg,
  metrics,
  highlight,
}: {
  title: string;
  cfg: Record<string, unknown> | undefined;
  metrics: Record<string, unknown> | undefined;
  highlight?: boolean;
}) {
  return (
    <div className={cn("rounded-md border bg-muted/20 p-2 text-xs", highlight && "border-primary/60 bg-primary/5")}>
      <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">{title}</div>
      {cfg &&
        Object.entries(cfg).map(([k, v]) => (
          <div key={k} className="flex items-center justify-between">
            <span className="font-mono text-muted-foreground">{k}</span>
            <span className="font-mono tabular-nums">{String(v)}</span>
          </div>
        ))}
      {metrics && (
        <div className="mt-2 border-t pt-1.5">
          {Object.entries(metrics).map(([k, v]) =>
            typeof v === "number" ? (
              <div key={k} className="flex items-center justify-between">
                <span className="font-mono text-muted-foreground">{k}</span>
                <span className="font-mono tabular-nums">{formatNumber(v, 2)}</span>
              </div>
            ) : null,
          )}
        </div>
      )}
    </div>
  );
}

export function ExplainResultCard({ result }: { result: ExplainResponse }) {
  const ok = result.status === "ok" && typeof result.answer === "string";
  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center gap-2">
        <BookOpenIcon className="size-4 text-primary" />
        <span className="font-medium">Explainer</span>
        <span className={cn(
          "ml-auto rounded border px-1.5 py-0 font-mono text-[10px]",
          ok ? "border-emerald-500/40 text-emerald-500" : "border-rose-500/40 text-rose-500",
        )}>
          {ok ? "ok" : "error"}
        </span>
      </div>
      {ok ? (
        <div className="whitespace-pre-wrap rounded-md bg-muted/40 p-3 text-xs leading-relaxed">
          {result.answer}
        </div>
      ) : (
        <div className="rounded-md border border-rose-500/30 bg-rose-500/5 p-3 text-xs text-rose-500">
          {result.error ?? "No answer returned."}
          {result.stderr_tail && (
            <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap font-mono text-[10px]">
              {result.stderr_tail}
            </pre>
          )}
        </div>
      )}
    </Card>
  );
}

export function ClassifyResultCard({ result }: { result: ClassifyResponse }) {
  const d = result.decision;
  if (!d) {
    return (
      <Card className="p-3">
        <div className="mb-2 flex items-center gap-2">
          <XCircleIcon className="size-4 text-rose-500" />
          <span className="font-medium">Orchestrator error</span>
        </div>
        <div className="text-xs text-muted-foreground">{result.error ?? "No decision returned."}</div>
      </Card>
    );
  }
  const color =
    d.decision === "dispatch"
      ? "border-emerald-500/40 text-emerald-500"
      : d.decision === "clarify"
        ? "border-amber-500/40 text-amber-500"
        : "border-rose-500/40 text-rose-500";
  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center gap-2">
        <span className={cn("rounded border px-1.5 py-0 font-mono text-[10px]", color)}>
          {d.decision}
        </span>
        {d.target && (
          <span className="rounded border border-primary/40 px-1.5 py-0 font-mono text-[10px] text-primary">
            → {d.target}
          </span>
        )}
      </div>
      <div className="mb-2 text-xs text-muted-foreground">{d.rationale}</div>
      {d.question && (
        <div className="rounded-md border border-amber-500/30 bg-amber-500/5 p-2 text-xs">
          <span className="font-medium">Clarifying question:</span> {d.question}
        </div>
      )}
      {d.payload && (
        <pre className="mt-2 max-h-60 overflow-auto rounded-md bg-muted/40 p-2 font-mono text-[10px]">
          {JSON.stringify(d.payload, null, 2)}
        </pre>
      )}
    </Card>
  );
}

function VerifyTag({ label, ok }: { label: string; ok: boolean | null | undefined }) {
  if (ok == null) return null;
  return (
    <span
      className={cn(
        "rounded border px-1 py-0 font-mono text-[9px]",
        ok ? "border-emerald-500/40 text-emerald-500" : "border-rose-500/40 text-rose-500",
      )}
    >
      {label}
    </span>
  );
}
