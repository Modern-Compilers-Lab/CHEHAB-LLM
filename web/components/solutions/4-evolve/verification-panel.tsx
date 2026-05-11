"use client";

/**
 * Lightweight verification panel for FHE-Evolve. Surfaces three signals
 * that are always derivable from the cached aggregated result:
 *   1. Compile  — did the optimized expression compile? (status === "completed")
 *   2. Correctness — did the evolutionary loop ever produce a verified-equivalent
 *      program? (fhe_evolve_metrics.correctness == 1)
 *   3. HE execution — did the optimized expression actually run on FHE? (after
 *      execution_time_ms is set)
 *
 * Unlike the earlier shared VerificationPanel, this one is null-safe: when
 * no benchmark is loaded it shows the three tiles as muted "—" and never
 * claims a misleading PASS. Replaces the earlier "dropped because it was
 * lying" complaint.
 */

import { CheckCircle2Icon, MinusIcon, XCircleIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { BenchmarkResult } from "@/lib/types";

interface VerificationPanelProps {
  result: BenchmarkResult | null;
}

export function VerificationPanel({ result }: VerificationPanelProps) {
  const compile: TileStatus = (() => {
    if (!result) return "unset";
    if (typeof result.status !== "string") return "unset";
    if (result.status.toLowerCase().includes("complet")) return "ok";
    if (result.status.toLowerCase().includes("fail")) return "fail";
    return "unset";
  })();

  const correctness: TileStatus = (() => {
    if (!result) return "unset";
    const c = (result.fhe_evolve_metrics?.correctness as number | undefined) ?? null;
    if (c == null) return "unset";
    return c >= 1 ? "ok" : "fail";
  })();

  const execution: TileStatus = (() => {
    if (!result) return "unset";
    const e = result.metrics?.execution?.after?.execution_time_ms;
    if (typeof e !== "number" || !Number.isFinite(e)) return "unset";
    return "ok";
  })();

  return (
    <Card className="p-3">
      <div className="mb-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
        Verification
      </div>
      <div className="grid grid-cols-3 gap-2 text-[11px]">
        <Tile label="Compile" status={compile} />
        <Tile label="Correctness" status={correctness} />
        <Tile label="HE execution" status={execution} />
      </div>
    </Card>
  );
}

type TileStatus = "ok" | "fail" | "unset";

function Tile({ label, status }: { label: string; status: TileStatus }) {
  const Icon =
    status === "ok" ? CheckCircle2Icon : status === "fail" ? XCircleIcon : MinusIcon;
  const tone =
    status === "ok"
      ? "border-emerald-500/30 bg-emerald-500/5 text-emerald-500"
      : status === "fail"
        ? "border-rose-500/30 bg-rose-500/5 text-rose-500"
        : "border-border bg-muted/30 text-muted-foreground";
  return (
    <div className={cn("flex flex-col items-center gap-1 rounded border p-2", tone)}>
      <Icon className="size-4" />
      <span className="text-[10px] font-medium">{label}</span>
      <span className="font-mono text-[10px]">
        {status === "ok" ? "ok" : status === "fail" ? "fail" : "—"}
      </span>
    </div>
  );
}
