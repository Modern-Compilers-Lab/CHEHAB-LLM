"use client";

import { TerminalIcon } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";

interface CompilerFeedbackPanelProps {
  runs: Array<{
    execMs: number | null;
    noiseBudget: number | null;
    label?: string;
  }>;
  referenceMs?: number | null;
  /** True once a live run finishes — changes the empty-state message. */
  liveCompleted?: boolean;
}

export function CompilerFeedbackPanel({ runs, referenceMs, liveCompleted }: CompilerFeedbackPanelProps) {
  const maxMs = Math.max(1, ...runs.map((r) => r.execMs ?? 0), referenceMs ?? 0);
  return (
    <Card className="h-full">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-medium">
          <TerminalIcon className="size-4 text-primary" />
          Compiler feedback
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-2 pt-0">
        {referenceMs != null && (
          <RunRow label="reference" execMs={referenceMs} noiseBudget={null} maxMs={maxMs} muted />
        )}
        {runs.map((r, i) => (
          <RunRow
            key={i}
            label={r.label ?? `run ${i + 1}`}
            execMs={r.execMs}
            noiseBudget={r.noiseBudget}
            maxMs={maxMs}
          />
        ))}
        {runs.length === 0 && referenceMs == null && (
          <div className="rounded-md border border-dashed bg-muted/20 p-4 text-center text-xs text-muted-foreground">
            {liveCompleted
              ? "HE execution not available (veclang runtime not built in this environment)"
              : "Awaiting HE execution results…"}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function RunRow({
  label,
  execMs,
  noiseBudget,
  maxMs,
  muted = false,
}: {
  label: string;
  execMs: number | null;
  noiseBudget: number | null;
  maxMs: number;
  muted?: boolean;
}) {
  const pct = execMs != null ? Math.min(100, (execMs / maxMs) * 100) : 0;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between text-xs">
        <span className={cn("font-mono", muted ? "text-muted-foreground" : "text-foreground")}>{label}</span>
        <span className="font-mono tabular-nums text-muted-foreground">
          {formatNumber(execMs, 1)} ms
          {noiseBudget != null && (
            <span className="ml-2 text-[10px]">noise {noiseBudget}</span>
          )}
        </span>
      </div>
      <div className="h-1.5 rounded-full bg-muted">
        <div
          className={cn(
            "h-full rounded-full transition-all",
            muted ? "bg-muted-foreground/40" : "bg-primary",
          )}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
