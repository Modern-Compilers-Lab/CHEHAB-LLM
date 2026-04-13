"use client";

import { CoinsIcon } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

interface CostBreakdownPanelProps {
  operationCounts?: Record<string, number>;
  proxyCost?: number | null;
}

const OP_COLORS: Record<string, string> = {
  Vec: "bg-emerald-500",
  VecAdd: "bg-emerald-500",
  VecMul: "bg-emerald-500",
  VecMinus: "bg-emerald-500",
  "+": "bg-sky-500",
  "-": "bg-sky-500",
  "*": "bg-violet-500",
  "/": "bg-violet-500",
};

export function CostBreakdownPanel({ operationCounts, proxyCost }: CostBreakdownPanelProps) {
  const ops = operationCounts ?? {};
  const total = Object.values(ops).reduce((a, b) => a + b, 0);
  const sorted = Object.entries(ops).sort(([, a], [, b]) => b - a);
  return (
    <Card className="h-full">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-medium">
          <CoinsIcon className="size-4 text-primary" />
          Cost & operations
          {proxyCost != null && (
            <span className="ml-auto font-mono text-xs text-muted-foreground tabular-nums">
              proxy cost {proxyCost.toFixed(0)}
            </span>
          )}
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-2 pt-0">
        {sorted.length === 0 && (
          <div className="rounded-md border border-dashed bg-muted/20 p-4 text-center text-xs text-muted-foreground">
            Operation counts appear here when metrics are computed.
          </div>
        )}
        {sorted.map(([op, n]) => {
          const pct = total > 0 ? (n / total) * 100 : 0;
          return (
            <div key={op} className="flex flex-col gap-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono">{op}</span>
                <span className="font-mono text-muted-foreground tabular-nums">
                  {n} · {pct.toFixed(0)}%
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-muted">
                <div
                  className={cn("h-full rounded-full", OP_COLORS[op] ?? "bg-muted-foreground")}
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
}
