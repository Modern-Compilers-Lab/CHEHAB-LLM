"use client";

import { ArrowDownIcon, ArrowRightIcon, ArrowUpIcon } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatNumber, formatDelta } from "@/lib/format";
import { cn } from "@/lib/utils";

interface MetricRow {
  label: string;
  before: number | null | undefined;
  after: number | null | undefined;
  lowerIsBetter?: boolean;
  unit?: string;
  digits?: number;
}

interface MetricsCardProps {
  title?: string;
  rows: MetricRow[];
  className?: string;
}

export function MetricsCard({ title = "Metrics", rows, className }: MetricsCardProps) {
  return (
    <Card className={className}>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm font-medium">{title}</CardTitle>
      </CardHeader>
      <CardContent className="pt-0">
        <div className="flex flex-col gap-1.5">
          <div className="grid grid-cols-[1fr_auto_auto_auto] items-center gap-3 border-b pb-1.5 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            <span>Metric</span>
            <span className="text-right">Before</span>
            <span className="text-right">After</span>
            <span className="text-right">Δ</span>
          </div>
          {rows.map((row) => {
            const { text, sign } = formatDelta(row.before, row.after, {
              lowerIsBetter: row.lowerIsBetter ?? true,
              digits: row.digits ?? 2,
            });
            const SignIcon =
              sign === "positive" ? ArrowDownIcon : sign === "negative" ? ArrowUpIcon : ArrowRightIcon;
            return (
              <div
                key={row.label}
                className="grid grid-cols-[1fr_auto_auto_auto] items-center gap-3 text-sm"
              >
                <span className="text-muted-foreground">{row.label}</span>
                <span className="text-right font-mono tabular-nums text-muted-foreground">
                  {formatNumber(row.before, row.digits)}
                  {row.unit ? <span className="ml-0.5 text-[10px]">{row.unit}</span> : null}
                </span>
                <span className="text-right font-mono tabular-nums">
                  {formatNumber(row.after, row.digits)}
                  {row.unit ? <span className="ml-0.5 text-[10px]">{row.unit}</span> : null}
                </span>
                <span
                  className={cn(
                    "flex items-center justify-end gap-0.5 text-right font-mono tabular-nums text-xs",
                    sign === "positive" && "text-emerald-500",
                    sign === "negative" && "text-rose-500",
                    sign === "neutral" && "text-muted-foreground",
                  )}
                >
                  <SignIcon className="size-3" />
                  {text}
                </span>
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}
