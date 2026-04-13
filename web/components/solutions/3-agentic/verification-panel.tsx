"use client";

import { CheckCircle2Icon, XCircleIcon, HelpCircleIcon, ShieldCheckIcon } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

export type VerifyStatus = "unknown" | "pending" | "pass" | "fail";

export interface VerificationResult {
  method: "random" | "symbolic" | "smt";
  status: VerifyStatus;
  detail?: string;
}

interface VerificationPanelProps {
  results: VerificationResult[];
  counterexample?: string | null;
}

const METHOD_LABEL: Record<VerificationResult["method"], string> = {
  random: "Random testing",
  symbolic: "Symbolic normalization",
  smt: "SMT (Z3)",
};

const STATUS_ICON = {
  pass: CheckCircle2Icon,
  fail: XCircleIcon,
  pending: HelpCircleIcon,
  unknown: HelpCircleIcon,
};

const STATUS_COLOR = {
  pass: "text-emerald-500",
  fail: "text-rose-500",
  pending: "text-amber-500 animate-pulse",
  unknown: "text-muted-foreground",
};

export function VerificationPanel({ results, counterexample }: VerificationPanelProps) {
  return (
    <Card className="h-full">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-medium">
          <ShieldCheckIcon className="size-4 text-primary" />
          Verification layer
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-2 pt-0">
        {results.map((r) => {
          const Icon = STATUS_ICON[r.status];
          return (
            <div
              key={r.method}
              className="flex items-start gap-2 rounded-md border bg-muted/20 px-3 py-2 text-sm"
            >
              <Icon className={cn("size-4 shrink-0", STATUS_COLOR[r.status])} />
              <div className="flex-1">
                <div className="font-medium">{METHOD_LABEL[r.method]}</div>
                {r.detail && <div className="text-xs text-muted-foreground">{r.detail}</div>}
              </div>
              <span
                className={cn(
                  "rounded-full border px-2 py-0.5 text-[10px] font-medium uppercase",
                  STATUS_COLOR[r.status],
                )}
              >
                {r.status}
              </span>
            </div>
          );
        })}
        {counterexample && (
          <div className="rounded-md border border-rose-500/40 bg-rose-500/5 p-2">
            <div className="text-[10px] font-medium uppercase tracking-wider text-rose-500">Counterexample</div>
            <pre className="mt-1 whitespace-pre-wrap break-all font-mono text-xs">{counterexample}</pre>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
