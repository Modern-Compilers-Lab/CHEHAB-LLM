"use client";

import { Card } from "@/components/ui/card";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { cn } from "@/lib/utils";

export interface RuleStep {
  step: number;
  total: number;
  expressionBefore: string;
  expressionAfter: string;
  candidateRules: string[];
  selectedRule: string;
  scoreBefore?: number;
  scoreAfter?: number;
}

export function RuleStepCard({ step }: { step: RuleStep }) {
  const delta =
    step.scoreAfter != null && step.scoreBefore != null ? step.scoreAfter - step.scoreBefore : null;
  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center justify-between">
        <div className="font-mono text-xs text-muted-foreground">
          Step {step.step}/{step.total}
        </div>
        {delta != null && (
          <span
            className={cn(
              "font-mono text-xs tabular-nums",
              delta > 0 ? "text-emerald-500" : delta < 0 ? "text-rose-500" : "text-muted-foreground",
            )}
          >
            {delta > 0 ? "+" : ""}
            {delta.toFixed(2)}
          </span>
        )}
      </div>
      <div className="mb-2">
        <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
          Candidate rules
        </div>
        <div className="flex flex-wrap gap-1">
          {step.candidateRules.map((r) => (
            <span
              key={r}
              className={cn(
                "rounded border px-2 py-0.5 text-xs",
                r === step.selectedRule
                  ? "border-primary bg-primary/10 font-medium text-primary"
                  : "bg-background text-muted-foreground",
              )}
            >
              {r}
            </span>
          ))}
        </div>
      </div>
      <div className="mt-2 grid grid-cols-1 gap-2">
        <ExpressionDisplay
          expression={step.expressionBefore}
          label="Before"
          className="text-[10px]"
        />
        <ExpressionDisplay
          expression={step.expressionAfter}
          label={`After · ${step.selectedRule}`}
          className="text-[10px]"
        />
      </div>
    </Card>
  );
}
