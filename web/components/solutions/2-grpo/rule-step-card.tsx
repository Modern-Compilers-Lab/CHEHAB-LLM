"use client";

import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { ExpressionDisplay } from "@/components/shared/expression-display";
import { ThinkBlock } from "@/components/shared/think-block";
import { cn } from "@/lib/utils";

/**
 * One step of a GRPO optimization trace.
 *
 * Shape matches ``grpo-backend``'s ``OptimizeStep`` schema so we can pass
 * SSE `step` payloads directly. Score (cost) is signed: lower is better,
 * so we render `(after - before)` and colour negative deltas green.
 */
export interface RuleStep {
  step: number;
  total?: number;
  rule: string;
  target_id?: number;
  direction?: string;
  expressionBefore: string;
  expressionAfter: string;
  costBefore?: number | null;
  costAfter?: number | null;
  /** Optional candidate rule list (non-indexed mode only). */
  candidateRules?: string[];
  selectedRule?: string;
  generateSeconds?: number | null;
  parsedActionIndex?: number | null;
  /** Model's chain-of-thought reasoning (extracted from <think>…</think>). */
  think?: string | null;
}

export function RuleStepCard({
  step,
  expressionsExpanded,
}: {
  step: RuleStep;
  /** Controlled "expand all" signal from the parent. When this flips, every
   * expression display in this card syncs to it; users can still toggle a
   * single one afterwards. */
  expressionsExpanded?: boolean;
}) {
  const delta =
    step.costAfter != null && step.costBefore != null ? step.costAfter - step.costBefore : null;
  // Lower cost = better.
  const improved = delta != null && delta < 0;
  const regressed = delta != null && delta > 0;

  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="font-mono text-xs text-muted-foreground">
            Step {step.step}
            {step.total ? `/${step.total}` : ""}
          </div>
          {step.direction && (
            <Badge variant="outline" className="h-4 px-1 text-[9px] uppercase">
              {step.direction}
            </Badge>
          )}
          {step.parsedActionIndex != null && (
            <Badge variant="secondary" className="h-4 px-1 text-[9px]">
              #{step.parsedActionIndex}
            </Badge>
          )}
        </div>
        <div className="flex items-center gap-2">
          {step.generateSeconds != null && (
            <span className="font-mono text-[10px] text-muted-foreground">
              {step.generateSeconds.toFixed(2)}s
            </span>
          )}
          {delta != null && (
            <span
              className={cn(
                "font-mono text-xs tabular-nums",
                improved ? "text-emerald-500" : regressed ? "text-rose-500" : "text-muted-foreground",
              )}
            >
              {delta > 0 ? "+" : ""}
              {delta.toFixed(3)}
            </span>
          )}
        </div>
      </div>

      {(step.rule || step.target_id != null) && (
        <div className="mb-2">
          <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
            Action
          </div>
          <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs">
            <span className="rounded border border-primary bg-primary/10 px-2 py-0.5 font-medium text-primary">
              {step.rule}
            </span>
            {step.target_id != null && (
              <span className="text-muted-foreground">→ target #{step.target_id}</span>
            )}
          </div>
        </div>
      )}

      {step.think && step.think.trim().length > 0 && (
        <div className="mb-2">
          <ThinkBlock content={step.think} defaultOpen={false} className="text-xs" />
        </div>
      )}

      {step.candidateRules && step.candidateRules.length > 0 && (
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
                  r === (step.selectedRule ?? step.rule)
                    ? "border-primary bg-primary/10 font-medium text-primary"
                    : "bg-background text-muted-foreground",
                )}
              >
                {r}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="mt-2 grid grid-cols-1 gap-2">
        <ExpressionDisplay
          expression={step.expressionBefore}
          label={`Before${step.costBefore != null ? ` · cost=${step.costBefore.toFixed(3)}` : ""}`}
          className="text-[10px]"
          expanded={expressionsExpanded}
        />
        <ExpressionDisplay
          expression={step.expressionAfter}
          label={`After · ${step.rule}${step.costAfter != null ? ` · cost=${step.costAfter.toFixed(3)}` : ""}`}
          className="text-[10px]"
          expanded={expressionsExpanded}
        />
      </div>
    </Card>
  );
}
