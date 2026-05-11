"use client";

/**
 * Renders the live Loop-2 optimize-llm workflow state as emitted by
 * the ``/api/agent/stream/optimize-llm`` SSE endpoint.
 *
 * Layout:
 *   - Status strip (live pill + Stop button, shared with StreamingAnswer).
 *   - Baseline row (expression + objective metrics).
 *   - Per-iteration accordion: proposer progress, verified + rejected
 *     candidates with verification badges + optional execution metrics.
 *   - Selection / final result banner once the workflow converges.
 */

import {
  CheckCircle2Icon,
  XCircleIcon,
  Loader2Icon,
  ClockIcon,
  ShieldCheckIcon,
  ShieldXIcon,
  BadgeCheckIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type {
  StreamStatus,
  WorkflowState,
} from "@/lib/hooks/use-agent-stream";
import type {
  WorkflowVerified,
  WorkflowExecution,
} from "@/lib/stream";
import { InterpretationCard } from "./interpretation-card";

interface StreamingWorkflowProps {
  status: StreamStatus;
  workflow: WorkflowState;
  errorMessage: string | null;
  onStop: () => void;
  userRequest?: string;
  model?: string;
}

export function StreamingWorkflow({
  status,
  workflow,
  errorMessage,
  onStop,
  userRequest,
  model,
}: StreamingWorkflowProps) {
  const isActive =
    status === "connecting" || status === "thinking" || status === "streaming";

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <StatusBadge status={status} />
        <span className="text-[10px] text-muted-foreground">
          {isActive
            ? "Streaming workflow events via SSE"
            : status === "cancelled"
              ? "Cancelled by user"
              : status === "completed"
                ? "Completed"
                : status === "error"
                  ? "Errored"
                  : ""}
        </span>
        <div className="ml-auto">
          {isActive && (
            <Button variant="ghost" size="sm" onClick={onStop} className="gap-1.5">
              <XCircleIcon className="size-3.5" />
              Stop
            </Button>
          )}
        </div>
      </div>

      {errorMessage && (
        <Card className="border-rose-500/30 bg-rose-500/5 p-3 text-xs text-rose-500">
          <pre className="whitespace-pre-wrap font-mono text-[10px]">{errorMessage}</pre>
        </Card>
      )}

      {workflow.baseline && <BaselineRow baseline={workflow.baseline} />}

      {workflow.iterations.map((it) => (
        <IterationCard key={it.iteration} iteration={it} />
      ))}

      {workflow.selection && <SelectionBanner selection={workflow.selection} />}

      {workflow.result && userRequest && (
        <InterpretationCard
          kind="optimize_llm"
          userRequest={userRequest}
          payload={workflow.result as unknown as Record<string, unknown>}
          model={model}
        />
      )}

      {workflow.result && (
        <Card className="border-emerald-500/30 bg-emerald-500/5 p-3 text-xs">
          <div className="mb-1 flex items-center gap-2 font-medium text-emerald-500">
            <BadgeCheckIcon className="size-4" />
            <span>Workflow complete</span>
          </div>
          <div className="grid grid-cols-2 gap-1 text-[11px]">
            <Stat label="iterations" value={workflow.result.iterations} />
            <Stat label="verified" value={workflow.result.verifiedCount} />
            <Stat label="rejected" value={workflow.result.rejectedCount} />
          </div>
          <div className="mt-2">
            <div className="mb-1 text-[10px] uppercase tracking-wider text-muted-foreground">
              Chosen expression
            </div>
            <pre className="overflow-x-auto rounded bg-muted/40 p-2 font-mono text-[11px]">
              {workflow.result.chosenExpression}
            </pre>
          </div>
        </Card>
      )}

      {!workflow.baseline && isActive && (
        <Card className="p-3">
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <Loader2Icon className="size-3.5 animate-spin" />
            <span>Measuring baseline…</span>
          </div>
        </Card>
      )}
    </div>
  );
}

function BaselineRow({
  baseline,
}: {
  baseline: { expression: string; objective: unknown; execution: unknown };
}) {
  const obj = baseline.objective as Record<string, unknown> | null;
  const exec = baseline.execution as Record<string, unknown> | null;
  return (
    <Card className="p-3">
      <div className="mb-1 text-[10px] uppercase tracking-wider text-muted-foreground">
        Baseline
      </div>
      <pre className="overflow-x-auto rounded bg-muted/40 p-2 font-mono text-[11px]">
        {baseline.expression}
      </pre>
      <div className="mt-2 flex flex-wrap gap-2 text-[10px]">
        {obj && (
          <>
            <Stat label="mul_depth" value={obj.multiplicative_depth as number | undefined} />
            <Stat label="ops" value={obj.total_ops as number | undefined} />
            <Stat label="muls" value={obj.num_muls as number | undefined} />
            <Stat label="adds" value={obj.num_adds as number | undefined} />
            <Stat label="rotates" value={obj.num_rotates as number | undefined} />
          </>
        )}
        {exec && exec.execution_time_ms != null && (
          <Stat label="time (ms)" value={exec.execution_time_ms as number} />
        )}
        {exec && exec.remaining_noise_budget != null && (
          <Stat label="noise" value={exec.remaining_noise_budget as number} />
        )}
      </div>
    </Card>
  );
}

function IterationCard({
  iteration,
}: {
  iteration: import("@/lib/hooks/use-agent-stream").IterationRecord;
}) {
  const title =
    iteration.ofTotal > 0
      ? `Iteration ${iteration.iteration + 1} / ${iteration.ofTotal}`
      : `Iteration ${iteration.iteration + 1}`;
  return (
    <Card className="p-3">
      <div className="mb-2 flex items-center gap-2">
        {iteration.closed ? (
          iteration.error ? (
            <XCircleIcon className="size-4 text-rose-500" />
          ) : (
            <CheckCircle2Icon className="size-4 text-emerald-500" />
          )
        ) : (
          <Loader2Icon className="size-4 animate-spin text-sky-500" />
        )}
        <span className="text-xs font-medium">{title}</span>
        <span className="ml-auto flex items-center gap-1 text-[10px] text-muted-foreground">
          {iteration.proposedCount != null && (
            <span>{iteration.proposedCount} proposed</span>
          )}
          {iteration.verified.length > 0 && (
            <span className="text-emerald-500">• {iteration.verified.length} verified</span>
          )}
          {iteration.rejected.length > 0 && (
            <span className="text-rose-500">• {iteration.rejected.length} rejected</span>
          )}
        </span>
      </div>

      {!iteration.proposerStarted && !iteration.closed && (
        <div className="text-[11px] text-muted-foreground">Waiting on proposer…</div>
      )}
      {iteration.proposerStarted && iteration.proposedCount === null && !iteration.closed && (
        <div className="flex items-center gap-2 text-[11px] text-muted-foreground">
          <Loader2Icon className="size-3 animate-spin" />
          <span>Proposer generating…</span>
        </div>
      )}

      {iteration.verified.length > 0 && (
        <div className="mt-1 flex flex-col gap-1.5">
          {iteration.verified.map((row) => (
            <CandidateRow
              key={`v-${row.index}`}
              label={`#${row.index + 1} verified`}
              verified={row.verified}
              measured={row.measured}
              measureError={row.measureError}
              tone="ok"
            />
          ))}
        </div>
      )}

      {iteration.rejected.length > 0 && (
        <details className="mt-2 rounded-md border border-rose-500/20 bg-rose-500/5">
          <summary className="cursor-pointer px-2 py-1 text-[11px] text-rose-500">
            {iteration.rejected.length} rejected candidate
            {iteration.rejected.length === 1 ? "" : "s"}
          </summary>
          <div className="flex flex-col gap-1 p-2">
            {iteration.rejected.map((row) => (
              <CandidateRow
                key={`r-${row.index}`}
                label={`#${row.index + 1} rejected`}
                verified={row.verified}
                tone="error"
              />
            ))}
          </div>
        </details>
      )}

      {iteration.error && (
        <div className="mt-1 rounded border border-rose-500/30 bg-rose-500/5 p-1 text-[10px] text-rose-500">
          {iteration.error}
        </div>
      )}
      {iteration.closeReason && !iteration.error && (
        <div className="mt-1 text-[10px] text-muted-foreground">
          closed: {iteration.closeReason}
        </div>
      )}
    </Card>
  );
}

function CandidateRow({
  label,
  verified,
  measured,
  measureError,
  tone,
}: {
  label: string;
  verified: WorkflowVerified;
  measured?: WorkflowExecution | null;
  measureError?: string | null;
  tone: "ok" | "error";
}) {
  const borderClass = tone === "ok" ? "border-emerald-500/30" : "border-rose-500/30";
  return (
    <div className={cn("rounded-md border bg-background/40 p-2 text-[11px]", borderClass)}>
      <div className="flex items-center gap-2">
        <span className="font-mono text-[10px] text-muted-foreground">{label}</span>
        <VerifyTag ok={verified.parse_ok} label="parse" />
        <VerifyTag ok={verified.random_testing_ok} label="random" />
        <VerifyTag ok={verified.smt_ok} label="smt" />
      </div>
      <pre className="mt-1 overflow-x-auto rounded bg-muted/40 p-1 font-mono text-[10px]">
        {verified.expression}
      </pre>
      <div className="mt-1 flex flex-wrap gap-1.5 text-[10px]">
        {verified.objective && (
          <>
            <Stat label="mul_depth" value={verified.objective.multiplicative_depth} />
            <Stat label="ops" value={verified.objective.total_ops} />
            <Stat label="muls" value={verified.objective.num_muls} />
          </>
        )}
        {measured?.execution_time_ms != null && (
          <Stat label="time (ms)" value={measured.execution_time_ms} />
        )}
        {measured?.remaining_noise_budget != null && (
          <Stat label="noise" value={measured.remaining_noise_budget} />
        )}
        {measureError && (
          <span className="rounded border border-rose-500/30 bg-rose-500/5 px-1 font-mono text-[9px] text-rose-500">
            exec error: {measureError.slice(0, 80)}
          </span>
        )}
      </div>
      {verified.notes && (
        <div className="mt-1 text-[10px] italic text-muted-foreground">{verified.notes}</div>
      )}
    </div>
  );
}

function SelectionBanner({
  selection,
}: {
  selection: {
    choiceIndex: number;
    chosenExpression: string;
    rationale: string;
    error?: string;
  };
}) {
  return (
    <Card className="border-primary/30 bg-primary/5 p-3 text-xs">
      <div className="mb-1 flex items-center gap-2">
        <ShieldCheckIcon className="size-4 text-primary" />
        <span className="font-medium">Selection</span>
        <span className="font-mono text-[10px] text-muted-foreground">
          choice_index={selection.choiceIndex}
        </span>
      </div>
      <pre className="overflow-x-auto rounded bg-muted/40 p-2 font-mono text-[11px]">
        {selection.chosenExpression}
      </pre>
      <div className="mt-1 text-[11px] text-muted-foreground">{selection.rationale}</div>
      {selection.error && (
        <div className="mt-1 rounded border border-rose-500/30 bg-rose-500/5 p-1 text-[10px] text-rose-500">
          selector: {selection.error}
        </div>
      )}
    </Card>
  );
}

function StatusBadge({ status }: { status: StreamStatus }) {
  const colorMap: Record<StreamStatus, string> = {
    idle: "border-muted-foreground/30 text-muted-foreground",
    connecting: "border-sky-500/40 text-sky-500",
    thinking: "border-amber-500/40 text-amber-500",
    streaming: "border-emerald-500/40 text-emerald-500",
    completed: "border-emerald-500/40 text-emerald-500",
    cancelled: "border-amber-500/40 text-amber-500",
    error: "border-rose-500/40 text-rose-500",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded border px-1.5 py-0 font-mono text-[10px]",
        colorMap[status],
      )}
    >
      <ClockIcon
        className={cn(
          "size-3",
          (status === "connecting" || status === "streaming") && "animate-spin",
        )}
      />
      <span>{status}</span>
    </span>
  );
}

function VerifyTag({ label, ok }: { label: string; ok: boolean | null | undefined }) {
  if (ok == null) {
    return (
      <span className="rounded border border-muted-foreground/30 px-1 font-mono text-[9px] text-muted-foreground">
        {label}?
      </span>
    );
  }
  return (
    <span
      className={cn(
        "inline-flex items-center gap-0.5 rounded border px-1 py-0 font-mono text-[9px]",
        ok ? "border-emerald-500/40 text-emerald-500" : "border-rose-500/40 text-rose-500",
      )}
    >
      {ok ? <ShieldCheckIcon className="size-2.5" /> : <ShieldXIcon className="size-2.5" />}
      {label}
    </span>
  );
}

function Stat({ label, value }: { label: string; value: number | undefined }) {
  if (value == null) return null;
  return (
    <span className="rounded border border-muted-foreground/30 bg-background/40 px-1 py-0 font-mono text-[10px] text-muted-foreground">
      {label}={value}
    </span>
  );
}
