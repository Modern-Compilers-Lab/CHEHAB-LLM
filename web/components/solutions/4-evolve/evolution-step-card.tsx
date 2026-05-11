"use client";

/**
 * Detailed renderer for a single FHE-Evolve iteration. Replaces the
 * one-line "iter N · island X · mutation_type · model" tool message with
 * a card that surfaces parent/child cost, improvement delta, mutation
 * metadata, and any meta-LLM signal the trace carries (model_used,
 * mode_context, temperature, retries, prompt/response sizes, evaluation
 * timing).
 */

import { useState } from "react";
import { ChevronRightIcon, ChevronDownIcon } from "lucide-react";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { EvolutionTraceEntry } from "@/lib/types";
import { formatNumber } from "@/lib/format";

interface EvolutionStepCardProps {
  entry: EvolutionTraceEntry;
}

export function EvolutionStepCard({ entry }: EvolutionStepCardProps) {
  const [open, setOpen] = useState(false);
  const m = (entry.metadata ?? {}) as Record<string, unknown>;
  const parent = entry.parent_metrics as Record<string, unknown> | undefined;
  const child = entry.child_metrics as Record<string, unknown> | undefined;
  const delta = (entry as { improvement_delta?: Record<string, unknown> }).improvement_delta;

  const parentScore = (parent?.combined_score as number | undefined) ?? null;
  const childScore = (child?.combined_score as number | undefined) ?? null;
  const childErr = child?.error as string | undefined;
  const accepted = (m.accepted as boolean | undefined) ?? false;
  const mutationType = (m.mutation_type as string | undefined) ?? "?";
  const modelUsed = (m.model_used as string | undefined) ?? "?";
  const island = (entry as { island_id?: number }).island_id;
  const generation = (entry as { generation?: number }).generation;
  const llmGen = m.llm_generation_time as number | undefined;
  const evalTime = m.evaluation_time as number | undefined;
  const promptChars = m.prompt_chars as number | undefined;
  const responseChars = m.response_chars as number | undefined;
  const parentLen = m.parent_code_len as number | undefined;
  const childLen = m.child_code_len as number | undefined;
  const temperature = m.temperature as number | undefined;
  const exploration = m.exploration_intensity as number | undefined;
  const modeContext = m.mode_context as string | undefined;
  const retries = m.retries_used as number | undefined;
  const targetIsland = m.target_island as number | undefined;
  const parentIsland = m.parent_island as number | undefined;

  const status: "accepted" | "rejected" | "failed" =
    childErr != null
      ? "failed"
      : accepted
        ? "accepted"
        : "rejected";

  const statusColor = {
    accepted: "border-emerald-500/30 bg-emerald-500/5 text-emerald-500",
    rejected: "border-amber-500/30 bg-amber-500/5 text-amber-600",
    failed: "border-rose-500/30 bg-rose-500/5 text-rose-500",
  }[status];

  const deltaScore =
    typeof delta?.combined_score === "number" ? (delta.combined_score as number) : null;

  return (
    <Card className="w-full p-2.5 text-xs">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-2 text-left"
      >
        {open ? (
          <ChevronDownIcon className="size-3 text-muted-foreground" />
        ) : (
          <ChevronRightIcon className="size-3 text-muted-foreground" />
        )}
        <span className="font-mono tabular-nums text-[11px] text-muted-foreground">
          iter {entry.iteration}
        </span>
        {island != null && (
          <span className="font-mono text-[10px] text-muted-foreground">
            island {island}
            {targetIsland != null && targetIsland !== island && ` ← ${parentIsland ?? "?"}`}
          </span>
        )}
        <span className="rounded border border-border/60 px-1.5 py-0 font-mono text-[10px] text-muted-foreground">
          {mutationType}
        </span>
        {/* Meta-LLM mode badge: the v2 ablations carry the meta-LLM phase in
            ``metadata.mode_context`` (exploration, exploitation, breakthrough,
            reflection, skill-memory, etc.). Surface it next to the mutation
            type so the user can tell which meta-LLM phase produced this step. */}
        {modeContext && (
          <span
            className={cn(
              "rounded border px-1.5 py-0 font-mono text-[10px]",
              modeContext === "breakthrough"
                ? "border-amber-500/40 bg-amber-500/10 text-amber-600"
                : modeContext === "exploitation"
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-600"
                  : modeContext === "reflection"
                    ? "border-sky-500/40 bg-sky-500/10 text-sky-600"
                    : modeContext === "skill_memory" || modeContext === "stagnation"
                      ? "border-violet-500/40 bg-violet-500/10 text-violet-600"
                      : "border-border/60 text-muted-foreground",
            )}
          >
            {modeContext}
          </span>
        )}
        <span className="truncate font-mono text-[10px] text-muted-foreground">
          {modelUsed}
        </span>
        <span className={cn("ml-auto rounded border px-1.5 py-0 text-[10px]", statusColor)}>
          {status}
        </span>
        {parentScore != null && childScore != null && (
          <span className="font-mono tabular-nums text-[11px]">
            {formatNumber(parentScore, 1)} → {formatNumber(childScore, 1)}
            {deltaScore != null && (
              <span
                className={cn(
                  "ml-1 text-[10px]",
                  deltaScore > 0
                    ? "text-emerald-500"
                    : deltaScore < 0
                      ? "text-rose-500"
                      : "text-muted-foreground",
                )}
              >
                ({deltaScore > 0 ? "+" : ""}
                {formatNumber(deltaScore, 1)})
              </span>
            )}
          </span>
        )}
      </button>

      {open && (
        <div className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 border-t pt-2 text-[10px]">
          {modeContext && <Field label="Mode" value={modeContext} />}
          {generation != null && <Field label="Generation" value={String(generation)} />}
          {temperature != null && (
            <Field label="Temperature" value={formatNumber(temperature, 3)} />
          )}
          {exploration != null && (
            <Field label="Exploration" value={formatNumber(exploration, 3)} />
          )}
          {retries != null && retries > 0 && (
            <Field label="Retries" value={String(retries)} />
          )}
          {llmGen != null && (
            <Field label="LLM gen (s)" value={formatNumber(llmGen, 1)} />
          )}
          {evalTime != null && (
            <Field label="Eval (s)" value={formatNumber(evalTime, 3)} />
          )}
          {promptChars != null && (
            <Field label="Prompt" value={`${promptChars} chars`} />
          )}
          {responseChars != null && (
            <Field label="Response" value={`${responseChars} chars`} />
          )}
          {parentLen != null && childLen != null && (
            <Field label="Code" value={`${parentLen} → ${childLen} chars`} />
          )}
          {parent?.raw_weighted_cost != null && child?.raw_weighted_cost != null && (
            <Field
              label="Weighted cost"
              value={`${formatNumber(parent.raw_weighted_cost as number, 1)} → ${formatNumber(child.raw_weighted_cost as number, 1)}`}
            />
          )}
          {parent?.raw_total_ops != null && child?.raw_total_ops != null && (
            <Field
              label="Total ops"
              value={`${formatNumber(parent.raw_total_ops as number, 0)} → ${formatNumber(child.raw_total_ops as number, 0)}`}
            />
          )}
          {childErr && (
            <div className="col-span-2 rounded border border-rose-500/30 bg-rose-500/5 px-2 py-1 font-mono text-rose-500">
              {childErr}
            </div>
          )}
        </div>
      )}
    </Card>
  );
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-mono tabular-nums">{value}</span>
    </div>
  );
}
