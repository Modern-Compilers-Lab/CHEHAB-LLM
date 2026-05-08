"use client";

import {
  ArrowRightIcon,
  CheckIcon,
  HelpCircleIcon,
  RouteIcon,
  XCircleIcon,
} from "lucide-react";
import { cn } from "@/lib/utils";

/**
 * Ephemeral routing indicator shown by the orchestrator path between the
 * user's free-text submit and the moment the chosen specialist takes over.
 *
 * Lifecycle (driven by the parent):
 *   - ``deciding``: pulsing "Routing your request…" while we wait for
 *     ``/api/agent/classify``.
 *   - ``decided``: a short slide-in "Routed to <target>" confirmation. The
 *     parent unmounts this component after a brief dwell so the answer stream
 *     (or the dispatched form) can take over without leftover chrome.
 *
 * Both states animate, but only the live state should be on screen at any
 * given moment — the parent controls when to swap and when to disappear.
 */
export type RoutingStage =
  | { kind: "deciding" }
  | { kind: "decided"; targetLabel: string; tone?: "success" | "neutral" }
  | { kind: "clarify" }
  | { kind: "refused" };

interface RoutingProgressProps {
  stage: RoutingStage;
  className?: string;
}

export function RoutingProgress({ stage, className }: RoutingProgressProps) {
  return (
    <div
      className={cn(
        "rounded-md border bg-card/50 px-3 py-2 text-[11px]",
        className,
      )}
    >
      {stage.kind === "deciding" && <DecidingRow />}
      {stage.kind === "decided" && (
        <DecidedRow targetLabel={stage.targetLabel} tone={stage.tone ?? "success"} />
      )}
      {stage.kind === "clarify" && <ClarifyRow />}
      {stage.kind === "refused" && <RefusedRow />}
    </div>
  );
}

function DecidingRow() {
  return (
    <div className="flex items-center gap-2 animate-in fade-in duration-200">
      <RouteIcon className="size-3.5 animate-pulse text-sky-400" />
      <span className="animate-pulse text-muted-foreground">
        Routing your request
      </span>
      <DotsAnimation />
    </div>
  );
}

function DecidedRow({
  targetLabel,
  tone,
}: {
  targetLabel: string;
  tone: "success" | "neutral";
}) {
  return (
    <div className="flex items-center gap-2 animate-in fade-in slide-in-from-left-2 duration-300">
      <CheckIcon
        className={cn(
          "size-3.5",
          tone === "success" ? "text-emerald-500" : "text-muted-foreground",
        )}
      />
      <span className="text-muted-foreground">Routed to</span>
      <span className="font-medium">{targetLabel}</span>
      <ArrowRightIcon className="size-3 text-muted-foreground/50 animate-in slide-in-from-left-1 duration-500" />
    </div>
  );
}

function ClarifyRow() {
  return (
    <div className="flex items-center gap-2 animate-in fade-in slide-in-from-left-2 duration-300">
      <HelpCircleIcon className="size-3.5 text-amber-500" />
      <span className="text-muted-foreground">Need clarification first</span>
    </div>
  );
}

function RefusedRow() {
  return (
    <div className="flex items-center gap-2 animate-in fade-in slide-in-from-left-2 duration-300">
      <XCircleIcon className="size-3.5 text-rose-500" />
      <span className="text-muted-foreground">Request refused</span>
    </div>
  );
}

function DotsAnimation() {
  return (
    <span className="inline-flex gap-0.5">
      {[0, 0.15, 0.3].map((d, i) => (
        <span
          key={i}
          className="size-1 animate-bounce rounded-full bg-muted-foreground/60"
          style={{ animationDelay: `-${d}s` }}
        />
      ))}
    </span>
  );
}

/**
 * Map orchestrator decision targets to user-facing labels for the
 * "Routed to <X>" line.
 */
export const ROUTING_TARGET_LABELS: Record<string, string> = {
  explainer: "Explainer",
  dsl_proposer: "DSL proposer",
  veclang_proposer: "VecLang proposer",
  veclang_optimizer: "VecLang optimizer",
  config_proposer: "Config proposer",
};
