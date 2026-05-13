"use client";

import { useEffect, useState } from "react";
import {
  BrainIcon,
  CheckIcon,
  ChevronDownIcon,
  HelpCircleIcon,
  LoaderCircleIcon,
  TerminalIcon,
  WrenchIcon,
  XIcon,
} from "lucide-react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

interface ToolCallStepProps {
  index: number;
  tool: string;
  elapsedMs?: number | null;
  inputs?: Record<string, unknown>;
  output?: unknown;
  error?: string | null;
  pending?: boolean;
  animateIn?: boolean;
  /** When true, override the local open state to expand this step. */
  forceOpen?: boolean;
}

const TOOL_ICON: Record<string, typeof WrenchIcon> = {
  parse_sexpr: BrainIcon,
  validate_chehab: CheckIcon,
  compute_metrics: BrainIcon,
  weighted_proxy_cost: BrainIcon,
  verify_equivalence: CheckIcon,
  run_veclang_expression: TerminalIcon,
  run_veclang_expression_repeated: TerminalIcon,
};

export function ToolCallStep({
  index,
  tool,
  elapsedMs,
  inputs,
  output,
  error,
  pending,
  animateIn,
  forceOpen,
}: ToolCallStepProps) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (forceOpen !== undefined) setOpen(forceOpen);
  }, [forceOpen]);
  const Icon = TOOL_ICON[tool] ?? WrenchIcon;
  const status: "ok" | "error" | "pending" | "unknown" =
    pending ? "pending" : error ? "error" : output !== undefined ? "ok" : "unknown";

  const accentClass = {
    ok: "border-l-emerald-500/50",
    error: "border-l-rose-500/50",
    pending: "border-l-sky-400/50",
    unknown: "border-l-border/50",
  }[status];

  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className={cn(
        "rounded-r-md border border-l-2 bg-card text-xs transition-colors",
        animateIn && "animate-in slide-in-from-left-2 fade-in duration-300",
        accentClass,
        status === "error" && "bg-rose-500/5",
      )}
    >
      <CollapsibleTrigger className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left hover:bg-muted/20">
        <span className="w-5 font-mono text-[9px] text-muted-foreground/40 tabular-nums">
          {String(index + 1).padStart(2, "0")}
        </span>
        <Icon
          className={cn(
            "size-3.5 shrink-0",
            status === "pending" ? "animate-pulse text-sky-400" : "text-primary/60",
          )}
        />
        <span className="flex-1 truncate font-mono text-[11px] font-medium">{tool}</span>
        {elapsedMs != null && (
          <span className="font-mono text-[9px] text-muted-foreground/50 tabular-nums">
            {elapsedMs < 1000 ? `${elapsedMs.toFixed(0)}ms` : `${(elapsedMs / 1000).toFixed(2)}s`}
          </span>
        )}
        <span className="shrink-0">
          {status === "ok" && <CheckIcon className="size-3 text-emerald-500" />}
          {status === "error" && <XIcon className="size-3 text-rose-500" />}
          {status === "pending" && (
            <LoaderCircleIcon className="size-3.5 animate-spin text-sky-400" />
          )}
          {status === "unknown" && (
            <HelpCircleIcon className="size-3 text-muted-foreground/30" />
          )}
        </span>
        <ChevronDownIcon
          className={cn(
            "size-3 text-muted-foreground/30 transition-transform",
            open && "-rotate-180",
          )}
        />
      </CollapsibleTrigger>
      <CollapsibleContent className="border-t px-3 py-2 font-mono text-[10px]">
        {inputs && Object.keys(inputs).length > 0 && (
          <div className="mb-2">
            <div className="mb-1 text-[9px] uppercase tracking-wider text-muted-foreground/50">
              Input
            </div>
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-all rounded bg-muted/30 p-2 leading-relaxed">
              {JSON.stringify(inputs, null, 2)}
            </pre>
          </div>
        )}
        {error && (
          <div className="mb-2">
            <div className="mb-1 text-[9px] uppercase tracking-wider text-rose-500/70">Error</div>
            <pre className="whitespace-pre-wrap rounded bg-rose-500/10 p-2 text-rose-500">
              {error}
            </pre>
          </div>
        )}
        {output !== undefined && (
          <div>
            <div className="mb-1 text-[9px] uppercase tracking-wider text-muted-foreground/50">
              Output
            </div>
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-all rounded bg-muted/30 p-2 leading-relaxed">
              {typeof output === "string" ? output : JSON.stringify(output, null, 2)}
            </pre>
          </div>
        )}
      </CollapsibleContent>
    </Collapsible>
  );
}
