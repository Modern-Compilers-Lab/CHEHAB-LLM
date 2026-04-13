"use client";

import { useState } from "react";
import {
  BrainIcon,
  CheckIcon,
  ChevronRightIcon,
  HelpCircleIcon,
  TerminalIcon,
  WrenchIcon,
  XIcon,
} from "lucide-react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

interface ToolCallStepProps {
  index: number;
  tool: string;
  elapsedMs?: number;
  inputs?: Record<string, unknown>;
  output?: unknown;
  error?: string | null;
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

export function ToolCallStep({ index, tool, elapsedMs, inputs, output, error }: ToolCallStepProps) {
  const [open, setOpen] = useState(false);
  const Icon = TOOL_ICON[tool] ?? WrenchIcon;
  const status: "ok" | "error" | "unknown" = error ? "error" : output !== undefined ? "ok" : "unknown";

  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className={cn(
        "rounded-md border bg-card text-xs",
        status === "error" && "border-rose-500/40 bg-rose-500/5",
      )}
    >
      <CollapsibleTrigger className="flex w-full items-center gap-2 px-3 py-2 text-left hover:bg-muted/30">
        <ChevronRightIcon className={cn("size-3 transition-transform", open && "rotate-90")} />
        <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
          {String(index + 1).padStart(3, "0")}
        </span>
        <Icon className="size-3.5 shrink-0 text-primary" />
        <span className="font-mono">{tool}</span>
        {elapsedMs != null && (
          <span className="ml-auto font-mono text-[10px] text-muted-foreground tabular-nums">
            {elapsedMs < 1000 ? `${elapsedMs.toFixed(0)}ms` : `${(elapsedMs / 1000).toFixed(2)}s`}
          </span>
        )}
        <span className="shrink-0">
          {status === "ok" && <CheckIcon className="size-3 text-emerald-500" />}
          {status === "error" && <XIcon className="size-3 text-rose-500" />}
          {status === "unknown" && <HelpCircleIcon className="size-3 text-muted-foreground" />}
        </span>
      </CollapsibleTrigger>
      <CollapsibleContent className="border-t px-3 py-2 font-mono text-[11px]">
        {inputs && Object.keys(inputs).length > 0 && (
          <>
            <div className="mb-1 text-muted-foreground">inputs</div>
            <pre className="mb-2 max-h-48 overflow-auto whitespace-pre-wrap break-all rounded bg-background p-2">
              {JSON.stringify(inputs, null, 2)}
            </pre>
          </>
        )}
        {error && (
          <>
            <div className="mb-1 text-rose-500">error</div>
            <pre className="mb-2 whitespace-pre-wrap rounded bg-rose-500/10 p-2">{error}</pre>
          </>
        )}
        {output !== undefined && (
          <>
            <div className="mb-1 text-muted-foreground">output</div>
            <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-all rounded bg-background p-2">
              {typeof output === "string" ? output : JSON.stringify(output, null, 2)}
            </pre>
          </>
        )}
      </CollapsibleContent>
    </Collapsible>
  );
}
