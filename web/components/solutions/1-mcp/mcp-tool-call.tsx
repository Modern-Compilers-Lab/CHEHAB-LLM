"use client";

import { useState } from "react";
import { WrenchIcon, ChevronRightIcon } from "lucide-react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

interface McpToolCallProps {
  tool: string;
  args?: Record<string, unknown>;
  result?: unknown;
  status?: "pending" | "success" | "error";
}

export function McpToolCall({ tool, args, result, status = "success" }: McpToolCallProps) {
  const [open, setOpen] = useState(false);
  return (
    <Collapsible open={open} onOpenChange={setOpen} className="rounded-md border bg-muted/30 font-mono text-xs">
      <CollapsibleTrigger className="flex w-full items-center gap-2 px-3 py-2 text-left hover:bg-muted/50">
        <ChevronRightIcon className={cn("size-3 transition-transform", open && "rotate-90")} />
        <WrenchIcon className="size-3 text-primary" />
        <span className="font-medium">{tool}</span>
        <span
          className={cn(
            "ml-auto size-1.5 rounded-full",
            status === "success" && "bg-emerald-500",
            status === "error" && "bg-rose-500",
            status === "pending" && "animate-pulse bg-amber-500",
          )}
        />
      </CollapsibleTrigger>
      <CollapsibleContent className="border-t px-3 py-2 text-[11px]">
        {args && (
          <>
            <div className="mb-1 text-muted-foreground">inputs</div>
            <pre className="mb-2 max-h-60 overflow-auto whitespace-pre-wrap break-all rounded bg-background p-2">
              {JSON.stringify(args, null, 2)}
            </pre>
          </>
        )}
        {result !== undefined && (
          <>
            <div className="mb-1 text-muted-foreground">output</div>
            <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-all rounded bg-background p-2">
              {typeof result === "string" ? result : JSON.stringify(result, null, 2)}
            </pre>
          </>
        )}
      </CollapsibleContent>
    </Collapsible>
  );
}
