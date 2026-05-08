"use client";

import { useEffect, useState } from "react";
import { CopyIcon, CheckIcon, ChevronRightIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { highlight, prettyPrint, summarize, type HighlightedToken } from "@/lib/veclang";
import { cn } from "@/lib/utils";

interface ExpressionDisplayProps {
  expression: string;
  label?: string;
  className?: string;
  wrap?: boolean;
  /** Initial expanded state when uncontrolled. Defaults to false (collapsed
   * to a one-line head summary) so step lists stay scannable. */
  defaultExpanded?: boolean;
  /** Controlled expanded state. When provided, internal state syncs to this
   * on change so a parent toggle can flip many cards at once. */
  expanded?: boolean;
  onExpandedChange?: (expanded: boolean) => void;
}

const KIND_CLASS: Record<HighlightedToken["kind"], string> = {
  paren: "text-muted-foreground",
  "vec-op": "text-emerald-500 font-semibold",
  "arith-op": "text-sky-500 font-semibold",
  number: "text-amber-500",
  variable: "text-foreground",
  whitespace: "",
};

export function ExpressionDisplay({
  expression,
  label,
  className,
  wrap = true,
  defaultExpanded = false,
  expanded: controlledExpanded,
  onExpandedChange,
}: ExpressionDisplayProps) {
  const [copied, setCopied] = useState(false);
  const [internalExpanded, setInternalExpanded] = useState(defaultExpanded);
  // Sync to a controlling parent (e.g. global "expand all" toggle) without
  // forcing it to be fully controlled — local toggles still work after.
  useEffect(() => {
    if (controlledExpanded !== undefined) setInternalExpanded(controlledExpanded);
  }, [controlledExpanded]);

  const expanded = internalExpanded;
  const setExpanded = (next: boolean) => {
    setInternalExpanded(next);
    onExpandedChange?.(next);
  };

  const copy = async () => {
    await navigator.clipboard.writeText(expression);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const rendered = expanded ? prettyPrint(expression) : summarize(expression);
  const tokens = highlight(rendered);

  return (
    <div className={cn("rounded-md border bg-muted/40 text-sm", className)}>
      <div className="flex items-center justify-between gap-2 border-b px-2 py-1 text-xs font-medium text-muted-foreground">
        <button
          type="button"
          onClick={() => setExpanded(!expanded)}
          className="flex min-w-0 flex-1 items-center gap-1.5 text-left hover:text-foreground"
        >
          <ChevronRightIcon
            className={cn("size-3 shrink-0 transition-transform", expanded && "rotate-90")}
          />
          {label && <span className="truncate">{label}</span>}
        </button>
        <Button variant="ghost" size="sm" className="h-6 gap-1 px-2 text-xs" onClick={copy}>
          {copied ? <CheckIcon className="size-3" /> : <CopyIcon className="size-3" />}
          {copied ? "Copied" : "Copy"}
        </Button>
      </div>
      <pre
        className={cn(
          "font-mono text-xs leading-relaxed p-3 overflow-x-auto",
          // In collapsed mode we want the single line to truncate cleanly,
          // not wrap to two — so the card stays one row tall.
          expanded ? wrap && "whitespace-pre-wrap break-all" : "whitespace-pre",
        )}
      >
        <code>
          {tokens.map((t, i) => (
            <span key={i} className={KIND_CLASS[t.kind]}>
              {t.text}
            </span>
          ))}
        </code>
      </pre>
    </div>
  );
}
