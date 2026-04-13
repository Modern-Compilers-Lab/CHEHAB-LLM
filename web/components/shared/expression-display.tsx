"use client";

import { useState } from "react";
import { CopyIcon, CheckIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { highlight, type HighlightedToken } from "@/lib/veclang";
import { cn } from "@/lib/utils";

interface ExpressionDisplayProps {
  expression: string;
  label?: string;
  className?: string;
  wrap?: boolean;
}

const KIND_CLASS: Record<HighlightedToken["kind"], string> = {
  paren: "text-muted-foreground",
  "vec-op": "text-emerald-500 font-semibold",
  "arith-op": "text-sky-500 font-semibold",
  number: "text-amber-500",
  variable: "text-foreground",
  whitespace: "",
};

export function ExpressionDisplay({ expression, label, className, wrap = true }: ExpressionDisplayProps) {
  const [copied, setCopied] = useState(false);
  const tokens = highlight(expression);

  const copy = async () => {
    await navigator.clipboard.writeText(expression);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className={cn("rounded-md border bg-muted/40 text-sm", className)}>
      {label && (
        <div className="flex items-center justify-between border-b px-3 py-1.5 text-xs font-medium text-muted-foreground">
          <span>{label}</span>
          <Button variant="ghost" size="sm" className="h-6 gap-1 px-2 text-xs" onClick={copy}>
            {copied ? <CheckIcon className="size-3" /> : <CopyIcon className="size-3" />}
            {copied ? "Copied" : "Copy"}
          </Button>
        </div>
      )}
      <pre
        className={cn(
          "font-mono text-xs leading-relaxed p-3 overflow-x-auto",
          wrap && "whitespace-pre-wrap break-all",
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
