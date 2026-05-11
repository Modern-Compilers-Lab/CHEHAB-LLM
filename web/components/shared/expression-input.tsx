"use client";

import { ArrowUpIcon, SquareIcon } from "lucide-react";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

interface ExpressionInputProps {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  onStop?: () => void;
  isRunning?: boolean;
  disabled?: boolean;
  placeholder?: string;
  className?: string;
}

export function ExpressionInput({
  value,
  onChange,
  onSubmit,
  onStop,
  isRunning = false,
  disabled,
  placeholder = "Paste a VecLang expression, e.g. (Vec (+ (* o3 …)))",
  className,
}: ExpressionInputProps) {
  const canSubmit = !disabled && !isRunning && !!value.trim();

  return (
    <div className={cn("relative", className)}>
      <Textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        rows={2}
        className="resize-none rounded-2xl border bg-muted/40 pr-12 pb-10 font-mono text-xs leading-relaxed placeholder:text-muted-foreground/50 focus-visible:ring-1"
        disabled={disabled || isRunning}
        onKeyDown={(e) => {
          // Enter submits, Shift+Enter inserts a newline. Ctrl/Cmd+Enter
          // also still submits for users with that muscle memory.
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (canSubmit) onSubmit();
          }
        }}
      />
      {isRunning ? (
        <button
          type="button"
          onClick={onStop}
          aria-label="Stop"
          className="absolute bottom-2.5 right-2.5 flex size-7 items-center justify-center rounded-full bg-foreground text-background transition-all hover:opacity-80 active:scale-95"
        >
          <SquareIcon className="size-3" fill="currentColor" strokeWidth={0} />
        </button>
      ) : (
        <button
          type="button"
          onClick={onSubmit}
          disabled={!canSubmit}
          aria-label="Run"
          className={cn(
            "absolute bottom-2.5 right-2.5 flex size-7 items-center justify-center rounded-full transition-all",
            canSubmit
              ? "bg-foreground text-background hover:opacity-80 active:scale-95"
              : "bg-muted-foreground/20 text-muted-foreground/40 cursor-not-allowed",
          )}
        >
          <ArrowUpIcon className="size-3.5" strokeWidth={2.5} />
        </button>
      )}
    </div>
  );
}
