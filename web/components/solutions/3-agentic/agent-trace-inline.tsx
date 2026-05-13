"use client";

import { useEffect, useRef, useState } from "react";
import { BrainIcon, CheckCircle2Icon, ChevronDownIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { ToolCallStep } from "./tool-call-step";
import type { AgenticToolTraceEntry } from "@/lib/types";

interface AgentTraceInlineProps {
  entries: AgenticToolTraceEntry[];
  isPlaying: boolean;
  isDone: boolean;
  think?: string | null;
  expandAll?: boolean;
}

export function AgentTraceInline({ entries, isPlaying, isDone, think, expandAll }: AgentTraceInlineProps) {
  const showThinkingIndicator = isPlaying && entries.length === 0;

  return (
    <div className="flex flex-col gap-2 py-0.5">
      {showThinkingIndicator && <ThinkingPulse />}

      <div className="flex flex-col gap-1">
        {entries.map((entry, i) => (
          <ToolCallStep
            key={i}
            index={i}
            tool={entry.tool}
            elapsedMs={entry.elapsed_ms}
            inputs={entry.inputs}
            output={entry.output}
            error={entry.error}
            animateIn
            forceOpen={expandAll}
          />
        ))}
      </div>

      {isPlaying && entries.length > 0 && <ThinkingPulse />}

      {isDone && entries.length > 0 && (
        <div className="flex items-center gap-1.5 pt-0.5 text-[11px] text-emerald-500">
          <CheckCircle2Icon className="size-3" />
          <span>
            Done · {entries.length} tool call{entries.length !== 1 ? "s" : ""}
          </span>
        </div>
      )}

      {isDone && think && (
        <ThinkStreamBlock text={think.replace(/^<think>\n?/, "").replace(/\n?<\/think>$/, "")} />
      )}
    </div>
  );
}

function ThinkStreamBlock({ text }: { text: string }) {
  const [revealed, setRevealed] = useState(0);
  const [open, setOpen] = useState(true);
  const endRef = useRef<HTMLDivElement>(null);
  const isStreaming = revealed < text.length;

  useEffect(() => {
    if (!isStreaming) return;
    const id = setInterval(() => {
      setRevealed((prev) => Math.min(prev + 35, text.length));
    }, 50);
    return () => clearInterval(id);
  }, [isStreaming, text.length]);

  useEffect(() => {
    if (!open || !isStreaming) return;
    // Scroll only the inner max-h-64 container, not outer ancestors.
    // scrollIntoView with smooth behaviour chases a moving element and
    // inadvertently drags the outer ChatPanel viewport down.
    const container = endRef.current?.parentElement as HTMLElement | null;
    if (container) container.scrollTop = container.scrollHeight;
  }, [revealed, open, isStreaming]);

  return (
    <div className="animate-in fade-in slide-in-from-bottom-1 duration-500 rounded-md border border-amber-500/20 bg-amber-500/5">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left hover:bg-amber-500/5"
      >
        <BrainIcon
          className={cn("size-3 text-amber-500/70", isStreaming && "animate-pulse")}
        />
        <span className="text-[9px] font-medium uppercase tracking-wider text-amber-600/70 dark:text-amber-400/70">
          Agent Reasoning
        </span>
        <span className="ml-auto font-mono text-[9px] text-muted-foreground/40">
          {isStreaming ? `${revealed} / ${text.length} chars` : `${text.length} chars`}
        </span>
        <ChevronDownIcon
          className={cn(
            "size-3 text-muted-foreground/30 transition-transform",
            open && "-rotate-180",
          )}
        />
      </button>
      {open && (
        <div className="max-h-64 overflow-y-auto border-t border-amber-500/10 px-2.5 py-2 font-mono text-[10px] leading-relaxed text-muted-foreground/70">
          <div className="whitespace-pre-wrap">
            {text.slice(0, revealed)}
            {isStreaming && (
              <span className="ml-0.5 inline-block h-[12px] w-[2px] translate-y-[1px] animate-[pulse_0.8s_ease-in-out_infinite] bg-amber-500/70" />
            )}
          </div>
          <div ref={endRef} />
        </div>
      )}
    </div>
  );
}

function ThinkingPulse() {
  return (
    <div className="flex items-center gap-2 py-1 text-[11px] text-amber-500/80">
      <BrainIcon className="size-3.5 animate-pulse" />
      <span>Thinking</span>
      <span className="flex gap-0.5">
        {["-0.3s", "-0.15s", "0s"].map((delay, i) => (
          <span
            key={i}
            className="size-1 animate-bounce rounded-full bg-amber-500/70"
            style={{ animationDelay: delay }}
          />
        ))}
      </span>
    </div>
  );
}
