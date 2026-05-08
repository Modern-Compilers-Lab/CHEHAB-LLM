"use client";

import { Fragment, useState } from "react";
import {
  BookOpenIcon,
  BrainIcon,
  CheckCircle2Icon,
  ChevronDownIcon,
  Loader2Icon,
  PlayIcon,
  StopCircleIcon,
  TerminalIcon,
  WrenchIcon,
  CheckIcon,
  XCircleIcon,
  XIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { StreamStatus, ToolCallRecord } from "@/lib/hooks/use-agent-stream";
import { useTypewriter } from "@/lib/hooks/use-typewriter";
import { Markdown } from "@/components/shared/markdown";

interface StreamingAnswerProps {
  status: StreamStatus;
  answer: string;
  thinking: string;
  toolCalls: ToolCallRecord[];
  errorMessage: string | null;
  onStop: () => void;
  /** True once any thinking deltas have arrived in this run. Surfaces a
   *  "Thinking model" badge and keeps the section visible even while the
   *  thinking buffer has reset between tool calls. */
  hasThinking?: boolean;
  /** When the underlying provider exposed a resumable session id, surface a
   *  Continue button in the error block so the user can resume work. */
  canResume?: boolean;
  onResume?: () => void;
}

export function StreamingAnswer({
  status,
  answer,
  thinking,
  toolCalls,
  errorMessage,
  onStop,
  hasThinking,
  canResume,
  onResume,
}: StreamingAnswerProps) {
  const isActive =
    status === "connecting" || status === "thinking" || status === "streaming";
  const isDone = status === "completed" || status === "cancelled" || status === "error";

  return (
    <div className="flex flex-col gap-2">
      <StatusBar
        status={status}
        onStop={onStop}
        isActive={isActive}
        toolCount={toolCalls.length}
        hasThinking={Boolean(hasThinking)}
      />

      {errorMessage && (
        <div className="rounded-md border border-rose-500/30 bg-rose-500/5 p-3 text-[11px] text-rose-500">
          <div className="mb-1 flex items-center gap-2 font-medium">
            <XCircleIcon className="size-3.5" />
            <span>Stream error</span>
            {canResume && onResume && (
              <Button
                variant="outline"
                size="sm"
                onClick={onResume}
                className="ml-auto h-6 gap-1 border-rose-500/40 px-2 text-[10px] text-rose-600 hover:bg-rose-500/10 dark:text-rose-300"
              >
                <PlayIcon className="size-3" />
                Continue
              </Button>
            )}
          </div>
          <pre className="whitespace-pre-wrap font-mono text-[10px]">{errorMessage}</pre>
          {canResume && (
            <div className="mt-1 text-[10px] text-rose-500/70">
              Provider session is resumable — Continue picks up where the run stopped.
            </div>
          )}
        </div>
      )}

      {/* Pre-first-tool thinking (no tool calls yet but model is reasoning) */}
      {toolCalls.length === 0 && thinking && (
        <ThinkingSegment thinking={thinking} isLive={isActive} />
      )}

      {/* Tool calls with their preceding thinking blocks interleaved */}
      {toolCalls.length > 0 && (
        <div className="flex flex-col gap-1">
          {toolCalls.map((tc, i) => (
            <Fragment key={tc.id}>
              {tc.preThinking && (
                <ThinkingSegment thinking={tc.preThinking} isLive={false} />
              )}
              <LiveToolCall call={tc} index={i} />
            </Fragment>
          ))}
          {/* Live thinking after the last completed tool (deciding next action) */}
          {isActive && toolCalls.at(-1)?.status === "completed" && (
            thinking
              ? <ThinkingSegment thinking={thinking} isLive />
              : <PostToolThinking />
          )}
        </div>
      )}

      {/* Answer streams in at the bottom */}
      {(answer || (isDone && !answer && !isActive)) && (
        <AnswerBlock answer={answer} isActive={isActive} status={status} />
      )}
    </div>
  );
}

function StatusBar({
  status,
  onStop,
  isActive,
  toolCount,
  hasThinking,
}: {
  status: StreamStatus;
  onStop: () => void;
  isActive: boolean;
  toolCount: number;
  hasThinking: boolean;
}) {
  const label =
    status === "connecting"
      ? "Connecting…"
      : status === "thinking"
        ? "Thinking…"
        : status === "streaming"
          ? "Generating…"
          : status === "completed"
            ? `Done · ${toolCount} tool call${toolCount !== 1 ? "s" : ""}`
            : status === "cancelled"
              ? "Cancelled"
              : status === "error"
                ? "Error"
                : "";

  const dotColor =
    status === "error"
      ? "bg-rose-500"
      : status === "completed"
        ? "bg-emerald-500"
        : status === "cancelled"
          ? "bg-amber-500"
          : "bg-sky-400";

  return (
    <div className="flex items-center gap-2 pb-0.5">
      <span
        className={cn(
          "size-1.5 rounded-full",
          dotColor,
          isActive && "animate-pulse",
        )}
      />
      <span className="text-[10px] text-muted-foreground">{label}</span>
      {hasThinking && (
        <span
          className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-wider text-amber-600 dark:text-amber-400"
          title="This model exposed its reasoning steps. Expand the Thinking section to read them."
        >
          <BrainIcon className={cn("size-2.5", isActive && "animate-pulse")} />
          Thinking model
        </span>
      )}
      {isActive && (
        <Button
          variant="ghost"
          size="sm"
          onClick={onStop}
          className="ml-auto h-6 gap-1 px-2 text-[10px]"
        >
          <StopCircleIcon className="size-3" />
          Stop
        </Button>
      )}
    </div>
  );
}

function ThinkingSegment({ thinking, isLive }: { thinking: string; isLive: boolean }) {
  const [open, setOpen] = useState(isLive);
  // Typewriter only while live; finalised segments render the full text.
  const displayed = useTypewriter(thinking, isLive);
  const text = isLive ? displayed : thinking;

  return (
    <div className="animate-in fade-in slide-in-from-top-1 duration-300 rounded-md border border-amber-500/20 bg-amber-500/5">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left hover:bg-amber-500/5"
      >
        <BrainIcon
          className={cn("size-3 text-amber-500/70", isLive && "animate-pulse")}
        />
        <span className="text-[9px] font-medium uppercase tracking-wider text-amber-600/70 dark:text-amber-400/70">
          Thinking
        </span>
        <span className="ml-auto font-mono text-[9px] text-muted-foreground/40">
          {thinking.length} chars
        </span>
        <ChevronDownIcon
          className={cn(
            "size-3 text-muted-foreground/30 transition-transform",
            open && "-rotate-180",
          )}
        />
      </button>
      {open && (
        <div className="max-h-48 overflow-y-auto border-t border-amber-500/10 px-2.5 py-2 font-mono text-[10px] leading-relaxed text-muted-foreground/70">
          <div className="whitespace-pre-wrap">{text}</div>
          {isLive && <Cursor />}
        </div>
      )}
    </div>
  );
}

const TOOL_ICONS: Record<string, typeof WrenchIcon> = {
  parse_sexpr: BrainIcon,
  validate_chehab: CheckIcon,
  compute_metrics: BrainIcon,
  weighted_proxy_cost: BrainIcon,
  verify_equivalence: CheckIcon,
  run_veclang_expression: TerminalIcon,
  run_veclang_expression_repeated: TerminalIcon,
};

function LiveToolCall({ call, index }: { call: ToolCallRecord; index: number }) {
  const [open, setOpen] = useState(false);
  const Icon = TOOL_ICONS[call.tool ?? ""] ?? WrenchIcon;

  const accentClass =
    call.status === "completed"
      ? "border-l-emerald-500/50"
      : call.status === "error"
        ? "border-l-rose-500/50"
        : "border-l-sky-400/60";

  return (
    <div
      className={cn(
        "animate-in slide-in-from-left-2 fade-in duration-300 rounded-r-md border border-l-2 bg-card text-[11px]",
        accentClass,
        call.status === "error" && "bg-rose-500/5",
      )}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left hover:bg-muted/20"
      >
        <span className="w-5 font-mono text-[9px] text-muted-foreground/40 tabular-nums">
          {String(index + 1).padStart(2, "0")}
        </span>
        <Icon
          className={cn(
            "size-3.5 shrink-0",
            call.status === "running" ? "animate-pulse text-sky-400" : "text-primary/60",
          )}
        />
        <span className="flex-1 truncate font-mono font-medium">{call.tool ?? "?"}</span>
        <span className="shrink-0">
          {call.status === "running" && (
            <Loader2Icon className="size-3.5 animate-spin text-sky-400" />
          )}
          {call.status === "completed" && <CheckIcon className="size-3 text-emerald-500" />}
          {call.status === "error" && <XIcon className="size-3 text-rose-500" />}
        </span>
        <ChevronDownIcon
          className={cn(
            "size-3 text-muted-foreground/30 transition-transform",
            open && "-rotate-180",
          )}
        />
      </button>
      {open && (
        <div className="border-t px-3 py-2 font-mono text-[10px]">
          {call.args !== undefined && call.args !== null && (
            <div className="mb-2">
              <div className="mb-1 text-[9px] uppercase tracking-wider text-muted-foreground/50">
                Input
              </div>
              <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-all rounded bg-muted/30 p-2 leading-relaxed">
                {typeof call.args === "string" ? call.args : JSON.stringify(call.args, null, 2)}
              </pre>
            </div>
          )}
          {call.error && (
            <div className="mb-2">
              <div className="mb-1 text-[9px] uppercase tracking-wider text-rose-500/70">Error</div>
              <pre className="whitespace-pre-wrap rounded bg-rose-500/10 p-2 text-rose-500">
                {call.error}
              </pre>
            </div>
          )}
          {call.result !== undefined && call.result !== null && (
            <div>
              <div className="mb-1 text-[9px] uppercase tracking-wider text-muted-foreground/50">
                Output
              </div>
              <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-all rounded bg-muted/30 p-2 leading-relaxed">
                {typeof call.result === "string"
                  ? call.result
                  : JSON.stringify(call.result, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function PostToolThinking() {
  return (
    <div className="flex items-center gap-2 px-1 py-1 text-[10px] text-amber-500/70">
      <BrainIcon className="size-3 animate-pulse" />
      <span>Thinking</span>
      <span className="flex gap-0.5">
        {["-0.3s", "-0.15s", "0s"].map((delay, i) => (
          <span
            key={i}
            className="size-1 animate-bounce rounded-full bg-amber-500/60"
            style={{ animationDelay: delay }}
          />
        ))}
      </span>
    </div>
  );
}

function AnswerBlock({
  answer,
  isActive,
  status,
}: {
  answer: string;
  isActive: boolean;
  status: StreamStatus;
}) {
  // Typewriter paces character delivery so chunky token bursts (which arrive
  // every animation frame after rAF batching) render smoothly. Once the run
  // finishes we snap to the full string — see useTypewriter.
  const displayed = useTypewriter(answer, isActive);
  return (
    <div className="animate-in fade-in slide-in-from-bottom-1 duration-300 rounded-md border bg-background/60 p-3">
      <div className="mb-2 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-wider text-muted-foreground/60">
        <BookOpenIcon className="size-3" />
        <span>Answer</span>
        {status === "completed" && <CheckCircle2Icon className="ml-auto size-3 text-emerald-500" />}
      </div>
      {answer ? (
        <div className="text-[12px] leading-relaxed">
          <Markdown compact>{displayed}</Markdown>
          {isActive && <Cursor />}
        </div>
      ) : (
        <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground/60 italic">
          {status === "cancelled" ? (
            <span>Cancelled before any answer.</span>
          ) : (
            <span>No answer generated.</span>
          )}
        </div>
      )}
    </div>
  );
}

function Cursor() {
  return (
    <span className="ml-0.5 inline-block h-[13px] w-[2px] translate-y-[2px] animate-[pulse_0.8s_ease-in-out_infinite] bg-foreground/60" />
  );
}
