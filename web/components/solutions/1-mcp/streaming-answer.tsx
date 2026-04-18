"use client";

import {
  BookOpenIcon,
  BrainIcon,
  CheckCircle2Icon,
  Loader2Icon,
  StopCircleIcon,
  WrenchIcon,
  XCircleIcon,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { StreamStatus, ToolCallRecord } from "@/lib/hooks/use-agent-stream";

interface StreamingAnswerProps {
  status: StreamStatus;
  answer: string;
  thinking: string;
  toolCalls: ToolCallRecord[];
  errorMessage: string | null;
  onStop: () => void;
}

/**
 * Renders the live stream with three visually separated panels:
 *   1. Answer (user-visible tokens, with blinking cursor while streaming)
 *   2. Thinking (collapsed by default when content exists)
 *   3. Tool calls (each with running / completed / error status)
 *
 * The top strip shows a status pill + Stop button. The component is fully
 * presentational; all state lives in the useAgentStream hook.
 */
export function StreamingAnswer({
  status,
  answer,
  thinking,
  toolCalls,
  errorMessage,
  onStop,
}: StreamingAnswerProps) {
  const isActive =
    status === "connecting" || status === "thinking" || status === "streaming";
  const showCursor = isActive;

  return (
    <div className="flex flex-col gap-2">
      <StatusStrip status={status} onStop={onStop} isActive={isActive} />

      {errorMessage && (
        <Card className="border-rose-500/30 bg-rose-500/5 p-3 text-xs text-rose-500">
          <div className="mb-1 flex items-center gap-2 font-medium">
            <XCircleIcon className="size-4" />
            <span>Stream error</span>
          </div>
          <pre className="whitespace-pre-wrap font-mono text-[10px]">{errorMessage}</pre>
        </Card>
      )}

      {toolCalls.length > 0 && (
        <Card className="p-3">
          <div className="mb-2 flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
            <WrenchIcon className="size-3.5" />
            <span>Tool calls</span>
            <span className="ml-auto font-mono text-[10px] normal-case">
              {toolCalls.filter((t) => t.status !== "running").length} / {toolCalls.length}
            </span>
          </div>
          <div className="flex flex-col gap-1.5">
            {toolCalls.map((t) => (
              <ToolCallRow key={t.id} call={t} />
            ))}
          </div>
        </Card>
      )}

      {thinking && (
        <details className="rounded-md border bg-muted/30">
          <summary className="flex cursor-pointer items-center gap-2 px-3 py-2 text-xs font-medium uppercase tracking-wider text-muted-foreground hover:bg-muted/50">
            <BrainIcon className="size-3.5" />
            <span>Reasoning</span>
            <span className="ml-auto font-mono text-[10px] normal-case">
              {thinking.length} chars
            </span>
          </summary>
          <div className="whitespace-pre-wrap border-t p-3 font-mono text-[11px] leading-relaxed text-muted-foreground">
            {thinking}
            {isActive && <LiveCursor />}
          </div>
        </details>
      )}

      <Card className="p-3">
        <div className="mb-2 flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
          <BookOpenIcon className="size-3.5" />
          <span>Answer</span>
        </div>
        {answer ? (
          <div className="whitespace-pre-wrap text-xs leading-relaxed">
            {answer}
            {showCursor && <LiveCursor />}
          </div>
        ) : (
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            {isActive ? (
              <>
                <Loader2Icon className="size-3.5 animate-spin" />
                <span>
                  {status === "thinking"
                    ? "Thinking…"
                    : status === "connecting"
                      ? "Connecting to agent…"
                      : "Generating…"}
                </span>
              </>
            ) : status === "cancelled" ? (
              <span className="italic">Cancelled before any answer.</span>
            ) : (
              <span className="italic">No answer yet.</span>
            )}
          </div>
        )}
      </Card>
    </div>
  );
}

function StatusStrip({
  status,
  onStop,
  isActive,
}: {
  status: StreamStatus;
  onStop: () => void;
  isActive: boolean;
}) {
  return (
    <div className="flex items-center gap-2">
      <StatusPill status={status} />
      <span className="text-[10px] text-muted-foreground">
        {isActive
          ? "Streaming via Server-Sent Events"
          : status === "cancelled"
            ? "Cancelled by user"
            : status === "completed"
              ? "Completed"
              : status === "error"
                ? "Errored"
                : ""}
      </span>
      <div className="ml-auto">
        {isActive && (
          <Button variant="ghost" size="sm" onClick={onStop} className="gap-1.5">
            <StopCircleIcon className="size-3.5" />
            Stop
          </Button>
        )}
      </div>
    </div>
  );
}

function StatusPill({ status }: { status: StreamStatus }) {
  const map: Record<StreamStatus, { label: string; color: string; Icon: typeof Loader2Icon }> = {
    idle: { label: "idle", color: "border-muted-foreground/30 text-muted-foreground", Icon: Loader2Icon },
    connecting: {
      label: "connecting",
      color: "border-sky-500/40 text-sky-500",
      Icon: Loader2Icon,
    },
    thinking: {
      label: "thinking",
      color: "border-amber-500/40 text-amber-500",
      Icon: BrainIcon,
    },
    streaming: {
      label: "streaming",
      color: "border-emerald-500/40 text-emerald-500",
      Icon: Loader2Icon,
    },
    completed: {
      label: "completed",
      color: "border-emerald-500/40 text-emerald-500",
      Icon: CheckCircle2Icon,
    },
    cancelled: {
      label: "cancelled",
      color: "border-amber-500/40 text-amber-500",
      Icon: StopCircleIcon,
    },
    error: { label: "error", color: "border-rose-500/40 text-rose-500", Icon: XCircleIcon },
  };
  const { label, color, Icon } = map[status];
  const spin = status === "connecting" || status === "streaming";
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded border px-1.5 py-0 font-mono text-[10px]",
        color,
      )}
    >
      <Icon className={cn("size-3", spin && "animate-spin")} />
      <span>{label}</span>
    </span>
  );
}

function ToolCallRow({ call }: { call: ToolCallRecord }) {
  const borderColor =
    call.status === "completed"
      ? "border-emerald-500/30"
      : call.status === "error"
        ? "border-rose-500/30"
        : "border-sky-500/30";
  return (
    <div className={cn("rounded-md border bg-background/40 p-2 text-xs", borderColor)}>
      <div className="flex items-center gap-2">
        {call.status === "running" && (
          <Loader2Icon className="size-3.5 animate-spin text-sky-500" />
        )}
        {call.status === "completed" && (
          <CheckCircle2Icon className="size-3.5 text-emerald-500" />
        )}
        {call.status === "error" && <XCircleIcon className="size-3.5 text-rose-500" />}
        <span className="font-mono text-[11px]">{call.tool ?? "?"}</span>
        <span className="ml-auto font-mono text-[10px] text-muted-foreground">#{call.id}</span>
      </div>
      {call.args !== undefined && call.args !== null && (
        <pre className="mt-1 overflow-x-auto rounded bg-muted/40 p-1 font-mono text-[10px]">
          {typeof call.args === "string" ? call.args : JSON.stringify(call.args)}
        </pre>
      )}
      {call.result !== undefined && call.result !== null && (
        <pre className="mt-1 max-h-32 overflow-auto rounded bg-muted/40 p-1 font-mono text-[10px]">
          {typeof call.result === "string" ? call.result : JSON.stringify(call.result, null, 2)}
        </pre>
      )}
      {call.error && (
        <pre className="mt-1 rounded border border-rose-500/30 bg-rose-500/5 p-1 font-mono text-[10px] text-rose-500">
          {call.error}
        </pre>
      )}
    </div>
  );
}

function LiveCursor() {
  return (
    <span className="ml-0.5 inline-block h-3 w-[2px] translate-y-[2px] animate-pulse bg-foreground/70" />
  );
}
