"use client";

import { useEffect, useRef } from "react";
import { BotIcon, UserIcon, WrenchIcon } from "lucide-react";
import { ExpressionDisplay } from "./expression-display";
import { ThinkBlock } from "./think-block";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { ChatMessage } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ChatPanelProps {
  messages: ChatMessage[];
  emptyState?: React.ReactNode;
  children?: React.ReactNode; // slot for input
  className?: string;
}

function looksLikeExpression(content: string | null | undefined) {
  if (typeof content !== "string") return false;
  const trimmed = content.trim();
  return trimmed.startsWith("(") && trimmed.endsWith(")") && trimmed.length > 6;
}

function roleIcon(role: ChatMessage["role"]) {
  switch (role) {
    case "user":
      return <UserIcon className="size-3.5" />;
    case "tool":
      return <WrenchIcon className="size-3.5" />;
    default:
      return <BotIcon className="size-3.5" />;
  }
}

export function ChatPanel({ messages, emptyState, children, className }: ChatPanelProps) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Only auto-scroll when the user is already within ~80px of the bottom.
    // Use scrollTop directly (not scrollIntoView) so the scroll is a one-shot
    // operation that doesn't chase the element as streaming content grows.
    const el = endRef.current;
    if (!el) return;
    const scroller =
      (el.closest("[data-radix-scroll-area-viewport]") as HTMLElement | null) ??
      (el.parentElement as HTMLElement | null);
    if (!scroller) return;
    const distanceFromBottom =
      scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    if (distanceFromBottom > 80) return;
    scroller.scrollTop = scroller.scrollHeight;
  }, [messages.length]);

  return (
    <div className={cn("flex h-full min-h-0 flex-col", className)}>
      <ScrollArea className="min-h-0 flex-1">
        <div className="flex flex-col gap-4 p-4">
          {messages.length === 0 && emptyState}
          {messages.map((m) => (
            <div
              key={m.id}
              className={cn(
                "flex flex-col gap-2 animate-in fade-in slide-in-from-bottom-1 duration-200",
                m.role === "user" ? "items-end" : "items-start",
              )}
            >
              <div
                className={cn(
                  "flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-wider text-muted-foreground",
                  m.role === "user" && "flex-row-reverse",
                )}
              >
                {roleIcon(m.role)}
                <span>{m.role}</span>
              </div>
              <div
                className={cn(
                  "rounded-lg border px-3 py-2 text-sm leading-relaxed",
                  m.render ? "max-w-[95%] w-full" : "max-w-[85%]",
                  m.role === "user"
                    ? "bg-primary text-primary-foreground"
                    : m.role === "tool"
                      ? "bg-muted/50 border-dashed"
                      : "bg-card",
                )}
              >
                {m.render ? (
                  m.render
                ) : m.pending ? (
                  <TypingDots />
                ) : looksLikeExpression(m.content) ? (
                  <ExpressionDisplay expression={m.content} className="border-0 bg-transparent p-0" />
                ) : (
                  <div className="whitespace-pre-wrap break-words">{m.content}</div>
                )}
              </div>
              {m.think && <ThinkBlock content={m.think} defaultOpen={false} className="w-full max-w-[85%]" />}
            </div>
          ))}
          <div ref={endRef} aria-hidden="true" />
        </div>
      </ScrollArea>
      {children && <div className="border-t bg-background/50 p-3">{children}</div>}
    </div>
  );
}

function TypingDots() {
  return (
    <div className="flex items-center gap-1 py-0.5" aria-label="Thinking">
      <span className="size-1.5 animate-bounce rounded-full bg-muted-foreground [animation-delay:-0.3s]" />
      <span className="size-1.5 animate-bounce rounded-full bg-muted-foreground [animation-delay:-0.15s]" />
      <span className="size-1.5 animate-bounce rounded-full bg-muted-foreground" />
    </div>
  );
}
