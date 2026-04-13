"use client";

import { useEffect, useRef } from "react";
import { BotIcon, UserIcon, WrenchIcon } from "lucide-react";
import { ScrollArea } from "@/components/ui/scroll-area";
import { ExpressionDisplay } from "./expression-display";
import { ThinkBlock } from "./think-block";
import type { ChatMessage } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ChatPanelProps {
  messages: ChatMessage[];
  emptyState?: React.ReactNode;
  children?: React.ReactNode; // slot for input
  className?: string;
}

function looksLikeExpression(content: string) {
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
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [messages]);

  return (
    <div className={cn("flex h-full flex-col", className)}>
      <ScrollArea className="flex-1">
        <div ref={scrollRef} className="flex flex-col gap-4 p-4">
          {messages.length === 0 && emptyState}
          {messages.map((m) => (
            <div
              key={m.id}
              className={cn(
                "flex flex-col gap-2",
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
                  "max-w-[85%] rounded-lg border px-3 py-2 text-sm leading-relaxed",
                  m.role === "user"
                    ? "bg-primary text-primary-foreground"
                    : m.role === "tool"
                      ? "bg-muted/50 border-dashed"
                      : "bg-card",
                )}
              >
                {looksLikeExpression(m.content) ? (
                  <ExpressionDisplay expression={m.content} className="border-0 bg-transparent p-0" />
                ) : (
                  <div className="whitespace-pre-wrap">{m.content}</div>
                )}
              </div>
              {m.think && <ThinkBlock content={m.think} defaultOpen={false} className="w-full max-w-[85%]" />}
            </div>
          ))}
        </div>
      </ScrollArea>
      {children && <div className="border-t bg-background/50 p-3">{children}</div>}
    </div>
  );
}
