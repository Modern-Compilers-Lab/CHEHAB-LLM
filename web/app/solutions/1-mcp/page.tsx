"use client";

import { useState } from "react";
import { toast } from "sonner";
import { SolutionHeader } from "@/components/shared/solution-header";
import { StatusBadge } from "@/components/shared/status-badge";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { CapabilityTiles } from "@/components/solutions/1-mcp/capability-tiles";
import type { ChatMessage } from "@/lib/types";

function newMessage(role: ChatMessage["role"], content: string, extras: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    timestamp: Date.now(),
    ...extras,
  };
}

export default function Solution1Page() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    if (!input.trim()) return;
    const prompt = input.trim();
    setInput("");
    setMessages((prev) => [...prev, newMessage("user", prompt)]);
    setBusy(true);
    try {
      // Placeholder for MCP call. Backend proxy will eventually respond.
      await new Promise((r) => setTimeout(r, 600));
      setMessages((prev) => [
        ...prev,
        newMessage(
          "assistant",
          "This is a stubbed response. When the MCP server is running, your prompt will be forwarded to the Chehab MCP tools (compile_benchmark, egraph_optimize, rl_optimize, run_veclang_expression…) and the results streamed back here.",
        ),
      ]);
    } catch (e) {
      toast.error("MCP call failed");
      console.error(e);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={1}
        title="MCP + LLM"
        tagline="Tool-driven FHE optimization via the Model Context Protocol"
        tags={["Live", "Non-TRS", "Interactive"]}
        right={<StatusBadge state="live" />}
      />

      <div className="mx-auto flex h-[calc(100vh-10rem)] w-full max-w-5xl flex-col">
        <ChatPanel
          messages={messages}
          emptyState={<CapabilityTiles onPick={(p) => setInput(p)} />}
        >
          <ExpressionInput
            value={input}
            onChange={setInput}
            onSubmit={submit}
            disabled={busy}
            placeholder="Ask the LLM to optimize, configure, or generate. Press Ctrl+Enter to send."
          />
        </ChatPanel>
      </div>
    </div>
  );
}
