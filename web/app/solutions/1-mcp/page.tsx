"use client";

import { useState } from "react";
import { toast } from "sonner";
import { SolutionHeader } from "@/components/shared/solution-header";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { ModelPill } from "@/components/shared/model-pill";
import {
  CapabilityTiles,
  type Functionality,
  FUNCTIONALITIES,
} from "@/components/solutions/1-mcp/capability-tiles";
import { ConfigBanner } from "@/components/solutions/1-mcp/config-banner";
import {
  FunctionalityForm,
  type FormValues,
} from "@/components/solutions/1-mcp/functionality-form";
import {
  DslResultCard,
  VeclangVerifyResultCard,
  OptimizeConfigResultCard,
  OptimizeLlmResultCard,
} from "@/components/solutions/1-mcp/functionality-result";
import { McpToolCall } from "@/components/solutions/1-mcp/mcp-tool-call";
import { agentApi } from "@/lib/api";
import type { ChatMessage, ReplayMode } from "@/lib/types";

function newMsg(
  role: ChatMessage["role"],
  content: string,
  extras: Partial<ChatMessage> = {},
): ChatMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    timestamp: Date.now(),
    ...extras,
  };
}

export default function Solution1Page() {
  const [mode, setMode] = useState<ReplayMode>("live");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [activeFunctionality, setActiveFunctionality] = useState<Functionality | null>(null);
  const [running, setRunning] = useState(false);
  const [freeInput, setFreeInput] = useState("");

  const pickFromTile = (f: Functionality) => setActiveFunctionality(f);
  const cancelForm = () => setActiveFunctionality(null);

  /** Replace a single message by id with a patched version. */
  const updateMsg = (id: string, patch: Partial<ChatMessage>) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  };

  const submitForm = async (values: FormValues) => {
    if (!activeFunctionality) return;
    const f = activeFunctionality;
    setRunning(true);
    // Append the user message
    setMessages((prev) => [...prev, newMsg("user", summarizeCall(f, values))]);

    // Append a "thinking" assistant placeholder we'll update in place
    const thinkingId = crypto.randomUUID();
    setMessages((prev) => [
      ...prev,
      { id: thinkingId, role: "assistant", content: thinkingCopy(f), timestamp: Date.now(), pending: true },
    ]);

    try {
      switch (f.id) {
        case "generate-dsl": {
          const resp = await agentApi.generateDsl(values.benchmark!, values.slot_count);
          updateMsg(thinkingId, {
            pending: false,
            content: resp.compile_ok ? "Build succeeded." : "Build failed.",
            render: (
              <div className="flex flex-col gap-2">
                <McpToolCall
                  tool="chehab.compile_benchmark"
                  args={{ benchmark: values.benchmark, slot_count: values.slot_count }}
                  status={resp.compile_ok ? "success" : "error"}
                />
                <DslResultCard result={resp} />
              </div>
            ),
          });
          break;
        }
        case "verify-veclang": {
          const resp = await agentApi.verifyVeclang(values.expression!);
          updateMsg(thinkingId, {
            pending: false,
            content: resp.ok
              ? `VecLang valid. head=${resp.head} arity=${resp.arity}.`
              : `VecLang invalid: ${resp.error}`,
            render: <VeclangVerifyResultCard result={resp} />,
          });
          break;
        }
        case "optimize-config": {
          const resp = await agentApi.optimizeConfig(
            values.benchmark!,
            values.slot_count,
            values.strategy,
          );
          updateMsg(thinkingId, {
            pending: false,
            content: resp.status === "ok" ? "Config sweep complete." : `Error: ${resp.error}`,
            render: (
              <div className="flex flex-col gap-2">
                <McpToolCall
                  tool="agent.optimize_compiler_config"
                  args={{
                    benchmark: values.benchmark,
                    slot_count: values.slot_count,
                    strategy: values.strategy,
                  }}
                  status={resp.status === "ok" ? "success" : "error"}
                />
                <OptimizeConfigResultCard result={resp} />
              </div>
            ),
          });
          break;
        }
        case "optimize-llm": {
          const resp = await agentApi.optimizeLlm(values.expression!, {
            slot_count: values.slot_count,
            model: values.model,
            max_iterations: values.max_iterations,
            max_candidates: values.max_candidates,
            use_smt: values.use_smt,
            measure_execution: values.measure_execution,
          });
          updateMsg(thinkingId, {
            pending: false,
            content: resp.status === "ok" ? "LLM optimization complete." : `Error: ${resp.error}`,
            render: (
              <div className="flex flex-col gap-2">
                <McpToolCall
                  tool="agent.optimize_expression_llm"
                  args={{
                    model: values.model,
                    max_iterations: values.max_iterations,
                    max_candidates: values.max_candidates,
                    use_smt: values.use_smt,
                    measure_execution: values.measure_execution,
                  }}
                  status={resp.status === "ok" ? "success" : "error"}
                />
                <OptimizeLlmResultCard result={resp} />
              </div>
            ),
          });
          break;
        }
      }
    } catch (e) {
      const err = e instanceof Error ? e.message : String(e);
      toast.error(`Call failed: ${err}`);
      updateMsg(thinkingId, { pending: false, content: `Error: ${err}` });
    } finally {
      setRunning(false);
      setActiveFunctionality(null);
    }
  };

  const submitFree = () => {
    const text = freeInput.trim();
    if (!text) return;
    setFreeInput("");
    if (text.startsWith("(")) {
      // Verify VecLang immediately from a free-form expression paste.
      const vf = FUNCTIONALITIES.find((f) => f.id === "verify-veclang") ?? null;
      if (vf) {
        setActiveFunctionality(vf);
        // Pre-fill isn't wired through the form yet, so just nudge the user.
        toast.info("Pre-filling an expression: paste it into the form that opened.");
      }
      return;
    }
    setMessages((prev) => [
      ...prev,
      newMsg("user", text),
      newMsg(
        "assistant",
        "Pick one of the four capabilities above, or paste a VecLang expression starting with '('.",
      ),
    ]);
  };

  return (
    <div className="flex flex-col">
      <SolutionHeader
        number={1}
        title="MCP + LLM"
        tagline="Tool-driven FHE optimization via the Model Context Protocol"
        tags={["Non-TRS", "Agent", mode === "live" ? "Live" : "Theater"]}
        right={
          <>
            <ModelPill />
            <ModeToggle mode={mode} onChange={setMode} />
          </>
        }
      />
      <ConfigBanner />

      <div className="mx-auto flex h-[calc(100vh-12rem)] w-full max-w-5xl flex-col">
        <ChatPanel
          messages={messages}
          emptyState={<CapabilityTiles onPick={pickFromTile} />}
        >
          {activeFunctionality ? (
            <FunctionalityForm
              functionality={activeFunctionality}
              onSubmit={submitForm}
              onCancel={cancelForm}
              running={running}
            />
          ) : (
            <div className="flex flex-col gap-2">
              {messages.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {FUNCTIONALITIES.map((f) => (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => setActiveFunctionality(f)}
                      className="flex items-center gap-1.5 rounded-full border bg-background px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:border-foreground/40 hover:text-foreground"
                    >
                      <f.Icon className="size-3" />
                      {f.title}
                    </button>
                  ))}
                </div>
              )}
              <ExpressionInput
                value={freeInput}
                onChange={setFreeInput}
                onSubmit={submitFree}
                disabled={running}
                placeholder="Paste a VecLang expression, or click a capability above."
              />
            </div>
          )}
        </ChatPanel>
      </div>
    </div>
  );
}

function summarizeCall(f: Functionality, v: FormValues): string {
  switch (f.id) {
    case "generate-dsl":
      return `Generate and verify Chehab DSL for "${v.benchmark}" (slot_count=${v.slot_count}).`;
    case "verify-veclang":
      return `Verify VecLang expression: ${(v.expression ?? "").slice(0, 80)}${(v.expression ?? "").length > 80 ? "…" : ""}`;
    case "optimize-config":
      return `Find best compiler config for "${v.benchmark}" (slot_count=${v.slot_count}, strategy=${v.strategy}).`;
    case "optimize-llm":
      return `LLM-optimize VecLang (model=${v.model ?? "default"}, iters=${v.max_iterations}).`;
  }
}

function thinkingCopy(f: Functionality): string {
  switch (f.id) {
    case "generate-dsl":
      return "Compiling the benchmark through the Chehab MCP server…";
    case "verify-veclang":
      return "Parsing and validating the VecLang expression…";
    case "optimize-config":
      return "Sweeping compiler parameters to find the best configuration…";
    case "optimize-llm":
      return "Proposing rewrites and verifying each candidate…";
  }
}
