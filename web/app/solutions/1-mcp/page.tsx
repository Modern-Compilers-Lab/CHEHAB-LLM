"use client";

import { useState } from "react";
import { toast } from "sonner";
import { SolutionHeader } from "@/components/shared/solution-header";
import { StatusBadge } from "@/components/shared/status-badge";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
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
import type { ChatMessage } from "@/lib/types";

interface RichMessage extends ChatMessage {
  render?: React.ReactNode;
}

function newMsg(role: ChatMessage["role"], content: string, extras: Partial<RichMessage> = {}): RichMessage {
  return {
    id: crypto.randomUUID(),
    role,
    content,
    timestamp: Date.now(),
    ...extras,
  };
}

export default function Solution1Page() {
  const [messages, setMessages] = useState<RichMessage[]>([]);
  const [activeFunctionality, setActiveFunctionality] = useState<Functionality | null>(null);
  const [running, setRunning] = useState(false);
  const [freeInput, setFreeInput] = useState("");

  const pickFromTile = (f: Functionality) => {
    setActiveFunctionality(f);
  };

  const cancelForm = () => setActiveFunctionality(null);

  const submitForm = async (values: FormValues) => {
    if (!activeFunctionality) return;
    setRunning(true);
    const userMsg = newMsg(
      "user",
      summarizeCall(activeFunctionality, values),
    );
    setMessages((prev) => [...prev, userMsg]);

    try {
      switch (activeFunctionality.id) {
        case "generate-dsl": {
          setMessages((prev) => [
            ...prev,
            newMsg("tool", `chehab.compile_benchmark(${values.benchmark}, slot_count=${values.slot_count})`, {
              render: (
                <McpToolCall
                  tool="chehab.compile_benchmark"
                  args={{ benchmark: values.benchmark, slot_count: values.slot_count }}
                  status="pending"
                />
              ),
            }),
          ]);
          const resp = await agentApi.generateDsl(values.benchmark!, values.slot_count);
          setMessages((prev) => [
            ...prev,
            newMsg("assistant", resp.compile_ok ? "Build succeeded." : "Build failed.", {
              render: <DslResultCard result={resp} />,
            }),
          ]);
          break;
        }
        case "verify-veclang": {
          const resp = await agentApi.verifyVeclang(values.expression!);
          setMessages((prev) => [
            ...prev,
            newMsg(
              "assistant",
              resp.ok
                ? `VecLang valid. head=${resp.head} arity=${resp.arity}.`
                : `VecLang invalid: ${resp.error}`,
              {
                render: <VeclangVerifyResultCard result={resp} />,
              },
            ),
          ]);
          break;
        }
        case "optimize-config": {
          setMessages((prev) => [
            ...prev,
            newMsg("tool", "agent.optimize_compiler_config() running…", {
              render: (
                <McpToolCall
                  tool="agent.optimize_compiler_config"
                  args={{
                    benchmark: values.benchmark,
                    slot_count: values.slot_count,
                    strategy: values.strategy,
                  }}
                  status="pending"
                />
              ),
            }),
          ]);
          const resp = await agentApi.optimizeConfig(
            values.benchmark!,
            values.slot_count,
            values.strategy,
          );
          setMessages((prev) => [
            ...prev,
            newMsg(
              "assistant",
              resp.status === "ok" ? "Config sweep complete." : `Error: ${resp.error}`,
              { render: <OptimizeConfigResultCard result={resp} /> },
            ),
          ]);
          break;
        }
        case "optimize-llm": {
          setMessages((prev) => [
            ...prev,
            newMsg("tool", "agent.optimize_expression_llm() running (this can take a few minutes)…", {
              render: (
                <McpToolCall
                  tool="agent.optimize_expression_llm"
                  args={{
                    expression: values.expression,
                    model: values.model,
                    max_iterations: values.max_iterations,
                    max_candidates: values.max_candidates,
                    use_smt: values.use_smt,
                    measure_execution: values.measure_execution,
                  }}
                  status="pending"
                />
              ),
            }),
          ]);
          const resp = await agentApi.optimizeLlm(values.expression!, {
            slot_count: values.slot_count,
            model: values.model,
            max_iterations: values.max_iterations,
            max_candidates: values.max_candidates,
            use_smt: values.use_smt,
            measure_execution: values.measure_execution,
          });
          setMessages((prev) => [
            ...prev,
            newMsg(
              "assistant",
              resp.status === "ok" ? "LLM optimization complete." : `Error: ${resp.error}`,
              { render: <OptimizeLlmResultCard result={resp} /> },
            ),
          ]);
          break;
        }
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(`Call failed: ${msg}`);
      setMessages((prev) => [...prev, newMsg("assistant", `Error: ${msg}`)]);
    } finally {
      setRunning(false);
      setActiveFunctionality(null);
    }
  };

  const submitFree = () => {
    const text = freeInput.trim();
    if (!text) return;
    setFreeInput("");
    // Best-effort routing based on input shape
    if (text.startsWith("(")) {
      setActiveFunctionality(FUNCTIONALITIES.find((f) => f.id === "verify-veclang") ?? null);
    } else {
      setMessages((prev) => [
        ...prev,
        newMsg("user", text),
        newMsg(
          "assistant",
          "Pick one of the four capabilities above to run a specific agent workflow. Free-form prompting is not connected to an LLM on this page.",
        ),
      ]);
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
      <ConfigBanner />

      <div className="mx-auto flex h-[calc(100vh-12rem)] w-full max-w-5xl flex-col">
        <ChatPanel
          messages={messages.map((m) => ({
            ...m,
            content: m.render ? "" : m.content,
          }))}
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
            <ExpressionInput
              value={freeInput}
              onChange={setFreeInput}
              onSubmit={submitFree}
              disabled={running}
              placeholder="Paste a VecLang expression, or click a capability above."
            />
          )}
        </ChatPanel>

        {/* Render rich message content below the chat bubble flow */}
        {messages.filter((m) => m.render).length > 0 && (
          <div className="overflow-hidden border-t">
            <div className="max-h-[40vh] overflow-auto p-3">
              <div className="flex flex-col gap-3">
                {messages
                  .filter((m) => m.render)
                  .slice(-3)
                  .map((m) => (
                    <div key={m.id}>{m.render}</div>
                  ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function summarizeCall(f: Functionality, v: FormValues): string {
  switch (f.id) {
    case "generate-dsl":
      return `Generate & verify Chehab DSL for benchmark "${v.benchmark}" (slot_count=${v.slot_count}).`;
    case "verify-veclang":
      return `Verify VecLang expression: ${(v.expression ?? "").slice(0, 80)}…`;
    case "optimize-config":
      return `Find best compiler config for "${v.benchmark}" (slot_count=${v.slot_count}, strategy=${v.strategy}).`;
    case "optimize-llm":
      return `LLM-optimize VecLang (model=${v.model ?? "default"}, iters=${v.max_iterations}).`;
  }
}
