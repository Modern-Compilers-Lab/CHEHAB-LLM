"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { SolutionHeader } from "@/components/shared/solution-header";
import { ChatPanel } from "@/components/shared/chat-panel";
import { ExpressionInput } from "@/components/shared/expression-input";
import { ModeToggle } from "@/components/shared/mode-toggle";
import { ModelPill } from "@/components/shared/model-pill";
import {
  CapabilityTiles,
  type Functionality,
  type FunctionalityId,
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
  ClassifyResultCard,
} from "@/components/solutions/1-mcp/functionality-result";
import { McpToolCall } from "@/components/solutions/1-mcp/mcp-tool-call";
import { StreamingAnswer } from "@/components/solutions/1-mcp/streaming-answer";
import { StreamingWorkflow } from "@/components/solutions/1-mcp/streaming-workflow";
import { agentApi } from "@/lib/api";
import { useAgentStream } from "@/lib/hooks/use-agent-stream";
import type { ChatMessage, ReplayMode } from "@/lib/types";

type StreamMode = "answer" | "workflow";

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

  // Live SSE stream for the explainer + optimize-llm paths.
  const stream = useAgentStream();
  const [streamingTargetMsgId, setStreamingTargetMsgId] = useState<string | null>(null);
  // Controls which streaming component to render: the answer variant (for
  // explainer, token-by-token prose) or the workflow variant (for optimize-llm,
  // which emits iteration / candidate / selection events, not tokens).
  const [streamMode, setStreamMode] = useState<StreamMode>("answer");

  // Whenever the stream updates, patch the target message's render block
  // so the chat bubble reflects the latest answer / thinking / tool calls.
  useEffect(() => {
    if (!streamingTargetMsgId) return;
    const isActive =
      stream.status === "connecting" ||
      stream.status === "thinking" ||
      stream.status === "streaming";
    const terminal =
      stream.status === "completed" ||
      stream.status === "cancelled" ||
      stream.status === "error";
    updateMsg(streamingTargetMsgId, {
      pending: isActive,
      content: terminal
        ? stream.status === "cancelled"
          ? "Stopped by user."
          : stream.status === "error"
            ? `Error: ${stream.errorMessage ?? "unknown"}`
            : "Answer ready."
        : stream.status === "streaming"
          ? "Streaming answer…"
          : stream.status === "thinking"
            ? "Thinking…"
            : "Connecting to explainer…",
      render:
        streamMode === "workflow" ? (
          <StreamingWorkflow
            status={stream.status}
            workflow={stream.workflow}
            errorMessage={stream.errorMessage}
            onStop={stream.stop}
          />
        ) : (
          <StreamingAnswer
            status={stream.status}
            answer={stream.answer}
            thinking={stream.thinking}
            toolCalls={stream.toolCalls}
            errorMessage={stream.errorMessage}
            onStop={stream.stop}
          />
        ),
    });
    if (terminal) {
      setRunning(false);
      setActiveFunctionality(null);
      // Keep streamingTargetMsgId set so the final render stays visible;
      // a new start() will reset and rebind.
    }
  }, [
    streamingTargetMsgId,
    streamMode,
    stream.status,
    stream.answer,
    stream.thinking,
    stream.toolCalls,
    stream.workflow,
    stream.errorMessage,
    stream.stop,
  ]);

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
          // Streaming path: richer workflow-event render.
          setStreamMode("workflow");
          setStreamingTargetMsgId(thinkingId);
          updateMsg(thinkingId, {
            pending: true,
            content: "Connecting to optimize-llm workflow…",
          });
          stream.start("/api/agent/stream/optimize-llm", {
            expression: values.expression,
            slot_count: values.slot_count,
            model: values.model,
            max_iterations: values.max_iterations,
            max_candidates: values.max_candidates,
            use_smt: values.use_smt,
            measure_execution: values.measure_execution,
          });
          return;
        }
        case "explain-chehab": {
          // Streaming path: drive the answer via SSE so the user sees
          // tokens and tool calls live. The placeholder message is bound
          // to the stream via `streamingTargetMsgId`; the useEffect
          // patches it every rAF tick.
          setStreamMode("answer");
          setStreamingTargetMsgId(thinkingId);
          updateMsg(thinkingId, { pending: true, content: "Connecting to explainer…" });
          stream.start("/api/agent/stream/explain", {
            question: values.question,
            model: values.model,
          });
          return;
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

  const submitFree = async () => {
    const text = freeInput.trim();
    if (!text) return;
    setFreeInput("");

    // VecLang expression paste: keep the fast-path shortcut.
    if (text.startsWith("(")) {
      const vf = FUNCTIONALITIES.find((f) => f.id === "verify-veclang") ?? null;
      if (vf) {
        setActiveFunctionality(vf);
        toast.info("Pre-filling an expression: paste it into the form that opened.");
      }
      return;
    }

    // Natural-language request: route through the orchestrator (single entry
    // point). The orchestrator returns a typed OrchestratorDecision that the
    // UI renders; when it dispatches to `explainer`, we follow through with
    // the explain call automatically so the user gets an answer in-flow.
    setMessages((prev) => [...prev, newMsg("user", text)]);
    const thinkingId = crypto.randomUUID();
    setMessages((prev) => [
      ...prev,
      { id: thinkingId, role: "assistant", content: "Classifying request via the orchestrator…", timestamp: Date.now(), pending: true },
    ]);

    setRunning(true);
    try {
      const classifyResp = await agentApi.classify(text);
      const decision = classifyResp.decision;

      if (classifyResp.status !== "ok" || !decision) {
        updateMsg(thinkingId, {
          pending: false,
          content: `Orchestrator error: ${classifyResp.error ?? "no decision"}`,
          render: <ClassifyResultCard result={classifyResp} />,
        });
        return;
      }

      // Auto-follow-through for `explainer`: a common, fast specialist.
      // Use the streaming endpoint so the user sees tokens live.
      if (decision.decision === "dispatch" && decision.target === "explainer") {
        const payload = decision.payload as { question?: string } | null;
        setStreamMode("answer");
        setStreamingTargetMsgId(thinkingId);
        updateMsg(thinkingId, {
          pending: true,
          content: "Connecting to explainer…",
          render: <ClassifyResultCard result={classifyResp} />,
        });
        stream.start("/api/agent/stream/explain", {
          question: payload?.question ?? text,
        });
        // The useEffect bound to `stream` above will replace the render
        // with StreamingAnswer on every update.
        return;
      }

      // For other dispatch targets, surface the routing decision and offer
      // the matching form so the user can confirm inputs before paying the
      // full specialist cost.
      if (decision.decision === "dispatch" && decision.target) {
        const idMap: Record<string, FunctionalityId | undefined> = {
          dsl_proposer: "generate-dsl",
          veclang_proposer: "verify-veclang",
          veclang_optimizer: "optimize-llm",
          config_proposer: "optimize-config",
        };
        const fid = idMap[decision.target];
        const f = fid ? FUNCTIONALITIES.find((x) => x.id === fid) ?? null : null;
        updateMsg(thinkingId, {
          pending: false,
          content: `Dispatching to ${decision.target}. Review the payload and confirm to run.`,
          render: <ClassifyResultCard result={classifyResp} />,
        });
        if (f) setActiveFunctionality(f);
        return;
      }

      // clarify / refuse: show the question or rationale.
      updateMsg(thinkingId, {
        pending: false,
        content:
          decision.decision === "clarify"
            ? (decision.question ?? "Please clarify.")
            : `Refused: ${decision.rationale}`,
        render: <ClassifyResultCard result={classifyResp} />,
      });
    } catch (e) {
      const err = e instanceof Error ? e.message : String(e);
      toast.error(`Classify failed: ${err}`);
      updateMsg(thinkingId, { pending: false, content: `Error: ${err}` });
    } finally {
      setRunning(false);
    }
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
    case "explain-chehab":
      return `Explain Chehab: ${(v.question ?? "").slice(0, 80)}${(v.question ?? "").length > 80 ? "…" : ""}`;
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
    case "explain-chehab":
      return "Reading the pipeline, checking benchmarks and flags…";
  }
}
