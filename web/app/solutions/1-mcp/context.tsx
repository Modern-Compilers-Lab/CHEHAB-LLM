"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { toast } from "sonner";
import {
  DslResultCard,
  VeclangVerifyResultCard,
  OptimizeConfigResultCard,
} from "@/components/solutions/1-mcp/functionality-result";
import { McpToolCall } from "@/components/solutions/1-mcp/mcp-tool-call";
import { InterpretationCard } from "@/components/solutions/1-mcp/interpretation-card";
import { StreamingAnswer } from "@/components/solutions/1-mcp/streaming-answer";
import { StreamingWorkflow } from "@/components/solutions/1-mcp/streaming-workflow";
import { ClassifyResultCard } from "@/components/solutions/1-mcp/functionality-result";
import {
  RoutingProgress,
  ROUTING_TARGET_LABELS,
  type RoutingStage,
} from "@/components/solutions/1-mcp/routing-progress";
import {
  FUNCTIONALITIES,
  type Functionality,
  type FunctionalityId,
} from "@/components/solutions/1-mcp/capability-tiles";
import type { FormValues } from "@/components/solutions/1-mcp/functionality-form";
import { agentApi } from "@/lib/api";
import { useAgentStream, type UseAgentStreamResult } from "@/lib/hooks/use-agent-stream";
import type { ChatMessage } from "@/lib/types";

type StreamMode = "answer" | "workflow";

function newMsg(
  role: ChatMessage["role"],
  content: string,
  extras: Partial<ChatMessage> = {},
): ChatMessage {
  return { id: crypto.randomUUID(), role, content, timestamp: Date.now(), ...extras };
}

interface McpSessionContextType {
  messages: ChatMessage[];
  activeFunctionality: Functionality | null;
  /** Pre-fill values when the orchestrator dispatched with a partial payload. */
  formInitial: FormValues | undefined;
  running: boolean;
  freeInput: string;
  setFreeInput: (v: string) => void;
  /** Session-level toggles that override the per-request SMT and
   *  HE-execution flags. Apply to both tile-driven forms and free-text
   *  requests so the user has one persistent on/off control. */
  globalUseSmt: boolean;
  setGlobalUseSmt: (v: boolean) => void;
  globalMeasureExec: boolean;
  setGlobalMeasureExec: (v: boolean) => void;
  /** Session model override. ``null`` means defer to the server default. */
  selectedModel: string | null;
  setSelectedModel: (m: string | null) => void;
  /** Server's default model id, surfaced for the picker's "Server default"
   *  affordance. Resolved once on mount via /api/agent/status. */
  serverDefaultModel: string | null;
  stream: UseAgentStreamResult;
  isRunning: boolean;
  stopAll: () => void;
  pickFromTile: (f: Functionality) => void;
  cancelForm: () => void;
  submitForm: (values: FormValues) => Promise<void>;
  /** Optional override prompt; if omitted, falls back to ``freeInput``. */
  submitFree: (override?: string) => Promise<void>;
  /** Wipe the conversation, cancel any in-flight stream, and reset the
   *  capability form. Used by the toolbar Reset button. */
  reset: () => void;
}

const McpSessionContext = createContext<McpSessionContextType | null>(null);

export function useMcpSession() {
  const ctx = useContext(McpSessionContext);
  if (!ctx) throw new Error("useMcpSession must be used within McpSessionProvider");
  return ctx;
}

export function McpSessionProvider({ children }: { children: ReactNode }) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [activeFunctionality, setActiveFunctionality] = useState<Functionality | null>(null);
  const [formInitial, setFormInitial] = useState<FormValues | undefined>(undefined);
  const [running, setRunning] = useState(false);
  const [freeInput, setFreeInput] = useState("");
  const [streamingTargetMsgId, setStreamingTargetMsgId] = useState<string | null>(null);
  const [streamMode, setStreamMode] = useState<StreamMode>("answer");
  const [streamUserRequest, setStreamUserRequest] = useState<string | null>(null);
  // Persistent session toggles applied to every outgoing request. Default
  // true; flipping off makes the orchestrator skip SMT verification or HE
  // execution measurement for both tile-driven forms and free-text prompts.
  const [globalUseSmt, setGlobalUseSmt] = useState(true);
  const [globalMeasureExec, setGlobalMeasureExec] = useState(true);
  // Session model override. Persisted in localStorage so a refresh keeps the
  // user's pick. ``null`` means defer to the server default.
  const [selectedModel, setSelectedModelState] = useState<string | null>(() => {
    if (typeof window === "undefined") return null;
    return window.localStorage.getItem("chehab.fhe-assistant.model") || null;
  });
  const setSelectedModel = useCallback((m: string | null) => {
    setSelectedModelState(m);
    if (typeof window === "undefined") return;
    if (m) window.localStorage.setItem("chehab.fhe-assistant.model", m);
    else window.localStorage.removeItem("chehab.fhe-assistant.model");
  }, []);
  const [serverDefaultModel, setServerDefaultModel] = useState<string | null>(null);
  useEffect(() => {
    agentApi
      .status()
      .then((s) => setServerDefaultModel(s.default_model))
      .catch(() => {});
  }, []);

  const stream = useAgentStream();

  const updateMsg = useCallback((id: string, patch: Partial<ChatMessage>) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  }, []);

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
            userRequest={streamUserRequest ?? undefined}
            model={selectedModel ?? undefined}
          />
        ) : (
          <StreamingAnswer
            status={stream.status}
            answer={stream.answer}
            thinking={stream.thinking}
            toolCalls={stream.toolCalls}
            errorMessage={stream.errorMessage}
            hasThinking={stream.hasThinking}
            onStop={stream.stop}
          />
        ),
    });
    if (terminal) {
      setRunning(false);
      setActiveFunctionality(null);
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
    stream.hasThinking,
    stream.stop,
    streamUserRequest,
    selectedModel,
    updateMsg,
  ]);

  const pickFromTile = useCallback((f: Functionality) => {
    setFormInitial(undefined);
    setActiveFunctionality(f);
  }, []);
  const cancelForm = useCallback(() => {
    setFormInitial(undefined);
    setActiveFunctionality(null);
  }, []);

  const isRunning =
    running ||
    stream.status === "connecting" ||
    stream.status === "thinking" ||
    stream.status === "streaming";

  const stopAll = useCallback(() => {
    stream.stop();
    setRunning(false);
  }, [stream.stop]);

  const reset = useCallback(() => {
    stream.stop();
    setRunning(false);
    setMessages([]);
    setActiveFunctionality(null);
    setFormInitial(undefined);
    setFreeInput("");
    setStreamingTargetMsgId(null);
  }, [stream.stop]);

  /**
   * Execute a functionality with the given values, regardless of whether
   * the form is currently mounted. Used both by the form's submit and by the
   * orchestrator's auto-dispatch path when the user prompt already contains
   * everything the specialist needs.
   *
   * If ``existingThinkingId`` is provided, the user-summary message is
   * skipped and the assistant message with that id is reused — this keeps
   * the chat tidy when auto-dispatching from a free-text prompt (the user's
   * own message is already in the log).
   */
  const executeForm = useCallback(
    async (
      f: Functionality,
      values: FormValues,
      existingThinkingId?: string,
    ) => {
      setRunning(true);
      let thinkingId = existingThinkingId ?? "";
      if (!existingThinkingId) {
        setMessages((prev) => [...prev, newMsg("user", buildPromptFromValues(f, values))]);
        thinkingId = crypto.randomUUID();
        setMessages((prev) => [
          ...prev,
          {
            id: thinkingId,
            role: "assistant",
            content: thinkingCopy(f),
            timestamp: Date.now(),
            pending: true,
          },
        ]);
      } else {
        updateMsg(thinkingId, {
          pending: true,
          content: thinkingCopy(f),
          render: undefined,
        });
      }

      try {
        switch (f.id) {
          case "generate-dsl": {
            const resp = await agentApi.generateDsl(values.benchmark!, values.slot_count);
            const userRequest = buildPromptFromValues(f, values);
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
                  <InterpretationCard
                    kind="compile_benchmark"
                    userRequest={userRequest}
                    payload={resp as unknown as Record<string, unknown>}
                    model={selectedModel ?? undefined}
                  />
                  <DslResultCard result={resp} />
                </div>
              ),
            });
            break;
          }
          case "verify-veclang": {
            const resp = await agentApi.verifyVeclang(values.expression!);
            const userRequest = buildPromptFromValues(f, values);
            updateMsg(thinkingId, {
              pending: false,
              content: resp.ok
                ? `VecLang valid. head=${resp.head} arity=${resp.arity}.`
                : `VecLang invalid: ${resp.error}`,
              render: (
                <div className="flex flex-col gap-2">
                  <InterpretationCard
                    kind="verify_veclang"
                    userRequest={userRequest}
                    payload={resp as unknown as Record<string, unknown>}
                    model={selectedModel ?? undefined}
                  />
                  <VeclangVerifyResultCard result={resp} />
                </div>
              ),
            });
            break;
          }
          case "optimize-config": {
            const resp = await agentApi.optimizeConfig(
              values.benchmark!,
              values.slot_count,
              values.strategy,
            );
            const userRequest = buildPromptFromValues(f, values);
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
                  {resp.status === "ok" && (
                    <InterpretationCard
                      kind="optimize_config"
                      userRequest={userRequest}
                      payload={resp as unknown as Record<string, unknown>}
                      model={selectedModel ?? undefined}
                    />
                  )}
                  <OptimizeConfigResultCard result={resp} />
                </div>
              ),
            });
            break;
          }
          case "optimize-llm": {
            setStreamMode("workflow");
            setStreamingTargetMsgId(thinkingId);
            setStreamUserRequest(buildPromptFromValues(f, values));
            updateMsg(thinkingId, { pending: true, content: "Connecting to optimize-llm workflow…" });
            // Global session toggles override per-form values: if the user
            // toggled SMT or HE-exec off in the toolbar, force the request
            // accordingly. Otherwise fall back to whatever the form picked.
            stream.start("/api/agent/stream/optimize-llm", {
              expression: values.expression,
              slot_count: values.slot_count,
              model: selectedModel ?? undefined,
              max_iterations: values.max_iterations,
              max_candidates: values.max_candidates,
              use_smt: globalUseSmt ? values.use_smt : false,
              measure_execution: globalMeasureExec ? values.measure_execution : false,
            });
            return;
          }
          case "explain-chehab": {
            setStreamMode("answer");
            setStreamingTargetMsgId(thinkingId);
            updateMsg(thinkingId, { pending: true, content: "Connecting to explainer…" });
            stream.start("/api/agent/stream/explain", {
              question: values.question,
              model: selectedModel ?? undefined,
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
        setFormInitial(undefined);
      }
    },
    [stream, updateMsg, selectedModel],
  );

  const submitFree = useCallback(async (override?: string) => {
    const text = (override ?? freeInput).trim();
    if (!text) return;
    // If a previous stream is still in flight, stop it so the new prompt
    // takes over cleanly (avoids the SDK "unhandled errors in a TaskGroup"
    // when a second request races the first).
    stream.stop();
    setStreamingTargetMsgId(null);
    if (override === undefined) setFreeInput("");
    // Closing the form happens before the network call so the chat layout
    // doesn't fight the routing card for the bottom slot.
    setActiveFunctionality(null);
    setFormInitial(undefined);

    setMessages((prev) => [...prev, newMsg("user", text)]);
    const thinkingId = crypto.randomUUID();
    // Initial render: animated "Routing your request…" indicator. Replaced
    // below once classify resolves; unmounted entirely when the answer stream
    // takes over (the stream useEffect overwrites `render`).
    const renderRouting = (stage: RoutingStage) => <RoutingProgress stage={stage} />;
    setMessages((prev) => [
      ...prev,
      {
        id: thinkingId,
        role: "assistant",
        content: "Routing…",
        timestamp: Date.now(),
        pending: true,
        render: renderRouting({ kind: "deciding" }),
      },
    ]);

    setRunning(true);
    try {
      const classifyResp = await agentApi.classify(text, selectedModel ?? undefined);
      const decision = classifyResp.decision;

      if (classifyResp.status !== "ok" || !decision) {
        updateMsg(thinkingId, {
          pending: false,
          content: `Orchestrator error: ${classifyResp.error ?? "no decision"}`,
          render: <ClassifyResultCard result={classifyResp} />,
        });
        return;
      }

      // Brief "Routed to <X>" confirmation before handing off. Held just long
      // enough to be perceptible, then unmounted by the next updateMsg.
      const ROUTED_DWELL_MS = 700;
      const dwell = () => new Promise<void>((r) => setTimeout(r, ROUTED_DWELL_MS));

      if (decision.decision === "dispatch" && decision.target === "explainer") {
        const payload = decision.payload as { question?: string } | null;
        updateMsg(thinkingId, {
          pending: true,
          content: "Routed to Explainer.",
          render: renderRouting({
            kind: "decided",
            targetLabel: ROUTING_TARGET_LABELS.explainer,
          }),
        });
        await dwell();
        // Hand off: starting the stream + setting streamingTargetMsgId causes
        // the streaming useEffect to overwrite `render` with StreamingAnswer,
        // so the routing card disappears here.
        setStreamMode("answer");
        setStreamingTargetMsgId(thinkingId);
        updateMsg(thinkingId, { pending: true, content: "Connecting to explainer…" });
        stream.start("/api/agent/stream/explain", {
          question: payload?.question ?? text,
          model: selectedModel ?? undefined,
        });
        return;
      }

      if (decision.decision === "dispatch" && decision.target) {
        const idMap: Record<string, FunctionalityId | undefined> = {
          dsl_proposer: "generate-dsl",
          veclang_proposer: "verify-veclang",
          veclang_optimizer: "optimize-llm",
          config_proposer: "optimize-config",
        };
        const fid = idMap[decision.target];
        const f = fid ? FUNCTIONALITIES.find((x) => x.id === fid) ?? null : null;
        const label =
          ROUTING_TARGET_LABELS[decision.target] ?? decision.target;
        updateMsg(thinkingId, {
          pending: true,
          content: `Routed to ${label}.`,
          render: renderRouting({ kind: "decided", targetLabel: label }),
        });
        await dwell();

        // Map the orchestrator's payload to FormValues. If the result has
        // every required field for the target, we run it directly — the
        // free-text prompt was self-sufficient. Otherwise we open the form
        // pre-filled with what we got and let the user finish.
        const mapped = f
          ? mapPayloadToValues(f.id, decision.payload)
          : { values: {} as FormValues, complete: false };

        // Global toggles win over whatever the classifier inferred from the
        // prompt text. If the user explicitly turned SMT or HE-exec off in
        // the toolbar, force those fields false on the auto-run path too.
        if (!globalUseSmt) mapped.values.use_smt = false;
        if (!globalMeasureExec) mapped.values.measure_execution = false;

        if (f && mapped.complete) {
          // Auto-run path: reuse the routing message as the thinking card so
          // the user doesn't see two assistant bubbles for one prompt.
          await executeForm(f, mapped.values, thinkingId);
          return;
        }

        // Incomplete payload — surface the classify card and prefill the form.
        updateMsg(thinkingId, {
          pending: false,
          content: `Dispatching to ${decision.target}. Review the payload and confirm to run.`,
          render: <ClassifyResultCard result={classifyResp} />,
        });
        if (f) {
          setFormInitial(mapped.values);
          setActiveFunctionality(f);
        }
        return;
      }

      // clarify / refuse paths: brief animated confirmation, then the actual
      // clarification or refusal text.
      const isClarify = decision.decision === "clarify";
      updateMsg(thinkingId, {
        pending: true,
        content: isClarify ? "Need clarification" : "Refused",
        render: renderRouting({ kind: isClarify ? "clarify" : "refused" }),
      });
      await dwell();
      updateMsg(thinkingId, {
        pending: false,
        content: isClarify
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
  }, [freeInput, stream, updateMsg, selectedModel, executeForm]);

  /**
   * Capability tiles act as direct entry points. When the user has already
   * picked the functionality and filled the form, we know exactly which
   * specialist to run — there is no ambiguity for the classifier to
   * resolve. We skip the classifier round-trip and call ``executeForm``
   * directly. This also avoids the classifier occasionally refusing a
   * valid request because its language wraps it in cautious phrasing
   * (e.g. "compile and verify ..." reads as a question to the LLM even
   * though the user picked the compile-and-verify tile).
   */
  const submitForm = useCallback(
    async (values: FormValues) => {
      if (!activeFunctionality) return;
      const promptText = buildPromptFromValues(activeFunctionality, values);
      if (!promptText.trim()) return;
      // Push the user's prompt onto the chat so the trace is intact, then
      // hand off to executeForm with a fresh assistant message.
      setMessages((prev) => [...prev, newMsg("user", promptText)]);
      const thinkingId = crypto.randomUUID();
      setMessages((prev) => [
        ...prev,
        {
          id: thinkingId,
          role: "assistant",
          content: thinkingCopy(activeFunctionality),
          timestamp: Date.now(),
          pending: true,
        },
      ]);
      await executeForm(activeFunctionality, values, thinkingId);
    },
    [activeFunctionality, executeForm],
  );

  return (
    <McpSessionContext.Provider
      value={{
        messages,
        activeFunctionality,
        formInitial,
        running,
        freeInput,
        setFreeInput,
        selectedModel,
        setSelectedModel,
        serverDefaultModel,
        stream,
        isRunning,
        stopAll,
        pickFromTile,
        cancelForm,
        submitForm,
        submitFree,
        reset,
        globalUseSmt,
        setGlobalUseSmt,
        globalMeasureExec,
        setGlobalMeasureExec,
      }}
    >
      {children}
    </McpSessionContext.Provider>
  );
}

/**
 * Map the orchestrator's classify payload (snake_case keys, target-specific
 * shape) into our FormValues, and report whether the result is "complete"
 * for the target — i.e. has every field needed to run without asking the
 * user for more. Incomplete payloads still get returned so we can pre-fill
 * the form with whatever was extracted.
 */
function mapPayloadToValues(
  fid: FunctionalityId,
  raw: unknown,
): { values: FormValues; complete: boolean } {
  const p = (raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {}) ?? {};
  const str = (k: string): string | undefined =>
    typeof p[k] === "string" && (p[k] as string).trim().length > 0
      ? (p[k] as string).trim()
      : undefined;
  const num = (k: string): number | undefined =>
    typeof p[k] === "number" && Number.isFinite(p[k] as number)
      ? (p[k] as number)
      : undefined;
  const bool = (k: string): boolean | undefined =>
    typeof p[k] === "boolean" ? (p[k] as boolean) : undefined;

  switch (fid) {
    case "generate-dsl": {
      const benchmark = str("benchmark_name");
      const slot_count = num("slot_count");
      return {
        values: { benchmark, slot_count },
        complete: Boolean(benchmark),
      };
    }
    case "optimize-config": {
      const benchmark = str("benchmark_name");
      const slot_count = num("slot_count");
      const hint = str("strategy_hint");
      const strategy: FormValues["strategy"] =
        hint === "stage_a" || hint === "ofat" || hint === "full"
          ? hint
          : undefined;
      return {
        values: { benchmark, slot_count, strategy },
        complete: Boolean(benchmark) && Boolean(strategy),
      };
    }
    case "verify-veclang": {
      const expression = str("baseline_expression") ?? str("expression");
      return { values: { expression }, complete: Boolean(expression) };
    }
    case "optimize-llm": {
      const expression = str("baseline_expression") ?? str("expression");
      const slot_count = num("slot_count");
      const max_iterations = num("max_iterations");
      const max_candidates =
        num("max_candidates_per_iteration") ?? num("max_candidates");
      const measure_execution = bool("measure_execution");
      const use_smt = bool("use_smt");
      return {
        values: {
          expression,
          slot_count,
          max_iterations,
          max_candidates,
          measure_execution,
          use_smt,
        },
        complete: Boolean(expression),
      };
    }
    case "explain-chehab": {
      const question = str("question");
      return { values: { question }, complete: Boolean(question) };
    }
  }
}

/**
 * Turn the form's structured values into a natural-language prompt that the
 * orchestrator can classify. Phrasing leans towards what the orchestrator's
 * worked-examples list (``agent_system.md``) recognises so dispatch is
 * unambiguous and the auto-run path fires without a clarify round-trip.
 */
function buildPromptFromValues(f: Functionality, v: FormValues): string {
  switch (f.id) {
    case "generate-dsl": {
      const slot = v.slot_count != null ? ` with slot_count=${v.slot_count}` : "";
      return `Compile and verify the Chehab DSL for benchmark "${v.benchmark}"${slot}.`;
    }
    case "verify-veclang":
      return `Verify this VecLang expression: ${(v.expression ?? "").trim()}`;
    case "optimize-config": {
      const parts: string[] = [];
      if (v.slot_count != null) parts.push(`slot_count=${v.slot_count}`);
      if (v.strategy) parts.push(`strategy=${v.strategy}`);
      const tail = parts.length ? ` (${parts.join(", ")})` : "";
      return `Find the best compiler configuration for "${v.benchmark}"${tail}.`;
    }
    case "optimize-llm": {
      const opts: string[] = [];
      if (v.max_iterations != null) opts.push(`max_iterations=${v.max_iterations}`);
      if (v.max_candidates != null)
        opts.push(`max_candidates_per_iteration=${v.max_candidates}`);
      if (v.use_smt != null) opts.push(`use_smt=${v.use_smt}`);
      if (v.measure_execution != null)
        opts.push(`measure_execution=${v.measure_execution}`);
      const tail = opts.length ? ` (${opts.join(", ")})` : "";
      return `Use the LLM optimizer to rewrite this VecLang expression${tail}: ${(v.expression ?? "").trim()}`;
    }
    case "explain-chehab":
      return (v.question ?? "").trim();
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
