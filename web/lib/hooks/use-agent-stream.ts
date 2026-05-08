/**
 * React hook that drives one agent SSE stream with buffered, throttled
 * React state updates so token bursts don't jank the UI.
 *
 * Exposes three separate buffers:
 *   - `answer`   - user-visible output (concatenated token deltas)
 *   - `thinking` - agent reasoning (concatenated thinking deltas)
 *   - `toolCalls` - list of tool calls with optional results
 *
 * Plus lifecycle flags (`status`) and a `stop()` function that aborts the
 * fetch AND posts a backup cancel request so both buffered-proxy and
 * direct connections terminate cleanly.
 *
 * Update throttling: tokens accumulate into refs; a `requestAnimationFrame`
 * tick flushes the refs into React state. This keeps React renders bounded
 * by screen refresh rate (~60 Hz) regardless of token arrival rate.
 */

"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  openAgentStream,
  cancelAgentStream,
  type AgentStreamEvent,
  type WorkflowVerified,
  type WorkflowExecution,
} from "@/lib/stream";

export type StreamStatus =
  | "idle"
  | "connecting"
  | "thinking"     // stream open, no visible tokens yet
  | "streaming"    // tokens arriving
  | "completed"
  | "cancelled"
  | "error";

export interface ToolCallRecord {
  id: string;
  tool: string | null;
  args?: unknown;
  argsDelta: string;       // concatenated args fragments for partial renders
  result?: unknown;
  error?: string | null;
  status: "running" | "completed" | "error";
  preThinking?: string;    // real thinking that arrived before this tool call started
}

/**
 * Per-iteration bucket for Loop-2 workflow events. Built as the stream
 * arrives so the UI can show each iteration's proposer output, verification
 * verdicts, and measurements live.
 */
export interface IterationRecord {
  iteration: number;
  ofTotal: number;
  proposerStarted: boolean;
  proposedCount: number | null;
  verified: Array<{ index: number; verified: WorkflowVerified; measured?: WorkflowExecution | null; measureError?: string | null }>;
  rejected: Array<{ index: number; verified: WorkflowVerified }>;
  closed: boolean;
  closeReason?: string;
  error?: string;
}

export interface WorkflowState {
  baseline: { expression: string; objective: unknown; execution: unknown } | null;
  iterations: IterationRecord[];
  selection: { choiceIndex: number; chosenExpression: string; rationale: string; error?: string } | null;
  result: { chosenExpression: string; verifiedCount: number; rejectedCount: number; iterations: number } | null;
}

export interface ProviderSessionRef {
  provider: string;
  threadId: string;
  resumable: boolean;
  // The body that started the original run, so a resume call can re-use
  // benchmark / model / expression without the caller having to re-thread
  // them through the UI.
  startedFrom?: { path: string; body: unknown };
}

export interface UseAgentStreamResult {
  status: StreamStatus;
  requestId: string | null;
  answer: string;
  thinking: string;
  toolCalls: ToolCallRecord[];
  workflow: WorkflowState;
  errorMessage: string | null;
  /** Provider-native session captured mid-stream (e.g. codex thread_id). */
  session: ProviderSessionRef | null;
  /** True once the model has emitted at least one thinking delta in this run.
   * Used by the UI to show a "Thinking model" badge. */
  hasThinking: boolean;
  start: (path: string, body: unknown) => void;
  stop: () => void;
  reset: () => void;
  /** Resume a prior provider session. Only meaningful when ``session.resumable``. */
  resume: (continuation?: string) => void;
}

const emptyWorkflow: WorkflowState = {
  baseline: null,
  iterations: [],
  selection: null,
  result: null,
};

export function useAgentStream(): UseAgentStreamResult {
  const [status, setStatus] = useState<StreamStatus>("idle");
  const [requestId, setRequestId] = useState<string | null>(null);
  const [answer, setAnswer] = useState("");
  const [thinking, setThinking] = useState("");
  const [toolCalls, setToolCalls] = useState<ToolCallRecord[]>([]);
  const [workflow, setWorkflow] = useState<WorkflowState>(emptyWorkflow);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [session, setSession] = useState<ProviderSessionRef | null>(null);
  const [hasThinking, setHasThinking] = useState(false);
  // Remember the last (path, body) pair so resume() can re-derive the
  // benchmark + model from it without forcing the caller to thread them
  // through. Persists across resume cycles so a chain of resumes works.
  const lastStartRef = useRef<{ path: string; body: unknown } | null>(null);

  // Per-stream mutable state. Keeping these in refs means token bursts do
  // not trigger per-token React renders.
  const answerBuf = useRef("");
  // thinkingBuf holds only the CURRENT thinking segment (resets when a new
  // tool call starts). The captured segment is stored on ToolCallRecord.preThinking.
  const thinkingBuf = useRef("");
  const toolCallsMap = useRef<Map<string, ToolCallRecord>>(new Map());
  const toolCallsOrder = useRef<string[]>([]);
  const workflowRef = useRef<WorkflowState>(emptyWorkflow);
  const abortRef = useRef<AbortController | null>(null);
  const rafScheduled = useRef<boolean>(false);
  const requestIdRef = useRef<string | null>(null);

  const scheduleFlush = useCallback(() => {
    if (rafScheduled.current) return;
    rafScheduled.current = true;
    // Use rAF when available (browser); otherwise a 16ms setTimeout fallback.
    const raf =
      typeof window !== "undefined" && typeof window.requestAnimationFrame === "function"
        ? window.requestAnimationFrame
        : (cb: FrameRequestCallback) => setTimeout(() => cb(performance.now()), 16) as unknown as number;
    raf(() => {
      rafScheduled.current = false;
      // Flush token + thinking buffers into React state.
      setAnswer(answerBuf.current);
      setThinking(thinkingBuf.current);
      // Tool calls: emit an ordered snapshot.
      const ordered = toolCallsOrder.current
        .map((id) => toolCallsMap.current.get(id))
        .filter((r): r is ToolCallRecord => r !== undefined);
      setToolCalls(ordered);
      // Workflow snapshot: shallow-copy the ref so React sees a new value.
      setWorkflow({
        baseline: workflowRef.current.baseline,
        iterations: workflowRef.current.iterations.map((it) => ({ ...it, verified: [...it.verified], rejected: [...it.rejected] })),
        selection: workflowRef.current.selection,
        result: workflowRef.current.result,
      });
    });
  }, []);

  const ensureIteration = useCallback((iteration: number, ofTotal: number): IterationRecord => {
    const existing = workflowRef.current.iterations.find((it) => it.iteration === iteration);
    if (existing) {
      if (existing.ofTotal === 0 && ofTotal > 0) existing.ofTotal = ofTotal;
      return existing;
    }
    const rec: IterationRecord = {
      iteration,
      ofTotal,
      proposerStarted: false,
      proposedCount: null,
      verified: [],
      rejected: [],
      closed: false,
    };
    workflowRef.current.iterations.push(rec);
    return rec;
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    answerBuf.current = "";
    thinkingBuf.current = "";
    toolCallsMap.current = new Map();
    toolCallsOrder.current = [];
    workflowRef.current = {
      baseline: null,
      iterations: [],
      selection: null,
      result: null,
    };
    requestIdRef.current = null;
    setAnswer("");
    setThinking("");
    setToolCalls([]);
    setWorkflow(emptyWorkflow);
    setErrorMessage(null);
    setRequestId(null);
    setSession(null);
    setHasThinking(false);
    setStatus("idle");
  }, []);

  // Soft reset for resume: keep the prior transcript (toolCalls / answer /
  // thinking) so the user sees continuity, but clear error state and the
  // pending stream so a fresh fetch can attach.
  const resetForResume = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    requestIdRef.current = null;
    setRequestId(null);
    setErrorMessage(null);
    setStatus("connecting");
  }, []);

  const stop = useCallback(() => {
    const rid = requestIdRef.current;
    abortRef.current?.abort();
    // Also post the backup cancel endpoint: client aborts can be delayed
    // by a buffering proxy but the cancel endpoint is an out-of-band kill.
    if (rid) {
      // Fire-and-forget; if the request already finished we just get false.
      void cancelAgentStream(rid);
    }
    setStatus("cancelled");
  }, []);

  const openStreamWithHandlers = useCallback(
    (path: string, body: unknown) => {
      const controller = new AbortController();
      abortRef.current = controller;

      const handleEvent = (ev: AgentStreamEvent) => {
        switch (ev.type) {
          case "start": {
            requestIdRef.current = ev.request_id;
            setRequestId(ev.request_id);
            setStatus("thinking");
            break;
          }
          case "provider_session": {
            setSession({
              provider: ev.provider,
              threadId: ev.thread_id,
              resumable: ev.resumable,
              startedFrom: lastStartRef.current ?? undefined,
            });
            break;
          }
          case "token": {
            if (ev.delta) {
              answerBuf.current += ev.delta;
              setStatus((prev) => (prev === "streaming" ? prev : "streaming"));
              scheduleFlush();
            }
            break;
          }
          case "thinking": {
            thinkingBuf.current += ev.delta ?? "";
            setHasThinking((prev) => (prev ? prev : true));
            scheduleFlush();
            break;
          }
          case "tool_call": {
            const existing = toolCallsMap.current.get(ev.id);
            if (!existing) {
              toolCallsOrder.current.push(ev.id);
              // Capture whatever thinking accumulated since the last tool call.
              const preThinking = thinkingBuf.current || undefined;
              thinkingBuf.current = "";  // reset segment for the next tool call
              toolCallsMap.current.set(ev.id, {
                id: ev.id,
                tool: ev.tool ?? null,
                args: ev.args,
                argsDelta: ev.args_delta ?? "",
                status: "running",
                preThinking,
              });
            } else {
              // Merge: partial updates fill in tool name and args incrementally.
              if (ev.tool && !existing.tool) existing.tool = ev.tool;
              if (ev.args !== undefined) existing.args = ev.args;
              if (typeof ev.args_delta === "string") existing.argsDelta += ev.args_delta;
              toolCallsMap.current.set(ev.id, existing);
            }
            scheduleFlush();
            break;
          }
          case "tool_result": {
            const existing = toolCallsMap.current.get(ev.id);
            if (existing) {
              existing.result = ev.result;
              existing.error = ev.error;
              existing.status = ev.error ? "error" : "completed";
              toolCallsMap.current.set(ev.id, existing);
              scheduleFlush();
            }
            break;
          }
          case "baseline": {
            workflowRef.current.baseline = {
              expression: ev.expression,
              objective: ev.objective,
              execution: ev.execution,
            };
            scheduleFlush();
            break;
          }
          case "iteration_start": {
            ensureIteration(ev.iteration, ev.of_total);
            scheduleFlush();
            break;
          }
          case "proposer_start": {
            const it = ensureIteration(ev.iteration, 0);
            it.proposerStarted = true;
            scheduleFlush();
            break;
          }
          case "proposer_candidates": {
            const it = ensureIteration(ev.iteration, 0);
            it.proposedCount = ev.count;
            scheduleFlush();
            break;
          }
          case "candidate_proposed": {
            // nothing to record yet; verified/rejected carries the useful payload.
            break;
          }
          case "candidate_verified": {
            const it = ensureIteration(ev.iteration, 0);
            it.verified.push({ index: ev.index, verified: ev.verified });
            scheduleFlush();
            break;
          }
          case "candidate_rejected": {
            const it = ensureIteration(ev.iteration, 0);
            it.rejected.push({ index: ev.index, verified: ev.verified });
            scheduleFlush();
            break;
          }
          case "candidate_measured": {
            const it = ensureIteration(ev.iteration, 0);
            const row = it.verified.find((r) => r.index === ev.index);
            if (row) {
              row.measured = ev.execution;
              row.measureError = ev.execution_error;
            }
            scheduleFlush();
            break;
          }
          case "iteration_end": {
            const it = ensureIteration(ev.iteration, 0);
            it.closed = true;
            it.closeReason = ev.reason;
            it.error = ev.error;
            scheduleFlush();
            break;
          }
          case "selection_start": {
            // No-op; rendered as "Selecting best candidate…" when selection is null
            // but status is still streaming.
            break;
          }
          case "selection": {
            workflowRef.current.selection = {
              choiceIndex: ev.choice_index,
              chosenExpression: ev.chosen_expression,
              rationale: ev.rationale,
              error: ev.error,
            };
            scheduleFlush();
            break;
          }
          case "result": {
            // ``result`` is shared between loop-2 (chosen_expression + counts)
            // and GRPO (final_expression + cost stats). This hook only feeds
            // the loop-2 workflow panel, so skip the GRPO shape.
            if (!("chosen_expression" in ev)) break;
            workflowRef.current.result = {
              chosenExpression: ev.chosen_expression,
              verifiedCount: ev.verified_count,
              rejectedCount: ev.rejected_count,
              iterations: ev.iterations,
            };
            scheduleFlush();
            break;
          }
          case "error": {
            setErrorMessage(ev.message);
            setStatus("error");
            break;
          }
          case "done": {
            setStatus((prev) => {
              if (ev.reason === "cancelled") return "cancelled";
              if (ev.reason === "error") return "error";
              // If no tokens ever arrived but a done with 'completed' came
              // in, we still call it completed (tool-only runs).
              return prev === "error" ? "error" : "completed";
            });
            break;
          }
        }
      };

      void openAgentStream({
        path,
        body,
        signal: controller.signal,
        onEvent: handleEvent,
        onNetworkError: (err) => {
          setErrorMessage(err instanceof Error ? err.message : String(err));
          setStatus("error");
        },
      });
    },
    [scheduleFlush, ensureIteration],
  );

  const start = useCallback(
    (path: string, body: unknown) => {
      reset();
      lastStartRef.current = { path, body };
      setStatus("connecting");
      openStreamWithHandlers(path, body);
    },
    [reset, openStreamWithHandlers],
  );

  const resume = useCallback(
    (continuation?: string) => {
      const sess = session;
      if (!sess || !sess.resumable || !sess.threadId) return;
      const origin = sess.startedFrom?.body as Record<string, unknown> | undefined;
      // Re-use benchmark / model / expression from the original start so the
      // server can locate the same workspace and prompt context.
      const body = {
        provider: sess.provider,
        thread_id: sess.threadId,
        benchmark: String(origin?.benchmark ?? ""),
        expression: String(origin?.expression ?? ""),
        model: origin?.model,
        full_auto: origin?.full_auto ?? true,
        ...(continuation ? { message: continuation } : {}),
      };
      resetForResume();
      openStreamWithHandlers("/api/agent/stream/resume-agentic", body);
    },
    [session, resetForResume, openStreamWithHandlers],
  );

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  return {
    status,
    requestId,
    answer,
    thinking,
    toolCalls,
    workflow,
    errorMessage,
    session,
    hasThinking,
    start,
    stop,
    reset,
    resume,
  };
}
