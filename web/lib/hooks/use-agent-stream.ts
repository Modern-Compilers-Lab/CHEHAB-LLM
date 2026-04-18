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
}

export interface UseAgentStreamResult {
  status: StreamStatus;
  requestId: string | null;
  answer: string;
  thinking: string;
  toolCalls: ToolCallRecord[];
  errorMessage: string | null;
  start: (path: string, body: unknown) => void;
  stop: () => void;
  reset: () => void;
}

export function useAgentStream(): UseAgentStreamResult {
  const [status, setStatus] = useState<StreamStatus>("idle");
  const [requestId, setRequestId] = useState<string | null>(null);
  const [answer, setAnswer] = useState("");
  const [thinking, setThinking] = useState("");
  const [toolCalls, setToolCalls] = useState<ToolCallRecord[]>([]);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Per-stream mutable state. Keeping these in refs means token bursts do
  // not trigger per-token React renders.
  const answerBuf = useRef("");
  const thinkingBuf = useRef("");
  const toolCallsMap = useRef<Map<string, ToolCallRecord>>(new Map());
  const toolCallsOrder = useRef<string[]>([]);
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
    });
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    answerBuf.current = "";
    thinkingBuf.current = "";
    toolCallsMap.current = new Map();
    toolCallsOrder.current = [];
    requestIdRef.current = null;
    setAnswer("");
    setThinking("");
    setToolCalls([]);
    setErrorMessage(null);
    setRequestId(null);
    setStatus("idle");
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

  const start = useCallback(
    (path: string, body: unknown) => {
      reset();
      setStatus("connecting");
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
          case "token": {
            if (ev.delta) {
              answerBuf.current += ev.delta;
              if (status !== "streaming") setStatus("streaming");
              scheduleFlush();
            }
            break;
          }
          case "thinking": {
            thinkingBuf.current += ev.delta ?? "";
            scheduleFlush();
            break;
          }
          case "tool_call": {
            const existing = toolCallsMap.current.get(ev.id);
            if (!existing) {
              toolCallsOrder.current.push(ev.id);
              toolCallsMap.current.set(ev.id, {
                id: ev.id,
                tool: ev.tool ?? null,
                args: ev.args,
                argsDelta: ev.args_delta ?? "",
                status: "running",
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
    [reset, scheduleFlush, status],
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
    errorMessage,
    start,
    stop,
    reset,
  };
}
