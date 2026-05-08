/**
 * Client-side SSE stream reader for POST-based agent streaming.
 *
 * The native `EventSource` API only supports GET and cannot pass request
 * bodies or custom headers, so we use `fetch` + a manual SSE frame parser.
 * Stream format: newline-delimited blocks separated by a blank line, where
 * each block carries `event: <name>` and `data: <json>` lines (plus
 * optional `: comment` keepalive frames which we skip).
 */

import type { CheckpointNode } from "@/lib/api";
import type { EvolutionTraceEntry } from "@/lib/types";

export type AgentStreamEvent =
  | { type: "start"; request_id: string; agent: string }
  | { type: "thinking"; delta: string }
  | { type: "token"; delta: string }
  | {
      type: "tool_call";
      id: string;
      tool: string | null;
      args?: unknown;
      args_delta?: string | null;
      partial: boolean;
    }
  | { type: "tool_result"; id: string; result: unknown; error: string | null }
  | { type: "error"; message: string; kind: string }
  | { type: "done"; reason: "completed" | "cancelled" | "error" }
  // Emitted when a provider opens a resumable session (e.g. codex thread.started).
  // The frontend stores ``thread_id`` so it can offer a "Continue" button if the
  // stream errors out partway through.
  | {
      type: "provider_session";
      provider: string;
      thread_id: string;
      resumable: boolean;
    }
  // --- Loop-2 workflow events (optimize-llm) ---
  | { type: "baseline"; expression: string; objective: unknown; execution: unknown }
  | { type: "iteration_start"; iteration: number; of_total: number }
  | { type: "proposer_start"; iteration: number }
  | { type: "proposer_candidates"; iteration: number; count: number }
  | { type: "candidate_proposed"; iteration: number; index: number; expression: string }
  | { type: "candidate_verified"; iteration: number; index: number; verified: WorkflowVerified }
  | { type: "candidate_rejected"; iteration: number; index: number; verified: WorkflowVerified }
  | {
      type: "candidate_measured";
      iteration: number;
      index: number;
      expression: string;
      execution: WorkflowExecution | null;
      execution_error: string | null;
    }
  | {
      type: "iteration_end";
      iteration: number;
      verified_count: number;
      rejected_count: number;
      error?: string;
      reason?: string;
    }
  | { type: "selection_start"; total_verified: number }
  | {
      type: "selection";
      choice_index: number;
      chosen_expression: string;
      rationale: string;
      error?: string;
    }
  | {
      type: "result";
      chosen_expression: string;
      verified_count: number;
      rejected_count: number;
      iterations: number;
    }
  // --- fhe-evolve live streaming events (/api/evolve/stream) ---
  | {
      type: "evolve_baseline";
      benchmark: string;
      expression: string;
      iterations: number;
      output_dir: string;
      request_id: string;
    }
  | { type: "iteration"; entry: EvolutionTraceEntry }
  | {
      type: "checkpoint";
      iteration: number;
      archive: string[];
      nodes: CheckpointNode[];
      edges: Array<{ source: string; target: string }>;
    }
  | {
      type: "evolve_result";
      best_id?: string | null;
      best_code: string | null;
      best_metrics: Record<string, number | string | boolean | null>;
      total_iterations: number;
      elapsed_seconds: number;
      cancelled: boolean;
    }
  // --- 2-grpo per-step + summary events (replayed from disk by the
  //     history page; not produced by an SSE endpoint). The same ``result``
  //     event name is used here as in loop-2 above — disambiguated by
  //     payload shape (``final_expression`` vs ``chosen_expression``).
  | {
      type: "step";
      step: number;
      rule: string;
      target_id?: number;
      direction?: string;
      expr_before: string;
      expr_after: string;
      cost_before: number | null;
      cost_after: number | null;
      prompt?: string | null;
      raw_output?: string | null;
      think?: string | null;
      parsed_action_index?: number | null;
      generate_seconds?: number | null;
    }
  | {
      type: "result";
      variant: string;
      prompt_include_cot: boolean;
      initial_expression: string;
      final_expression: string;
      initial_cost: number | null;
      final_cost: number | null;
      cost_delta: number | null;
      steps_taken: number;
      stopped_reason: string;
      total_seconds?: number;
    };

export interface WorkflowObjective {
  multiplicative_depth: number;
  total_ops: number;
  num_muls: number;
  num_adds: number;
  num_rotates: number;
  tree_depth: number;
  num_symbols: number;
}

export interface WorkflowExecution {
  execution_time_ms: number | null;
  remaining_noise_budget: number | null;
  multiplicative_depth: number | null;
}

export interface WorkflowVerified {
  expression: string;
  source: string;
  parse_ok: boolean;
  random_testing_ok: boolean;
  smt_ok: boolean | null;
  notes: string | null;
  execution_error: string | null;
  objective: WorkflowObjective | null;
  execution: WorkflowExecution | null;
}

export interface OpenStreamOptions {
  path: string;                         // absolute path like /api/agent/stream/explain
  body: unknown;                        // JSON payload
  apiBase?: string;                     // defaults to NEXT_PUBLIC_API_BASE or localhost:8000
  signal?: AbortSignal;                 // to abort the fetch (primary cancel path)
  onEvent: (ev: AgentStreamEvent) => void;
  onNetworkError?: (err: unknown) => void;
}

const DEFAULT_API_BASE =
  (typeof process !== "undefined" && process.env.NEXT_PUBLIC_API_BASE) ||
  "http://localhost:8000";

/**
 * Open one SSE stream, POST the body, and dispatch each parsed event to
 * `onEvent`. Resolves when the stream ends (either because the server sent
 * a `done` event, the response closed, or the caller aborted). Never
 * throws for well-formed aborts; callers watch `signal.aborted` if they
 * need the distinction.
 */
export async function openAgentStream(opts: OpenStreamOptions): Promise<void> {
  const base = opts.apiBase ?? DEFAULT_API_BASE;
  const url = `${base}${opts.path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(opts.body),
      signal: opts.signal,
      cache: "no-store",
    });
  } catch (err) {
    if ((err as { name?: string })?.name === "AbortError") return;
    opts.onNetworkError?.(err);
    return;
  }
  if (!response.ok || !response.body) {
    const text = await response.text().catch(() => "");
    opts.onNetworkError?.(new Error(`HTTP ${response.status}: ${text.slice(0, 400)}`));
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      // SSE frames are separated by `\n\n` (or `\r\n\r\n`). Normalise CRLF
      // then split; keep the trailing partial frame in `buffer`.
      buffer = buffer.replace(/\r\n/g, "\n");
      let sepIdx: number;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const rawFrame = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        const frame = parseSseFrame(rawFrame);
        if (!frame) continue;
        const ev = toAgentEvent(frame);
        if (ev) opts.onEvent(ev);
      }
    }
  } catch (err) {
    if ((err as { name?: string })?.name === "AbortError") return;
    opts.onNetworkError?.(err);
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore
    }
  }
}

interface ParsedFrame {
  event: string;
  data: string;
}

function parseSseFrame(raw: string): ParsedFrame | null {
  // Lines beginning with `:` are comments (keepalives); skip pure-comment
  // frames entirely. Otherwise collect the last `event:` value and the
  // concatenation of `data:` lines (SSE permits multiple data lines per
  // frame; we join with \n as per the spec).
  let event = "message";
  const dataLines: string[] = [];
  for (const line of raw.split("\n")) {
    if (line.length === 0) continue;
    if (line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    if (colon === -1) continue;
    const field = line.slice(0, colon);
    // Per SSE spec: one optional space after the colon.
    const value = line.slice(colon + 1).replace(/^ /, "");
    if (field === "event") event = value;
    else if (field === "data") dataLines.push(value);
  }
  if (dataLines.length === 0) return null;
  return { event, data: dataLines.join("\n") };
}

function toAgentEvent(frame: ParsedFrame): AgentStreamEvent | null {
  let data: unknown;
  try {
    data = JSON.parse(frame.data);
  } catch {
    return null;
  }
  const d = data as Record<string, unknown>;
  switch (frame.event) {
    case "start":
      return {
        type: "start",
        request_id: String(d.request_id ?? ""),
        agent: String(d.agent ?? ""),
      };
    case "thinking":
      return { type: "thinking", delta: String(d.delta ?? "") };
    case "token":
      return { type: "token", delta: String(d.delta ?? "") };
    case "tool_call":
      return {
        type: "tool_call",
        id: String(d.id ?? ""),
        tool: d.tool == null ? null : String(d.tool),
        args: d.args,
        args_delta: d.args_delta == null ? undefined : String(d.args_delta),
        partial: Boolean(d.partial),
      };
    case "tool_result":
      return {
        type: "tool_result",
        id: String(d.id ?? ""),
        result: d.result,
        error: d.error == null ? null : String(d.error),
      };
    case "provider_session":
      return {
        type: "provider_session",
        provider: String(d.provider ?? ""),
        thread_id: String(d.thread_id ?? ""),
        resumable: Boolean(d.resumable ?? true),
      };
    case "error":
      return {
        type: "error",
        message: String(d.message ?? "unknown error"),
        kind: String(d.kind ?? "unknown"),
      };
    case "done": {
      const reason = String(d.reason ?? "completed");
      return {
        type: "done",
        reason:
          reason === "cancelled" || reason === "error" || reason === "completed"
            ? (reason as "completed" | "cancelled" | "error")
            : "completed",
      };
    }
    case "baseline":
      return {
        type: "baseline",
        expression: String(d.expression ?? ""),
        objective: d.objective,
        execution: d.execution,
      };
    case "iteration_start":
      return {
        type: "iteration_start",
        iteration: Number(d.iteration ?? 0),
        of_total: Number(d.of_total ?? 0),
      };
    case "proposer_start":
      return { type: "proposer_start", iteration: Number(d.iteration ?? 0) };
    case "proposer_candidates":
      return {
        type: "proposer_candidates",
        iteration: Number(d.iteration ?? 0),
        count: Number(d.count ?? 0),
      };
    case "candidate_proposed":
      return {
        type: "candidate_proposed",
        iteration: Number(d.iteration ?? 0),
        index: Number(d.index ?? 0),
        expression: String(d.expression ?? ""),
      };
    case "candidate_verified":
    case "candidate_rejected":
      return {
        type: frame.event === "candidate_verified" ? "candidate_verified" : "candidate_rejected",
        iteration: Number(d.iteration ?? 0),
        index: Number(d.index ?? 0),
        verified: d.verified as WorkflowVerified,
      };
    case "candidate_measured":
      return {
        type: "candidate_measured",
        iteration: Number(d.iteration ?? 0),
        index: Number(d.index ?? 0),
        expression: String(d.expression ?? ""),
        execution: (d.execution ?? null) as WorkflowExecution | null,
        execution_error: d.execution_error == null ? null : String(d.execution_error),
      };
    case "iteration_end":
      return {
        type: "iteration_end",
        iteration: Number(d.iteration ?? 0),
        verified_count: Number(d.verified_count ?? 0),
        rejected_count: Number(d.rejected_count ?? 0),
        error: d.error == null ? undefined : String(d.error),
        reason: d.reason == null ? undefined : String(d.reason),
      };
    case "selection_start":
      return { type: "selection_start", total_verified: Number(d.total_verified ?? 0) };
    case "selection":
      return {
        type: "selection",
        choice_index: Number(d.choice_index ?? 0),
        chosen_expression: String(d.chosen_expression ?? ""),
        rationale: String(d.rationale ?? ""),
        error: d.error == null ? undefined : String(d.error),
      };
    case "result":
      return {
        type: "result",
        chosen_expression: String(d.chosen_expression ?? ""),
        verified_count: Number(d.verified_count ?? 0),
        rejected_count: Number(d.rejected_count ?? 0),
        iterations: Number(d.iterations ?? 0),
      };
    case "evolve_baseline":
      return {
        type: "evolve_baseline",
        benchmark: String(d.benchmark ?? ""),
        expression: String(d.expression ?? ""),
        iterations: Number(d.iterations ?? 0),
        output_dir: String(d.output_dir ?? ""),
        request_id: String(d.request_id ?? ""),
      };
    case "iteration":
      return { type: "iteration", entry: d as unknown as EvolutionTraceEntry };
    case "checkpoint":
      return {
        type: "checkpoint",
        iteration: Number(d.iteration ?? -1),
        archive: Array.isArray(d.archive) ? (d.archive as string[]) : [],
        nodes: Array.isArray(d.nodes) ? (d.nodes as CheckpointNode[]) : [],
        edges: Array.isArray(d.edges)
          ? (d.edges as Array<{ source: string; target: string }>)
          : [],
      };
    case "evolve_result":
      return {
        type: "evolve_result",
        best_id: d.best_id == null ? null : String(d.best_id),
        best_code: d.best_code == null ? null : String(d.best_code),
        best_metrics:
          d.best_metrics && typeof d.best_metrics === "object"
            ? (d.best_metrics as Record<string, number | string | boolean | null>)
            : {},
        total_iterations: Number(d.total_iterations ?? 0),
        elapsed_seconds: Number(d.elapsed_seconds ?? 0),
        cancelled: Boolean(d.cancelled),
      };
    default:
      return null;
  }
}

/**
 * Cancel an in-flight stream by request_id via the backup HTTP endpoint.
 * Client aborts via AbortController remain the primary cancel path; this
 * is for cases where a buffering proxy delays the client close.
 */
export async function cancelAgentStream(
  requestId: string,
  apiBase?: string,
): Promise<boolean> {
  const base = apiBase ?? DEFAULT_API_BASE;
  const url = `${base}/api/agent/stream/cancel?request_id=${encodeURIComponent(requestId)}`;
  try {
    const res = await fetch(url, { method: "POST" });
    if (!res.ok) return false;
    const body = (await res.json()) as { cancelled?: boolean };
    return Boolean(body.cancelled);
  } catch {
    return false;
  }
}
