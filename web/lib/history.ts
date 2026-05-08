/**
 * Typed client for /api/history.
 *
 * Saved runs live under results/sessions/{solution}/{run_id}/ on the server
 * (see web/server/sessions.py). The list endpoint returns lightweight
 * metadata; the events endpoint streams the saved SSE events back with no
 * timing delays so the viewer can rebuild the same ChatPanel the live run
 * showed.
 */

import { API_BASE } from "./api";
import type { AgentStreamEvent } from "./stream";

export type SolutionId = "1-mcp" | "2-grpo" | "3-agentic" | "4-evolve";

export type SessionStatus = "running" | "completed" | "cancelled" | "error";

export interface SessionMeta {
  run_id: string;
  solution: SolutionId;
  started_at: number;
  finished_at: number | null;
  status: SessionStatus;
  agent: string | null;
  prompt: string | null;
  benchmark: string | null;
  slot_count: number | null;
  model: string | null;
  provider: string | null;
  thread_id: string | null;
  extra: Record<string, unknown>;
  summary: Record<string, unknown>;
  event_count: number;
}

export interface ListResponse {
  items: SessionMeta[];
  limit: number;
  offset: number;
}

export interface ListOptions {
  solution?: SolutionId;
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
}

export async function listSessions(opts: ListOptions = {}): Promise<SessionMeta[]> {
  const params = new URLSearchParams();
  if (opts.solution) params.set("solution", opts.solution);
  if (opts.limit != null) params.set("limit", String(opts.limit));
  if (opts.offset != null) params.set("offset", String(opts.offset));
  const qs = params.toString();
  const res = await fetch(`${API_BASE}/api/history${qs ? "?" + qs : ""}`, {
    cache: "no-store",
    signal: opts.signal,
  });
  if (!res.ok) {
    throw new Error(`/api/history ${res.status}: ${await safeText(res)}`);
  }
  const data = (await res.json()) as ListResponse;
  return data.items;
}

export async function getSession(
  solution: SolutionId,
  runId: string,
  opts: { signal?: AbortSignal } = {},
): Promise<SessionMeta> {
  const res = await fetch(
    `${API_BASE}/api/history/${solution}/${encodeURIComponent(runId)}`,
    { cache: "no-store", signal: opts.signal },
  );
  if (!res.ok) {
    throw new Error(`getSession ${res.status}: ${await safeText(res)}`);
  }
  return res.json() as Promise<SessionMeta>;
}

export async function deleteSession(
  solution: SolutionId,
  runId: string,
): Promise<void> {
  const res = await fetch(
    `${API_BASE}/api/history/${solution}/${encodeURIComponent(runId)}`,
    { method: "DELETE" },
  );
  if (!res.ok && res.status !== 404) {
    throw new Error(`deleteSession ${res.status}: ${await safeText(res)}`);
  }
}

export type HistoryEnvelope =
  | { type: "history_start"; run_id: string; solution: string; agent: string | null; started_at: number; finished_at: number | null; status: SessionStatus }
  | { type: "history_done"; run_id: string; solution: string; status: SessionStatus }
  | AgentStreamEvent;

export interface StreamSavedOptions {
  signal?: AbortSignal;
  onEvent: (ev: HistoryEnvelope) => void;
  onNetworkError?: (err: unknown) => void;
}

/**
 * Stream a saved run as SSE. Each event is dispatched to ``onEvent`` as a
 * typed envelope; the viewer can feed the same event into the same reducer
 * the live page uses.
 */
export async function streamSavedEvents(
  solution: SolutionId,
  runId: string,
  opts: StreamSavedOptions,
): Promise<void> {
  const url = `${API_BASE}/api/history/${solution}/${encodeURIComponent(runId)}/events`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: "GET",
      headers: { Accept: "text/event-stream" },
      cache: "no-store",
      signal: opts.signal,
    });
  } catch (err) {
    if ((err as { name?: string })?.name === "AbortError") return;
    opts.onNetworkError?.(err);
    return;
  }
  if (!response.ok || !response.body) {
    opts.onNetworkError?.(new Error(`HTTP ${response.status}: ${await safeText(response)}`));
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
      buffer = buffer.replace(/\r\n/g, "\n");
      let sep: number;
      while ((sep = buffer.indexOf("\n\n")) !== -1) {
        const raw = buffer.slice(0, sep);
        buffer = buffer.slice(sep + 2);
        const frame = parseFrame(raw);
        if (!frame) continue;
        opts.onEvent({ type: frame.event, ...frame.data } as HistoryEnvelope);
      }
    }
  } catch (err) {
    if ((err as { name?: string })?.name === "AbortError") return;
    opts.onNetworkError?.(err);
  }
}

function parseFrame(raw: string): { event: string; data: Record<string, unknown> } | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of raw.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^\s/, ""));
  }
  if (dataLines.length === 0) return null;
  try {
    return { event, data: JSON.parse(dataLines.join("\n")) };
  } catch {
    return null;
  }
}

async function safeText(res: Response): Promise<string> {
  try {
    return (await res.text()).slice(0, 400);
  } catch {
    return "";
  }
}

const SOLUTION_LABEL: Record<SolutionId, string> = {
  "1-mcp": "FHE-Assistant",
  "2-grpo": "GRPO",
  "3-agentic": "FHE-Agentic",
  "4-evolve": "FHE-Evolve",
};

export function solutionLabel(id: SolutionId): string {
  return SOLUTION_LABEL[id] ?? id;
}

export function isSolutionId(value: string): value is SolutionId {
  return value === "1-mcp" || value === "2-grpo" || value === "3-agentic" || value === "4-evolve";
}

export function formatRelativeTime(epochSeconds: number): string {
  const diff = Date.now() / 1000 - epochSeconds;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  if (diff < 86400 * 7) return `${Math.floor(diff / 86400)}d ago`;
  const d = new Date(epochSeconds * 1000);
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function formatDuration(meta: SessionMeta): string | null {
  if (meta.finished_at == null) return null;
  const seconds = Math.max(0, meta.finished_at - meta.started_at);
  if (seconds < 1) return "<1s";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rest = Math.round(seconds - mins * 60);
  return rest === 0 ? `${mins}m` : `${mins}m ${rest}s`;
}

/**
 * Pick a short, human-readable preview line for a session row. Falls back
 * through prompt → benchmark → agent name so every run has *something*.
 */
export function previewLabel(meta: SessionMeta): string {
  const p = (meta.prompt ?? "").trim();
  if (p) return p.length > 96 ? p.slice(0, 96) + "…" : p;
  if (meta.benchmark) {
    return meta.slot_count != null
      ? `${meta.benchmark} · slot_count=${meta.slot_count}`
      : meta.benchmark;
  }
  return meta.agent ?? meta.run_id.slice(0, 8);
}

/**
 * Best-effort one-line summary from the recorded terminal events. Used in
 * the history list to surface the chosen expression / best metric without
 * forcing the user to open the run.
 */
export function summaryLine(meta: SessionMeta): string | null {
  const s = meta.summary;
  if (!s) return null;
  const evolveResult = s.evolve_result as
    | { best_metrics?: Record<string, number | string | null>; total_iterations?: number }
    | undefined;
  if (evolveResult?.best_metrics) {
    const score = evolveResult.best_metrics["combined_score"] ?? evolveResult.best_metrics["score"];
    if (typeof score === "number") return `score ${score.toFixed(3)}`;
  }
  const result = s.result as
    | { chosen_expression?: string; iterations?: number }
    | undefined;
  if (result?.chosen_expression) {
    const expr = result.chosen_expression;
    return expr.length > 96 ? expr.slice(0, 96) + "…" : expr;
  }
  const selection = s.selection as { rationale?: string } | undefined;
  if (selection?.rationale) {
    return selection.rationale.length > 96
      ? selection.rationale.slice(0, 96) + "…"
      : selection.rationale;
  }
  return null;
}
