/**
 * Client-side SSE stream reader for POST-based agent streaming.
 *
 * The native `EventSource` API only supports GET and cannot pass request
 * bodies or custom headers, so we use `fetch` + a manual SSE frame parser.
 * Stream format: newline-delimited blocks separated by a blank line, where
 * each block carries `event: <name>` and `data: <json>` lines (plus
 * optional `: comment` keepalive frames which we skip).
 */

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
  | { type: "done"; reason: "completed" | "cancelled" | "error" };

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
