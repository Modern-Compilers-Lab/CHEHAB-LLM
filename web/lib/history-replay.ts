/**
 * Replay saved SSE events as a ChatMessage[] timeline.
 *
 * The four solutions all push their live conversation through the same
 * ChatPanel + ChatMessage shape, but each builds messages from a slightly
 * different mix of events. This module is a single, generic reducer that
 * understands the union of event types and produces a timeline that's
 * faithful enough to read back what happened — without forking the
 * (mode-specific) live context providers.
 *
 * If a future iteration wants pixel-exact parity with the live page for a
 * given solution, the right move is to extract that solution's reducer
 * here as a dedicated branch — the seam is already this module.
 */

import type { ChatMessage } from "./types";
import type { HistoryEnvelope } from "./history";

interface ReducerState {
  messages: ChatMessage[];
  /** Open assistant message id, if we're still appending tokens to one. */
  openAssistantId: string | null;
  openThink: string;
  iteration: number | null;
}

const newState = (): ReducerState => ({
  messages: [],
  openAssistantId: null,
  openThink: "",
  iteration: null,
});

function pushMessage(state: ReducerState, msg: ChatMessage): void {
  state.messages.push(msg);
  if (msg.role !== "assistant") {
    state.openAssistantId = null;
    state.openThink = "";
  }
}

function ensureAssistant(state: ReducerState, id: string, ts: number): ChatMessage {
  if (state.openAssistantId === id) {
    return state.messages[state.messages.length - 1];
  }
  const msg: ChatMessage = {
    id,
    role: "assistant",
    content: "",
    timestamp: ts,
  };
  state.messages.push(msg);
  state.openAssistantId = id;
  return msg;
}

/**
 * Apply one saved event to the reducer state. Returns ``true`` if the
 * messages array changed and the caller should re-render.
 */
export function applyEvent(state: ReducerState, ev: HistoryEnvelope, ts = Date.now()): boolean {
  switch (ev.type) {
    case "history_start":
    case "history_done":
    case "start":
    case "done":
      return false;

    case "thinking": {
      state.openThink += ev.delta;
      const msg = ensureAssistant(state, "answer", ts);
      msg.think = state.openThink;
      return true;
    }
    case "token": {
      const msg = ensureAssistant(state, "answer", ts);
      msg.content += ev.delta;
      return true;
    }

    case "tool_call": {
      const args = ev.args ?? ev.args_delta;
      pushMessage(state, {
        id: `tool:${ev.id}`,
        role: "tool",
        content: ev.tool ? `${ev.tool}(${formatArgs(args)})` : "tool call",
        timestamp: ts,
        metadata: { tool: ev.tool, args, partial: ev.partial },
      });
      return true;
    }
    case "tool_result": {
      pushMessage(state, {
        id: `tool_result:${ev.id}`,
        role: "tool",
        content: ev.error ? `error: ${ev.error}` : truncatePreview(ev.result),
        timestamp: ts,
        metadata: { result: ev.result, error: ev.error },
      });
      return true;
    }

    case "error": {
      pushMessage(state, {
        id: `err:${state.messages.length}`,
        role: "system",
        content: `${ev.kind || "error"}: ${ev.message}`,
        timestamp: ts,
        metadata: { kind: ev.kind },
      });
      return true;
    }

    // --- Loop-2 workflow events ----------------------------------------
    case "baseline":
      pushMessage(state, {
        id: `baseline`,
        role: "tool",
        content: `Baseline: ${ev.expression}`,
        timestamp: ts,
        metadata: { kind: "baseline", expression: ev.expression, objective: ev.objective, execution: ev.execution },
      });
      return true;
    case "iteration_start":
      state.iteration = ev.iteration;
      pushMessage(state, {
        id: `iter:${ev.iteration}:start`,
        role: "system",
        content: `Iteration ${ev.iteration} of ${ev.of_total}`,
        timestamp: ts,
        metadata: { kind: "iteration_start" },
      });
      return true;
    case "candidate_proposed":
      pushMessage(state, {
        id: `cand:${ev.iteration}:${ev.index}:proposed`,
        role: "tool",
        content: `Candidate #${ev.index}: ${ev.expression}`,
        timestamp: ts,
        metadata: { kind: "candidate_proposed", iteration: ev.iteration, index: ev.index, expression: ev.expression },
      });
      return true;
    case "candidate_verified":
      pushMessage(state, {
        id: `cand:${ev.iteration}:${ev.index}:verified`,
        role: "tool",
        content: `Candidate #${ev.index} verified`,
        timestamp: ts,
        metadata: { kind: "candidate_verified", iteration: ev.iteration, index: ev.index, verified: ev.verified },
      });
      return true;
    case "candidate_rejected":
      pushMessage(state, {
        id: `cand:${ev.iteration}:${ev.index}:rejected`,
        role: "tool",
        content: `Candidate #${ev.index} rejected`,
        timestamp: ts,
        metadata: { kind: "candidate_rejected", iteration: ev.iteration, index: ev.index, verified: ev.verified },
      });
      return true;
    case "selection":
      if (typeof ev.chosen_expression !== "string") return false;
      pushMessage(state, {
        id: `selection`,
        role: "assistant",
        content: ev.chosen_expression,
        timestamp: ts,
        metadata: { kind: "selection", rationale: ev.rationale, choice_index: ev.choice_index },
      });
      return true;
    case "result":
      // GRPO sessions also emit a ``result`` event but with a different
      // shape (``final_expression`` instead of ``chosen_expression``). We
      // skip those here — feeding ``content: undefined`` into ChatPanel
      // would crash on ``.trim()``.
      if (typeof ev.chosen_expression !== "string") return false;
      pushMessage(state, {
        id: `result`,
        role: "assistant",
        content: ev.chosen_expression,
        timestamp: ts,
        metadata: { kind: "result", verified: ev.verified_count, rejected: ev.rejected_count, iterations: ev.iterations },
      });
      return true;

    // --- 4-evolve events -----------------------------------------------
    case "evolve_baseline":
      pushMessage(state, {
        id: `evolve_baseline`,
        role: "tool",
        content: `Evolve baseline: ${ev.benchmark} (${ev.iterations} iterations)`,
        timestamp: ts,
        metadata: { kind: "evolve_baseline", benchmark: ev.benchmark, expression: ev.expression },
      });
      return true;
    case "iteration":
      pushMessage(state, {
        id: `evolve_iter:${ev.entry?.iteration ?? state.messages.length}`,
        role: "tool",
        content: `Iteration ${ev.entry?.iteration ?? "?"}`,
        timestamp: ts,
        metadata: { kind: "evolve_iteration", entry: ev.entry },
      });
      return true;
    case "evolve_result":
      pushMessage(state, {
        id: `evolve_result`,
        role: "assistant",
        content: ev.best_code ?? "(no code)",
        timestamp: ts,
        metadata: {
          kind: "evolve_result",
          best_id: ev.best_id,
          best_metrics: ev.best_metrics,
          total_iterations: ev.total_iterations,
          elapsed_seconds: ev.elapsed_seconds,
        },
      });
      return true;

    case "provider_session":
      pushMessage(state, {
        id: `provider_session:${ev.thread_id}`,
        role: "system",
        content: `Provider session ${ev.provider} · ${ev.thread_id}`,
        timestamp: ts,
        metadata: { kind: "provider_session", provider: ev.provider, thread_id: ev.thread_id },
      });
      return true;

    case "checkpoint":
    case "iteration_end":
    case "selection_start":
    case "proposer_start":
    case "proposer_candidates":
    case "candidate_measured":
      return false;

    default:
      return false;
  }
}

export function reduceEvents(events: HistoryEnvelope[]): ChatMessage[] {
  const state = newState();
  let ts = Date.now();
  for (const ev of events) {
    applyEvent(state, ev, ts);
    ts += 1;
  }
  return state.messages;
}

export function makeReducerState(): ReducerState {
  return newState();
}

function formatArgs(args: unknown): string {
  if (args == null) return "";
  if (typeof args === "string") return args.length > 60 ? args.slice(0, 60) + "…" : args;
  try {
    const s = JSON.stringify(args);
    return s.length > 60 ? s.slice(0, 60) + "…" : s;
  } catch {
    return String(args);
  }
}

function truncatePreview(value: unknown): string {
  if (value == null) return "(empty)";
  if (typeof value === "string") return value.length > 200 ? value.slice(0, 200) + "…" : value;
  try {
    const s = JSON.stringify(value, null, 2);
    return s.length > 200 ? s.slice(0, 200) + "…" : s;
  } catch {
    return String(value);
  }
}
