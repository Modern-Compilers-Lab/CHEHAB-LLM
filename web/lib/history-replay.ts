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
import type { RuleStep } from "@/components/solutions/2-grpo/rule-step-card";

/** Pull a ``<think>…</think>`` body out of a model's raw output. Mirrors
 *  the same helper in the live GRPO context so the history reducer can
 *  surface the model's reasoning per step. */
function extractThink(raw: string | null | undefined): string | null {
  if (!raw) return null;
  const m = raw.match(/<think>([\s\S]*?)<\/think>/);
  if (!m) return null;
  const body = m[1].trim();
  return body.length > 0 ? body : null;
}

/** Convert a persisted GRPO step event payload to the camelCase shape
 *  ``RuleStepCard`` expects. Same mapping as the live page's
 *  ``toRuleStep`` so replay matches what the user originally saw. */
function eventToRuleStep(ev: Record<string, unknown>, total?: number): RuleStep {
  const think =
    (ev.think as string | null | undefined) ??
    extractThink(ev.raw_output as string | null | undefined);
  return {
    step: ev.step as number,
    total,
    rule: (ev.rule as string) ?? "",
    target_id: ev.target_id as number | undefined,
    direction: ev.direction as string | undefined,
    expressionBefore: (ev.expr_before as string) ?? "",
    expressionAfter: (ev.expr_after as string) ?? "",
    costBefore: ev.cost_before as number | null | undefined,
    costAfter: ev.cost_after as number | null | undefined,
    generateSeconds: (ev.generate_seconds as number | null | undefined) ?? null,
    parsedActionIndex: (ev.parsed_action_index as number | null | undefined) ?? null,
    think,
  };
}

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
      // The same event name is used by two unrelated reducers. Distinguish
      // by payload shape: loop-2 carries ``chosen_expression``, GRPO
      // carries ``final_expression`` + cost stats. Use ``in`` checks so
      // TS narrows the union member correctly.
      if ("chosen_expression" in ev && typeof ev.chosen_expression === "string") {
        pushMessage(state, {
          id: `result`,
          role: "assistant",
          content: ev.chosen_expression,
          timestamp: ts,
          metadata: { kind: "result", verified: ev.verified_count, rejected: ev.rejected_count, iterations: ev.iterations },
        });
        return true;
      }
      if ("final_expression" in ev && typeof ev.final_expression === "string") {
        const fmt = (n: number | null | undefined) =>
          n == null ? "?" : n.toFixed(3);
        const sign = ev.cost_delta == null ? "?" : ev.cost_delta > 0 ? "+" : "";
        pushMessage(state, {
          id: `grpo_result`,
          role: "assistant",
          content:
            `[${ev.variant}${ev.prompt_include_cot ? " · CoT" : " · no-CoT"}] ` +
            `${ev.stopped_reason} after ${ev.steps_taken} step(s). ` +
            `cost ${fmt(ev.initial_cost)} → ${fmt(ev.final_cost)} (${sign}${fmt(ev.cost_delta)})` +
            (ev.total_seconds != null ? `. ${ev.total_seconds.toFixed(1)}s` : ""),
          timestamp: ts,
          metadata: { kind: "grpo_result", variant: ev.variant },
        });
        return true;
      }
      return false;

    // --- 2-grpo per-step events ---------------------------------------
    case "step": {
      // Persisted GRPO step — we attach the full RuleStep payload as
      // metadata so the ``2-grpo`` history page can render it as a real
      // ``RuleStepCard`` instead of a flat chat bubble.
      const ruleStep = eventToRuleStep(ev as unknown as Record<string, unknown>);
      pushMessage(state, {
        id: `grpo_step:${ruleStep.step}`,
        role: "assistant",
        content: ruleStep.rule || `Step ${ruleStep.step}`,
        timestamp: ts,
        metadata: { kind: "grpo_step", step: ruleStep },
      });
      return true;
    }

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
