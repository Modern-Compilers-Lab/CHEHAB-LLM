import type {
  BenchmarkResult,
  EvolutionSummary,
  SolutionId,
} from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

async function jsonFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { ...init, cache: "no-store" });
  if (!res.ok) throw new Error(`${path} ${res.status} ${res.statusText}`);
  return res.json() as Promise<T>;
}

export interface BenchmarkSummary {
  name: string;
  status?: string;
  elapsed_seconds?: number;
  expression?: string | null;
  combined_score?: number;
  mul_depth_after?: number;
  mul_depth_before?: number;
  total_ops_after?: number;
  total_ops_before?: number;
  exec_ms_after?: number;
  exec_ms_before?: number;
  noise_after?: number;
  noise_before?: number;
}

export function listBenchmarks(opts?: { agenticVariant?: AgenticVariantId }) {
  const qs = opts?.agenticVariant ? `?agentic_variant=${opts.agenticVariant}` : "";
  return jsonFetch<Record<SolutionId, BenchmarkSummary[]>>(`/api/benchmarks${qs}`);
}

/** FHE-Agentic theater variant ids — keep in sync with server/config.py
 *  ``_AGENTIC_VARIANTS`` and routes/benchmarks.py ``_AGENTIC_VARIANT_RE``. */
export type AgenticVariantId =
  | "claude_with_exec"
  | "claude_no_exec"
  | "haiku_no_exec"
  | "codex_v3"
  | "codex_no_exec"
  | "kimi";

export type AgenticExecMode = "with_exec" | "no_exec";

export interface AgenticVariantInfo {
  id: AgenticVariantId;
  label: string;
  /** Stable model identifier (e.g. ``claude_sonnet``); used as the value of
   *  the model dropdown so two exec variants of the same model collapse into
   *  one selectable option. */
  model_id: string | null;
  /** Display label for the model dropdown (e.g. ``Sonnet 4.6``). */
  model_label: string | null;
  exec_mode: AgenticExecMode | null;
  has_trace: boolean;
  benchmark_count: number;
}

export function listAgenticVariants() {
  return jsonFetch<{ variants: AgenticVariantInfo[]; default: AgenticVariantId }>(
    `/api/agentic/variants`,
  );
}

/** v2 ablation config label. v1 has no equivalent (only one tree). */
export type EvolveConfig = "c3" | "c4" | "c5" | "c6" | "c45" | "c7";

function _evolveQuery(version?: "v1" | "v2", config?: EvolveConfig): string {
  const parts: string[] = [];
  if (version) parts.push(`version=${version}`);
  if (config) parts.push(`config=${config}`);
  return parts.length ? "?" + parts.join("&") : "";
}

export function getResult(
  solution: SolutionId,
  benchmark: string,
  version?: "v1" | "v2",
  config?: EvolveConfig,
  agenticVariant?: AgenticVariantId,
) {
  let qs = _evolveQuery(version, config);
  if (agenticVariant) {
    qs += qs ? `&agentic_variant=${agenticVariant}` : `?agentic_variant=${agenticVariant}`;
  }
  return jsonFetch<BenchmarkResult>(
    `/api/results/${solution}/${encodeURIComponent(benchmark)}${qs}`,
  );
}

export function getAllResults(
  solution: SolutionId,
  version?: "v1" | "v2",
  config?: EvolveConfig,
) {
  return jsonFetch<BenchmarkResult[]>(
    `/api/results/${solution}${_evolveQuery(version, config)}`,
  );
}

export type EvolveVersion = "v1" | "v2";

export function getEvolveSummary(
  benchmark: string,
  version: EvolveVersion = "v1",
  config?: EvolveConfig,
) {
  return jsonFetch<EvolutionSummary>(
    `/api/replay/4-evolve/${encodeURIComponent(benchmark)}/summary${_evolveQuery(version, config)}`,
  );
}

/** Returns benchmark names for which a cached evolution_trace.jsonl exists
 *  for the given (version, config) combination. */
export function getEvolveCachedBenchmarks(version: EvolveVersion, config?: EvolveConfig) {
  return jsonFetch<{ version: EvolveVersion; config?: EvolveConfig; benchmarks: string[] }>(
    `/api/replay/4-evolve/benchmarks${_evolveQuery(version, config)}`,
  );
}

export interface EvolveConfigInfo {
  label: EvolveConfig;
  benchmark_count: number;
}

/** List the v2 ablation configs the backend has aggregated JSONs for.
 *  v1 always returns an empty list (one tree, no ablations). */
export function getEvolveCachedConfigs(version: EvolveVersion) {
  return jsonFetch<{ version: EvolveVersion; configs: EvolveConfigInfo[] }>(
    `/api/replay/4-evolve/configs?version=${version}`,
  );
}

export interface CheckpointNode {
  id: string;
  island?: number;
  parent_id?: string | null;
  generation?: number;
  code?: string;
  metrics?: Record<string, number | null | undefined>;
  prompts?: Array<{ name: string; content: string }> | null;
  artifacts_json?: string | null;
  metadata?: Record<string, unknown>;
}

export interface CheckpointData {
  archive: string[];
  nodes: CheckpointNode[];
  edges: Array<{ source: string; target: string }>;
}

export function getEvolveCheckpoint(
  benchmark: string,
  version: EvolveVersion = "v1",
  config?: EvolveConfig,
) {
  return jsonFetch<CheckpointData>(
    `/api/replay/4-evolve/${encodeURIComponent(benchmark)}/checkpoint${_evolveQuery(version, config)}`,
  );
}

// ---- Live fhe-evolve streaming (POST /api/evolve/stream) ----

/** v2-only feature toggles. v1 has no equivalent flags; sending these to v1
 *  is harmless (they no-op on the backend). */
export interface EvolveLiveOptions {
  reflection?: boolean;
  stagnation_diagnosis?: boolean;
  breakthrough_guidance?: boolean;
  skill_memory?: boolean;
}

export interface EvolveStreamRequest {
  benchmark?: string;
  expression?: string;
  iterations?: number;
  target_score?: number;
  config_path?: string;
  model?: string;
  request_id?: string;
  keep_output?: boolean;
  version?: EvolveVersion;
  live_options?: EvolveLiveOptions;
}

/**
 * Build the ``{path, body}`` pair consumed by ``openAgentStream`` for a
 * live fhe-evolve run. The caller wires the stream's events through
 * ``useEvolveStream`` which normalises them into React state for the
 * D3 components on ``/solutions/4-evolve``.
 */
export function evolveStreamRequest(req: EvolveStreamRequest) {
  return { path: "/api/evolve/stream", body: req };
}

export function getEvolveActive() {
  return jsonFetch<{ active: boolean; request_id: string | null }>(`/api/evolve/active`);
}

export function replayUrl(
  solution: "3-agentic" | "4-evolve",
  benchmark: string,
  speed: number,
  minDelayMs?: number,
  version?: EvolveVersion,
  config?: EvolveConfig,
  agenticVariant?: AgenticVariantId,
) {
  let url = `${API_BASE}/api/replay/${solution}/${encodeURIComponent(benchmark)}?speed=${speed}`;
  if (minDelayMs !== undefined) url += `&min_delay_ms=${minDelayMs}`;
  if (solution === "4-evolve") {
    url += `&version=${version ?? "v1"}`;
    if (config) url += `&config=${config}`;
  }
  if (solution === "3-agentic" && agenticVariant) {
    url += `&variant=${agenticVariant}`;
  }
  return url;
}

// ---- Agent integration ----

export interface AgentListBenchmarksResponse {
  benchmarks: string[];
}

export interface GenerateDslResponse {
  benchmark: string;
  slot_count: number;
  status: "ok" | "error";
  compile_ok: boolean;
  stdout_tail: string;
  stderr_tail: string;
  error?: string | null;
}

export interface VerifyVeclangResponse {
  expression: string;
  ok: boolean;
  stage: string;
  head?: string | null;
  arity?: number | null;
  error?: string | null;
}

export interface OptimizeConfigResponse {
  status: "ok" | "error";
  result?: Record<string, unknown>;
  error?: string | null;
  stderr_tail?: string | null;
}

export interface OptimizeLlmResponse {
  status: "ok" | "error";
  result?: Record<string, unknown>;
  error?: string | null;
  stderr_tail?: string | null;
}

export type SpecialistName =
  | "explainer"
  | "dsl_proposer"
  | "veclang_proposer"
  | "config_proposer"
  | "veclang_optimizer";

export interface OrchestratorDecision {
  decision: "dispatch" | "clarify" | "refuse";
  target: SpecialistName | null;
  payload: Record<string, unknown> | null;
  question: string | null;
  rationale: string;
}

export interface ClassifyResponse {
  status: "ok" | "error";
  decision?: OrchestratorDecision;
  error?: string | null;
  stderr_tail?: string | null;
}

export interface ExplainResponse {
  status: "ok" | "error";
  answer?: string;
  error?: string | null;
  stderr_tail?: string | null;
}

export type InterpretKind =
  | "compile_benchmark"
  | "verify_veclang"
  | "optimize_config"
  | "optimize_llm";

export interface InterpretRequest {
  kind: InterpretKind;
  user_request: string;
  payload: Record<string, unknown>;
  model?: string;
}

export interface InterpretResponse {
  status: "ok" | "error";
  interpretation?: string;
  error?: string | null;
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${path} ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export interface AgentConfigStatus {
  workspace_root: string;
  agent_installed: boolean;
  mcp_server_installed: boolean;
  pydantic_ai_available: boolean;
  z3_available: boolean;
  anthropic_key_set: boolean;
  openai_key_set: boolean;
  google_key_set: boolean;
  openrouter_key_set: boolean;
  benchmark_count: number;
  default_model: string;
}

export interface RunPipelineResponse {
  status: "ok" | "error";
  result?: Record<string, unknown>;
  error?: string | null;
  stderr_tail?: string | null;
  elapsed_seconds?: number | null;
}

export const agentApi = {
  status: () => jsonFetch<AgentConfigStatus>(`/api/agent/status`),
  listBenchmarks: () => jsonFetch<AgentListBenchmarksResponse>(`/api/agent/list-benchmarks`),
  runAgentic: (benchmark: string, timeout_seconds = 1800) =>
    postJson<RunPipelineResponse>(`/api/agent/run-agentic`, { benchmark, timeout_seconds }),
  generateDsl: (benchmark: string, slot_count = 4) =>
    postJson<GenerateDslResponse>(`/api/agent/generate-dsl`, { benchmark, slot_count }),
  verifyVeclang: (expression: string) =>
    postJson<VerifyVeclangResponse>(`/api/agent/verify-veclang`, { expression }),
  optimizeConfig: (benchmark: string, slot_count = 4, strategy: "stage_a" | "ofat" | "full" = "stage_a") =>
    postJson<OptimizeConfigResponse>(`/api/agent/optimize-config`, { benchmark, slot_count, strategy }),
  optimizeLlm: (
    expression: string,
    opts: { slot_count?: number; model?: string; max_iterations?: number; max_candidates?: number; use_smt?: boolean; measure_execution?: boolean } = {},
  ) =>
    postJson<OptimizeLlmResponse>(`/api/agent/optimize-llm`, { expression, ...opts }),
  classify: (message: string, model?: string) =>
    postJson<ClassifyResponse>(`/api/agent/classify`, { message, model }),
  explain: (question: string, model?: string) =>
    postJson<ExplainResponse>(`/api/agent/explain`, { question, model }),
  interpret: (req: InterpretRequest) =>
    postJson<InterpretResponse>(`/api/agent/interpret`, req),
  listProviders: () =>
    jsonFetch<{ providers: ProviderInfo[] }>(`/api/agent/stream/providers`),
};

export interface ProviderModelInfo {
  id: string;
  label: string;
  notes: string | null;
}

export interface ProviderInfo {
  name: string;
  label: string;
  default_model: string | null;
  supports_mcp: boolean;
  models: ProviderModelInfo[];
}

// ---- GRPO inference backend (grpo-backend via web/server proxy) ----

/** Backend variant. ``cot_v2`` is a second-generation CoT model served from
 *  its own slot (GRPO_MODEL_DIR_COT_V2 on the backend). */
export type GrpoVariant = "cot" | "no_cot" | "cot_v2";

/** UI-side prompt kind. The (version, kind) tuple maps onto a single
 *  ``GrpoVariant`` string the backend understands. */
export type GrpoPromptKind = "cot" | "no_cot";

/** Resolve the (version, kind) UI selection to the backend variant string.
 *  - (v1, cot)    → "cot"
 *  - (v1, no_cot) → "no_cot"
 *  - (v2, cot)    → "cot_v2"
 *  - (v2, no_cot) → null (no v2 no-CoT model exists)
 */
export function resolveGrpoVariant(
  version: GrpoCachedVersion,
  kind: GrpoPromptKind,
): GrpoVariant | null {
  if (version === "v2") {
    return kind === "cot" ? "cot_v2" : null;
  }
  return kind;
}

/** Inverse of ``resolveGrpoVariant``: given a backend variant, return the
 *  (version, kind) pair the UI should display. */
export function backendVariantToCombo(
  v: GrpoVariant,
): { version: GrpoCachedVersion; kind: GrpoPromptKind } | null {
  switch (v) {
    case "cot":
      return { version: "v1", kind: "cot" };
    case "no_cot":
      return { version: "v1", kind: "no_cot" };
    case "cot_v2":
      return { version: "v2", kind: "cot" };
  }
}

export interface GrpoVariantReadiness {
  variant: GrpoVariant;
  loaded: boolean;
  model_dir?: string | null;
}

export interface GrpoStatus {
  backend_url: string;
  reachable: boolean;
  ready: boolean;
  default_variant?: GrpoVariant;
  variants: GrpoVariantReadiness[];
  health?: Record<string, unknown>;
  readiness?: Record<string, unknown>;
}

export interface GrpoParsedAction {
  rule: string;
  target_id: number;
  direction: "forward" | "backward";
}

export interface GrpoOptimizeStep {
  step: number;
  rule: string;
  target_id: number;
  direction: string;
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

export interface GrpoOptimizeResult {
  variant: GrpoVariant;
  prompt_include_cot: boolean;
  initial_expression: string;
  final_expression: string;
  initial_cost: number | null;
  final_cost: number | null;
  cost_delta: number | null;
  steps_taken: number;
  stopped_reason: string;
  steps: GrpoOptimizeStep[];
  total_seconds: number;
}

export interface GrpoOptimizeRequest {
  expression: string;
  variant?: GrpoVariant;
  max_iters?: number;
  generation?: {
    max_new_tokens?: number;
    temperature?: number;
    top_p?: number;
  };
  prompt?: {
    prompt_action_mode?: "indexed" | "json" | "auto";
    max_actions?: number;
    include_target_preview?: boolean;
  };
  include_prompts?: boolean;
  include_raw_output?: boolean;
}

export interface GrpoCachedRun {
  name: string;
  initial_expr: string;
  final_expr: string;
  initial_cost: number | null;
  final_cost: number | null;
  cost_delta: number | null;
  steps_taken: number;
  stopped_reason: string;
  steps: GrpoOptimizeStep[];
}

export type GrpoCachedVersion = "v1" | "v2";

export interface GrpoCachedVariantInfo {
  version: GrpoCachedVersion;
  /** The prompt kind ("cot" or "no_cot") — the backend variant a cached
   *  run was produced with is implied by the (version, kind) pair. */
  kind: GrpoPromptKind;
  directory: string;
  available: boolean;
}

export const grpoApi = {
  status: () => jsonFetch<GrpoStatus>(`/api/grpo/status`),
  variants: () => jsonFetch<{ loaded: GrpoVariantReadiness[]; error?: unknown }>(`/api/grpo/variants`),
  optimize: (body: GrpoOptimizeRequest) =>
    postJson<GrpoOptimizeResult>(`/api/grpo/optimize`, body),
  cachedVariants: () => jsonFetch<GrpoCachedVariantInfo[]>(`/api/grpo/cached/variants`),
  cachedBenchmarks: (
    version: GrpoCachedVersion = "v1",
    kind: GrpoPromptKind = "cot",
  ) =>
    jsonFetch<{ version: GrpoCachedVersion; kind: GrpoPromptKind; benchmarks: string[] }>(
      `/api/grpo/cached/benchmarks?version=${version}&kind=${kind}`,
    ),
  cached: (
    benchmark: string,
    kind: GrpoPromptKind = "cot",
    version: GrpoCachedVersion = "v1",
  ) =>
    jsonFetch<GrpoCachedRun>(
      `/api/grpo/cached/${encodeURIComponent(benchmark)}?version=${version}&kind=${kind}`,
    ),
  heMetrics: (
    benchmark: string,
    kind: GrpoPromptKind = "cot",
    version: GrpoCachedVersion = "v1",
  ) =>
    jsonFetch<GrpoHeMetrics>(
      `/api/grpo/he_metrics/${encodeURIComponent(benchmark)}?version=${version}&kind=${kind}`,
    ),
  optimizeStreamUrl: () => `${API_BASE}/api/grpo/optimize/stream`,
  predictStreamUrl: () => `${API_BASE}/api/grpo/predict/stream`,
};

export interface GrpoHeMetrics {
  available: boolean;
  benchmark?: string;
  variant?: string;
  execution_time_ms?: number | null;
  compile_time_s?: number | null;
  remaining_noise_budget?: number | null;
  multiplicative_depth?: number | null;
  total_depth?: number | null;
  timed_out?: boolean;
  error?: string | null;
}

/**
 * Open an SSE stream for /api/grpo/optimize/stream.
 *
 * Returns an AbortController to cancel mid-flight and a promise that
 * resolves when the stream emits `done`. Events delivered via callbacks.
 */
export function openGrpoOptimizeStream(
  body: GrpoOptimizeRequest,
  handlers: {
    onStart?: (data: { expression: string; variant: GrpoVariant; max_iters?: number }) => void;
    onStep?: (step: GrpoOptimizeStep) => void;
    onResult?: (result: GrpoOptimizeResult) => void;
    onError?: (err: { error: string; detail?: unknown }) => void;
  },
): { abort: () => void; done: Promise<void> } {
  const controller = new AbortController();
  const done = (async () => {
    const res = await fetch(grpoApi.optimizeStreamUrl(), {
      method: "POST",
      headers: { "Content-Type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal: controller.signal,
      cache: "no-store",
    });
    if (!res.ok || !res.body) {
      const text = await res.text().catch(() => "");
      handlers.onError?.({ error: `http_${res.status}`, detail: text });
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "message";
    try {
      while (true) {
        const { value, done: streamDone } = await reader.read();
        if (streamDone) break;
        buffer += decoder.decode(value, { stream: true });
        // SSE frames are separated by double-newlines.
        let idx: number;
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const frame = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          let data = "";
          currentEvent = "message";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) currentEvent = line.slice(6).trim();
            else if (line.startsWith("data:")) data += line.slice(5).trim();
          }
          if (!data) continue;
          let payload: unknown;
          try { payload = JSON.parse(data); } catch { continue; }
          switch (currentEvent) {
            case "start":
              handlers.onStart?.(payload as Parameters<NonNullable<typeof handlers.onStart>>[0]);
              break;
            case "step":
              handlers.onStep?.(payload as GrpoOptimizeStep);
              break;
            case "result":
              handlers.onResult?.(payload as GrpoOptimizeResult);
              break;
            case "error":
              handlers.onError?.(payload as { error: string; detail?: unknown });
              break;
            case "done":
              return;
          }
        }
      }
    } catch (exc) {
      if ((exc as { name?: string }).name !== "AbortError") {
        handlers.onError?.({ error: "stream_error", detail: String(exc) });
      }
    }
  })();
  return { abort: () => controller.abort(), done };
}

/**
 * Dispatch an orchestrator decision to the matching specialist endpoint.
 *
 * Usage:
 *   const cls = await agentApi.classify(userMessage);
 *   if (cls.decision?.decision === "dispatch") {
 *     const result = await dispatchDecision(cls.decision);
 *     // result is typed as OptimizeLlmResponse | OptimizeConfigResponse | ...
 *   }
 *
 * For `clarify` / `refuse` branches, the caller shows the rationale / question
 * to the user directly - no dispatch happens.
 */
export async function dispatchDecision(decision: OrchestratorDecision): Promise<unknown> {
  if (decision.decision !== "dispatch" || !decision.target || !decision.payload) {
    throw new Error(`Cannot dispatch decision of kind ${decision.decision}`);
  }
  const p = decision.payload as Record<string, unknown>;
  switch (decision.target) {
    case "explainer": {
      const q = (p.question as string | undefined) ?? "";
      return agentApi.explain(q);
    }
    case "dsl_proposer": {
      const benchmark = (p.benchmark_name as string | undefined) ?? "";
      const slot_count = (p.slot_count as number | undefined) ?? 4;
      return agentApi.generateDsl(benchmark, slot_count);
    }
    case "veclang_proposer":
    case "veclang_optimizer": {
      const expression = (p.baseline_expression as string | undefined) ?? "";
      const slot_count = (p.slot_count as number | undefined) ?? 4;
      const max_iterations = (p.max_iterations as number | undefined) ?? 2;
      const max_candidates = (p.max_candidates_per_iteration as number | undefined) ?? 5;
      const measure_execution = (p.measure_execution as boolean | undefined) ?? true;
      return agentApi.optimizeLlm(expression, {
        slot_count,
        max_iterations,
        max_candidates,
        measure_execution,
      });
    }
    case "config_proposer": {
      const benchmark = (p.benchmark_name as string | undefined) ?? "";
      const slot_count = (p.slot_count as number | undefined) ?? 4;
      const strategy = (p.strategy_hint as "stage_a" | "ofat" | "full" | undefined) ?? "stage_a";
      return agentApi.optimizeConfig(benchmark, slot_count, strategy);
    }
  }
}
