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

export function listBenchmarks() {
  return jsonFetch<Record<SolutionId, BenchmarkSummary[]>>(`/api/benchmarks`);
}

export function getResult(solution: SolutionId, benchmark: string) {
  return jsonFetch<BenchmarkResult>(
    `/api/results/${solution}/${encodeURIComponent(benchmark)}`,
  );
}

export function getAllResults(solution: SolutionId) {
  return jsonFetch<BenchmarkResult[]>(`/api/results/${solution}`);
}

export function getEvolveSummary(benchmark: string) {
  return jsonFetch<EvolutionSummary>(
    `/api/replay/4-evolve/${encodeURIComponent(benchmark)}/summary`,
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

export function getEvolveCheckpoint(benchmark: string) {
  return jsonFetch<CheckpointData>(
    `/api/replay/4-evolve/${encodeURIComponent(benchmark)}/checkpoint`,
  );
}

export function replayUrl(
  solution: "3-agentic" | "4-evolve",
  benchmark: string,
  speed: number,
) {
  return `${API_BASE}/api/replay/${solution}/${encodeURIComponent(benchmark)}?speed=${speed}`;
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
  runEvolve: (benchmark: string, timeout_seconds = 7200) =>
    postJson<RunPipelineResponse>(`/api/agent/run-evolve`, { benchmark, timeout_seconds }),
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
  listProviders: () =>
    jsonFetch<{ providers: ProviderInfo[] }>(`/api/agent/stream/providers`),
};

export interface ProviderInfo {
  name: string;
  label: string;
  default_model: string | null;
  supports_mcp: boolean;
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
