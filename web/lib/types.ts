export type SolutionId = "1-mcp" | "2-grpo" | "3-agentic" | "4-evolve";

export interface SymbolicMetrics {
  multiplicative_depth: number;
  expression_depth: number;
  total_operations: number;
  operation_counts?: Record<string, number>;
}

export interface ExecutionMetrics {
  execution_time_ms: number | null;
  remaining_noise_budget: number | null;
}

export interface BenchmarkResult {
  schema_version: string;
  run_utc: string;
  benchmark_name: string;
  attempts: number;
  status: "completed" | "failed" | "timeout" | string;
  elapsed_seconds: number;
  expressions: {
    actual_expression: string;
    optimized_expression: string;
  };
  think?: string;
  metrics: {
    symbolic: {
      before: Partial<SymbolicMetrics>;
      after: Partial<SymbolicMetrics>;
      delta: Partial<SymbolicMetrics>;
    };
    execution: {
      before: Partial<ExecutionMetrics>;
      after: Partial<ExecutionMetrics>;
      delta: Partial<ExecutionMetrics>;
    };
  };
  fhe_evolve_metrics?: Record<string, unknown>;
  evolution_summary?: EvolutionSummary;
  trace_summary?: TraceSummary;
}

export interface EvolutionSummary {
  max_iterations: number;
  checkpoint_interval: number;
  best_code: string;
  best_iteration: number;
  best_generation: number;
  total_programs: number;
  archive_size: number;
  num_islands: number;
  island_sizes: number[];
}

export interface TraceSummary {
  total_trace_entries: number;
  successful_mutations: number;
  success_rate: number;
  model_usage_counts: Record<string, number>;
  mutation_type_counts: Record<string, number>;
  island_activity_counts?: Record<string, number>;
  mean_iteration_time_s: number;
  mean_llm_generation_time_s: number;
  mean_evaluation_time_s: number;
  total_evolution_time_s?: number;
  first_hit_best_iteration: number;
  first_hit_best_wall_clock_s: number;
  best_score_reached: number;
  convergence_curve?: { iteration: number; best_score: number }[];
}

export interface EvolutionTraceEntry {
  iteration: number;
  timestamp: number;
  parent_id: string | null;
  child_id: string;
  parent_metrics?: Record<string, unknown>;
  child_metrics?: Record<string, unknown>;
  parent_changes_description?: string;
  child_changes_description?: string;
  improvement_delta?: Record<string, unknown>;
  island_id: number;
  generation: number;
  metadata: {
    iteration_time?: number;
    mutation_type?: string;
    llm_generation_time?: number;
    evaluation_time?: number;
    model_used?: string;
    exploration_intensity?: number;
    temperature?: number;
    mode_context?: string;
    target_island?: number;
    parent_island?: number;
    accepted?: boolean;
    changes?: string;
    [key: string]: unknown;
  };
}

export interface AgenticToolTraceEntry {
  ts: string;
  tool: string;
  elapsed_ms: number;
  inputs: Record<string, unknown>;
  output: unknown;
  error: string | null;
  benchmark?: string;
}

export interface BenchmarkListEntry {
  name: string;
  solutions: SolutionId[];
  elapsed_seconds?: number;
  combined_score?: number;
  status?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system" | "tool";
  content: string;
  think?: string;
  timestamp: number;
  metadata?: Record<string, unknown>;
  /** Optional rich rendering that replaces the plain-text content bubble. */
  render?: React.ReactNode;
  /** When true, show a typing-dots indicator in place of content. */
  pending?: boolean;
}

export type ReplayMode = "live" | "theater";
export type ReplayState = "idle" | "loading" | "playing" | "paused" | "completed";
