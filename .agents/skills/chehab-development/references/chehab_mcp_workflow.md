# Chehab MCP workflow reference

Use this runbook to execute full Chehab optimization tasks through MCP.

## 1. Initialize project state

1. Call chehab.project_details.
2. Call chehab.collect_diagnostics.
3. If build readiness is missing, call:
   - chehab.configure_build
   - chehab.build
4. Call chehab.list_benchmarks when benchmark selection is needed.

## 2. Generate or normalize Chehab DSL

Input can be:

- User-provided expression.
- Natural-language intent that must be converted into expression syntax.

Procedure:

1. Produce a candidate expression string.
2. Validate quickly with chehab.egraph_optimize using expression field.
3. If validation fails, parse error output and patch syntax only.
4. Re-run until valid or retry budget is exhausted.

Common fix targets:

- Parenthesis mismatch.
- Unsupported operator token.
- Wrong arity for operator.
- Invalid Vec shape composition.

## 3. Generate IR-style outputs

When user asks for IR, return MCP-generated compiler artifacts:

1. Run chehab.egraph_optimize and capture its command output.
2. Run chehab.rl_optimize and capture optimized_expression.
3. Run chehab.run_veclang_expression to capture:
   - vectorized_expression
   - egraph_metadata
4. For benchmark pipelines, fetch artifacts with chehab.get_artifact:
   - compile-log
   - compile-metrics
   - generated-he-cpp
   - generated-he-hpp

## 4. Config search (egraph vs RL and flags)

Use staged sweeps for tractability.

Stage A (required):

1. optimization_method: [0, 1]
2. vectorize_code: [true, false]
3. Keep other booleans at defaults.

Stage B (optional, only for top candidates):

1. call_quantifier: [true, false]
2. cse: [true, false]
3. const_folding: [true, false]
4. window: [0] plus user-provided values

For each config candidate:

1. chehab.generate_io
2. chehab.compile_benchmark
3. chehab.build_he
4. chehab.run_he

Capture metrics:

- compile metrics: compile_time_ms, multiplicative_depth
- runtime metrics: execution_time_ms, remaining_noise_budget

## 5. Expression-level optimization loop

Use expression execution tools for direct optimization with runtime/noise
feedback.

1. Evaluate baseline using chehab.run_veclang_expression_repeated.
2. Generate optimized candidates:
   - one from chehab.egraph_optimize
   - one from chehab.rl_optimize
   - optional manually repaired variants
3. Evaluate each candidate with identical context:
   - same vector_width
   - same input_slot_count
   - same default_input_value or input_values
4. Compare he_metrics_mean.execution_time_ms and
   he_metrics_mean.remaining_noise_budget.
5. Keep non-dominated candidates and iterate with bounded rounds.

## 6. Ranking and selection

Preferred hard-constraint strategy:

1. Filter by noise threshold if provided.
2. Pick smallest execution_time_ms among feasible candidates.
3. Tie-break by larger remaining_noise_budget.

Soft-constraint fallback:

- score = time_ms + lambda * max(0, noise_min - noise_budget)^2

When noise metric is missing, treat noise as unknown and rank by runtime while
reporting uncertainty.

## 7. Failure handling and automatic repair

Use this map for fast recovery:

1. Build missing:
   - Run chehab.configure_build and chehab.build.
2. Benchmark executable missing:
   - Rebuild target with chehab.build.
3. HE executable missing:
   - Run chehab.build_he before chehab.run_he.
4. DSL parse/type issue:
   - Repair expression syntax and retry validation.
5. Timeout:
   - Increase timeout_seconds or switch expensive steps to background mode.

Background-mode pattern:

1. Submit tool with background true.
2. Poll chehab.job_status until terminal state.
3. Cancel long or stuck jobs with chehab.cancel_job.

## 8. Output contract for user-facing answers

Always return:

1. Best expression (baseline and optimized forms).
2. Best config (optimization_method and relevant flags).
3. Metrics table with:
   - execution_time_ms
   - remaining_noise_budget
   - compile_time_ms
   - multiplicative_depth
4. Error repairs performed (if any).
5. Any unresolved uncertainty (for example missing noise metrics).
