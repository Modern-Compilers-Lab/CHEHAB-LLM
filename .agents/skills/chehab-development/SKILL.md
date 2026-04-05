---
name: chehab-mcp-optimizer
description: This skill should be used when the user asks to "generate Chehab DSL", "generate Chehab IR", "optimize Chehab expression", "find best egraph or RL config", "sweep optimization_method 0 or 1", "run Chehab benchmarks", or "improve time and noise metrics". It uses Chehab MCP as the standardized compiler interface.
version: 0.1.0
---
# Chehab MCP optimizer

Use this skill to run an end-to-end Chehab optimization workflow through MCP:

1. Generate or repair Chehab DSL expressions.
2. Produce optimizer/compiler outputs that serve as IR-level artifacts.
3. Search for best compile/runtime configs (including egraph vs RL mode).
4. Run benchmark and HE execution loops.
5. Use runtime and noise metrics as feedback.
6. Fix syntax and tool-level errors iteratively.

## Non-negotiable tool policy

Use Chehab MCP tools as the primary and standardized interface for compiler and
benchmark operations. Avoid replacing MCP workflows with ad hoc shell scripts
when an equivalent Chehab MCP tool exists.

## Trigger phrases

Activate this skill for requests such as:

- "Generate Chehab DSL code"
- "Generate Chehab IR"
- "Optimize this expression for time and noise"
- "Try RL and egraph and pick best"
- "Sweep optimization_method 0/1"
- "Run benchmarks and compare configs"
- "Fix syntax errors in Chehab expression"

## What counts as "Chehab IR" in this workflow

When users ask for "Chehab IR," provide one or more of these compiler-facing
artifacts generated through MCP:

1. Vectorized expression and metadata from chehab.run_veclang_expression
   (fields: vectorized_expression, egraph_metadata).
2. Optimized expression from chehab.rl_optimize (field:
   optimized_expression).
3. Build/compiler artifacts from chehab.get_artifact (compile-log,
   compile-metrics, generated-he-cpp, generated-he-hpp).

## Configuration search policy

Always evaluate at least these axes when the user asks for best configs:

1. optimization_method in chehab.compile_benchmark
   - 0 for egraph
   - 1 for RL
2. vectorize_code in chehab.compile_benchmark
   - true and false (unless user constrains it)
3. call_quantifier, cse, const_folding
   - try both true and false for each when budget allows
4. window
   - include 0 plus any user-provided candidates
5. slot_count
   - use user-provided value, or safe default 4 for benchmark mode

Keep sweeps bounded. Prefer small staged sweeps over large exhaustive grids.

## Objective and metric feedback

Primary objective:

- Minimize execution_time_ms.

Noise handling:

- Prefer higher remaining_noise_budget when runtime is close.
- If a minimum noise threshold is provided, treat it as a hard constraint.

Recommended score when soft constraints are needed:

- score = time_ms + lambda * max(0, noise_min - noise_budget)^2

Use repeated evaluation (chehab.run_veclang_expression_repeated) for finalists to
reduce variance.

## Syntax and failure recovery policy

When a tool call fails:

1. Read structured error plus stdout/stderr fields.
2. Classify failure:
   - DSL syntax/shape issue
   - missing build artifact
   - benchmark compile error
   - runtime HE failure
   - timeout
3. Apply targeted fix.
4. Retry with smallest change first.
5. Stop after a bounded retry budget and report blocking root cause.

For DSL syntax errors, first validate expression using chehab.egraph_optimize or
chehab.run_veclang_expression with a short timeout to get actionable parser
feedback, then patch only the failing syntax.

## Standard execution sequence

For complete details, follow the procedure in:

- references/chehab_mcp_workflow.md
