---
name: fhe-data-layout-optimizer
description: Optimize VecLang expressions for FHE with a primary focus on data layout, packing strategy, and slot assignment. Use when asked to optimize slot arrangement, reduce layout-conversion overhead, improve runtime or noise through layout-aware rewrites, or map literature packing strategies to VecLang.
---
# FHE Data Layout Optimizer

Manual, reasoning-driven optimization of VecLang (Chehab S-expression) programs for FHE.
The assistant optimizes by reasoning over layout and rotation tradeoffs, then validates with local verification tools and CHEHAB runtime metrics.

## Documentation Graph (Core Read Order)

Read these markdowns in this order before major optimization decisions:

1. [references/packing_foundations.md](references/packing_foundations.md)
2. [references/data_layout.md](references/data_layout.md)
3. [references/slot_assignment.md](references/slot_assignment.md)
4. [references/verification_contracts.md](references/verification_contracts.md)
5. [references/fhe_optimization_principles.md](references/fhe_optimization_principles.md)
6. [references/metrics.md](references/metrics.md)
7. [references/veclang_spec.md](references/veclang_spec.md)
8. [references/mcp_workflow.md](references/mcp_workflow.md)

## Quick Reference

| Task                                 | Action                                                                                   |
| ------------------------------------ | ---------------------------------------------------------------------------------------- |
| Need the definition of packing       | Read `references/packing_foundations.md` first                                         |
| Optimize layout-sensitive expression | Use exhaustive multi-candidate search over all distinct suggested layout hypotheses      |
| Need a detailed strategy template    | Read the matching section inside `references/packing_foundations.md`                   |
| Evaluate real performance            | Use `tools/veclang_execution.py` (`run_veclang_expression` or `run_veclang_expression_repeated`) |
| Verify semantics under layout change | Use adapter-aware contracts (`strict` first, then benchmark-allowed adapters)          |
| Compare candidates                   | Prioritize measured runtime, then noise safety, then proxy metrics                       |
| Report final result                  | Include layout change rationale and selected semantic contract                           |

## Packing Strategy Guide

Use [references/packing_foundations.md](references/packing_foundations.md) as
the single detailed packing reference.

Inside that document, classify the active bottleneck as:

1. batch-axis SIMD packing,
2. logical layout propagation and compaction,
3. diagonal and window-multiplexed packing,
4. bubble-aware post-encryption fusion,
5. tile tensor and interleaved packing,
6. hybrid channel and replication packing.

Read only the matching section(s), not multiple separate strategy files.

## Data Layout Objective

This skill optimizes performance, not surface layout identity, unless the user explicitly requests fixed output layout.

Layout is an optimization variable:

1. Packing pattern (how values map to slots),
2. lane ordering/grouping,
3. placement of layout-conversion operations,
4. compatibility between consecutive stages.

Use measured outcomes to decide, not heuristic preference alone.

Primary objective:

1. Minimize `execution_time_ms`.
2. Maintain acceptable `remaining_noise_budget`.
3. Keep semantic correctness under a valid observation contract.
4. Use the smallest strategy context that still explains the chosen layout
   move.

## Local Tools (tools/)

Use local tools for parsing, typing, metrics, equivalence checking, and execution.
Do not implement automated optimizer logic in code.

- `tools/parser.py`: S-expression parser.
- `tools/semantics.py`: type validation and interpreter.
- `tools/metrics.py`: multiplicative depth, operation counts, weighted proxy.
- `tools/contracts.py`: strict and adapter-based contracts.
- `tools/verify.py`: random checks plus symbolic plus SMT verification.
- `tools/smt.py`: SMT equivalence backend.
- `tools/proof_artifacts.py`: proof artifact writer.
- `tools/replay_proof.py`: proof replay checker.
- `tools/veclang_execution.py`: local VecLang execution runner.

## Local Execution Workflow (VecLang Runner)

For this skill, use the local VecLang execution tools in `tools/veclang_execution.py`:

1. `run_veclang_expression`
2. `run_veclang_expression_repeated`

Do not call CHEHAB MCP execution tools in this workflow.

From execution outputs, use:

1. `execution_time_ms` (or repeated-run mean/median from repeated calls),
2. `remaining_noise_budget`.

If `remaining_noise_budget` is missing, treat as unknown, not auto-failure.

Keep evaluation context fixed across compared candidates:

1. Same `vector_width`,
2. same `input_slot_count`,
3. same input policy (`default_input_value` or explicit `input_values`).

Use self-contained calibration, not benchmark-name suffix heuristics:

1. Set `input_slot_count` from the input-symbol semantics visible in the prompt
   or expression:

   - if symbols like `in_<row>_<col>`, `v_i`, or similar each denote one logical
     scalar input, use `input_slot_count = 1`,
   - only use `input_slot_count > 1` when the prompt explicitly states that each
     symbol already carries packed lanes or provides per-symbol slot vectors.
2. The execution tools default `input_slot_count` to `1` and auto-infer
   `vector_width` from the expression. Only pass `vector_width` explicitly when
   the task states a specific window/subvector width.
3. Never infer `input_slot_count` from a trailing benchmark suffix like `_<N>`.
4. Do not vary `input_slot_count` and `vector_width` as ad hoc calibration once
   the prompt/expression semantics determine them; keep them fixed for all
   candidate comparisons in the run.

Follow the detailed calibration notes from
[references/mcp_workflow.md](references/mcp_workflow.md), but prefer the
self-contained rules above if there is any conflict.

## Equivalence Policy for Layout-Changing Rewrites

Always verify with explicit contracts. Start strict, then expand only if benchmark semantics permit.

Contract order:

1. `strict_contract()` (default, always attempted),
2. `input_projection_contract()` when benchmark semantics observe the full left output and only the first `N = left_width` lanes on the right, with `left_width <= right_width`.

Hard rules:

1. Never use weak contracts without benchmark justification.
2. Never claim equivalence when result is only `inconclusive`.
3. Record selected contract and failed alternatives in `think`.
4. If hidden dead or garbage lanes exist, clean or normalize them before final
   observed output unless the benchmark contract explicitly allows otherwise.

See [references/veclang_spec.md](references/veclang_spec.md), [references/data_layout.md](references/data_layout.md), and [references/metrics.md](references/metrics.md).
For adapter design and contract examples, read [references/verification_contracts.md](references/verification_contracts.md).

## Layout-First Optimization Workflow

### Step 1: Parse and Validate

1. Parse baseline expression.
2. Validate operators and arity.
3. Confirm VecLang constraints from [references/veclang_spec.md](references/veclang_spec.md).

### Step 2: Classify the Packing Problem

Before generating candidates, classify the active bottleneck:

1. batch-axis throughput,
2. global layout propagation and compaction,
3. convolution-window multiplexing,
4. bubble-aware ciphertext fusion,
5. tile or interleaved cross-layer continuity,
6. hybrid channel or replication alternation.

Read only the matching section(s) inside
[references/packing_foundations.md](references/packing_foundations.md).

### Step 3: Baseline Profiling

Collect both proxy and real metrics:

1. `multiplicative_depth`,
2. `total_operations`,
3. `expression_depth`,
4. weighted proxy,
5. measured runtime/noise.

### Step 4: Generate Diverse Layout Hypotheses

Enumerate all distinct suggested expressions produced by mixed layout tactics:

1. slot assignment and lane regrouping alternatives,
2. vectorization alternatives,
3. dense vs controlled-gap packing alternatives,
4. strategy-derived templates when they match the bottleneck:
   - batch-axis SIMD packing,
   - logical layout propagation and compaction,
   - diagonal or window-multiplexed packing,
   - bubble-aware post-encryption fusion,
   - tile tensor or interleaved packing,
   - hybrid channel or replication packing, 2D gap packing, or PRCR-style reuse,
5. layout-compatible rewrites for adjacent stages.

Continue expanding newly discovered valid candidates until no new distinct
suggested expressions remain, or until an explicit user-specified budget/time
limit is reached.

Avoid single greedy chains.
Do not force a strategy whose assumptions do not match the benchmark.

### Step 5: Candidate Filtering

Before expensive checks:

1. deduplicate by canonical expression,
2. reject invalid parse/type,
3. keep every remaining valid suggested expression; do not prune by beam width,
   frontier size, or proxy-metric dominance.

### Step 6: Contract-Aware Verification

Run verification policy from "Equivalence Policy" section.
Only keep candidates with `proved` status under an allowed contract.

### Step 7: Runtime and Noise Evaluation

Run actual CHEHAB checks on every verified candidate.
Use repeated evaluation for finalists and compare median runtime when possible.

### Step 8: Global Candidate Archive

Track the full verified candidate set across:

1. semantic validity confidence,
2. runtime,
3. noise budget,
4. proxy metrics.

### Step 9: Stop Criteria

Stop when:

1. no new distinct suggested expressions can be generated, or
2. budget/time limit reached.

## Ranking and Decision Rules

If actual runtime is available:

1. lower `execution_time_ms`,
2. noise safety (`remaining_noise_budget` threshold if provided),
3. tie-break by proxy metrics (`multiplicative_depth`, operations, depth, weighted proxy).

If actual runtime is expensive/unavailable:

1. rank by `multiplicative_depth`,
2. then `total_operations`,
3. then `expression_depth`,
4. then weighted proxy,
5. validate every surviving candidate with actual runtime before final
   recommendation when execution becomes available.

## Output Schema

Return a compact JSON object only:

```json
{
  "schema_version": "lite-1.0",
  "benchmark_name": "<benchmark_name>",
  "status": "completed | no_more_actions | unsafe_trace_rejected | invalid_expression | codex_error | codex_timeout | invalid_json_response | unknown",
  "attempts": 1,
  "elapsed_seconds": 0.0,
  "expressions": {
    "actual_expression": "<canonical baseline expression>",
    "optimized_expression": "<canonical optimized expression>"
  },
  "think": "<think>full trace: objective, baseline profile, explored layout hypotheses, rejected alternatives, selected contract, runtime/noise evidence, final rationale</think>",
  "metrics": {
    "symbolic": {
      "before": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
      "after": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
      "delta": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0 }
    },
    "execution": {
      "before": { "execution_time_ms": null, "remaining_noise_budget": null },
      "after": { "execution_time_ms": null, "remaining_noise_budget": null },
      "delta": { "execution_time_ms": null, "remaining_noise_budget": null }
    }
  }
}
```

Mandatory reporting content inside `think`:

1. whether output layout changed,
2. selected verification contract,
3. strongest rejected candidate and why,
4. runtime and noise comparison evidence,
5. which packing strategy informed the final packing decision.

## Dependencies

SMT verification requires `z3-solver`.
Use skill-local virtualenv:

```bash
SKILL_PY=".codex/skills/fhe-data-layout-optimizer/.venv/bin/python"
"$SKILL_PY" - <<'PY'
import z3
print(z3.get_version_string())
PY
```

Install dependencies:

```bash
SKILL_PY=".codex/skills/fhe-data-layout-optimizer/.venv/bin/python"
"$SKILL_PY" -m pip install -r .codex/skills/fhe-data-layout-optimizer/requirements.txt
```
