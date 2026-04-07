---
name: fhe-optimizer
description: Optimize VecLang expressions for Fully Homomorphic Encryption circuits. Use when asked to optimize, simplify, or reduce the depth/cost of FHE expressions written in CHEHAB's VecLang DSL. Triggers include requests to reduce multiplicative depth, minimize operations, vectorize scalar expressions, or analyze FHE circuit cost. Also use when asked about VecLang syntax or FHE optimization strategies.
---
# FHE Expression Optimizer

Manual, reasoning-driven optimization of VecLang (Chehab S-expression) programs for FHE.
The assistant performs optimization **by reasoning**.
Use CHEHAB MCP for real execution metrics when practical, and use local tools for parsing, validation, metrics, and equivalence.

## Quick Reference

| Task                                 | Action                                                                                                      |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| Optimize an expression               | Perform optimization manually in the assistant; use tools only for parsing/validation/verification          |
| Use real execution metrics           | Use only CHEHAB MCP `chehab.run_veclang_expression` with consistent `vector_width`/`input_slot_count` |
| Use fast proxy metrics               | Use `tools/metrics.py` (`multiplicative_depth`, `weighted_proxy_cost`, op counts, expression depth)       |
| Explore search space                 | Keep multiple candidates alive; prune dominated ones instead of using a greedy single path                  |
| Handle layout changes                | Layout-preserving output is not required unless explicitly requested by the user                            |
| Plan slot layout                     | Compare dense packing vs controlled-gap (zero/non-zero) layouts; pick the lowest-rotation compatible plan |
| Understand FHE optimization concepts | Read[references/fhe_optimization_principles.md](references/fhe_optimization_principles.md)                     |
| Understand VecLang syntax            | Read[references/veclang_spec.md](references/veclang_spec.md)                                                   |
| Understand cost metrics              | Read[references/metrics.md](references/metrics.md)                                                             |
| Understand MCP workflow              | Read[references/mcp_workflow.md](references/mcp_workflow.md)                                                   |

## Local Tools (tools/)

These tools are **only** for parsing, validation, metrics, and equivalence checking.
Do **not** implement or use automated optimization logic in code.

- `tools/parser.py`: Proper Chehab S-expression parser.
- `tools/semantics.py`: Format/type validation + evaluator.
- `tools/metrics.py`: multiplicative depth, expression depth, op counts.
- `tools/verify.py`: Random testing + SMT verification wrapper.
- `tools/smt.py`: SMT equivalence checker (requires `z3-solver`).
- `tools/proof_artifacts.py`: Persistent proof artifact writer.
- `tools/replay_proof.py`: Replay checker for saved verification manifests.

## General FHE Concepts

For compiler-agnostic reasoning about encrypted-compute optimization tradeoffs,
read [references/fhe_optimization_principles.md](references/fhe_optimization_principles.md)
before large search decisions.

## Slot Assignment Objective (Primary)

Treat slot assignment as a first-class optimization decision.

For each meaningful candidate family, evaluate:

1. **Dense packing**: maximize useful slot occupancy when it preserves downstream compatibility and avoids extra realignment.
2. **Controlled-gap packing**: intentionally keep zero/non-zero gaps when this reduces future rotations, conversions, or repacking.
3. **Compatibility pressure**: prefer layouts whose outputs match likely consumer alignment to prevent rotation chains.
4. **Measured balance**: choose by runtime/noise evidence, not by slot utilization alone.

Slot-efficiency and rotation-efficiency can conflict. This skill explicitly explores both and selects the best tradeoff.

## CHEHAB MCP Workflow (Execution-Tool Policy)

For this skill, MCP execution usage is restricted to these tools:

1. `chehab.run_veclang_expression`
2. `chehab.run_veclang_expression_repeated`

Do not call other MCP tools (`tools/list`, `chehab.configure_build`, `chehab.build`, `chehab.compile_benchmark`, `chehab.egraph_optimize`, etc.) in this skill workflow.

From these tools, use returned HE metrics:

- `chehab.run_veclang_expression`: `he_metrics.execution_time_ms`, `he_metrics.remaining_noise_budget`
- `chehab.run_veclang_expression_repeated`: `he_metrics_mean.execution_time_ms`, `he_metrics_mean.remaining_noise_budget`
- Prefer the repeated tool for noisy benchmarks and finalist comparisons.

If `remaining_noise_budget` is missing, treat it as unknown (not automatically invalid), and rely on runtime + proxy metrics.

For fair baseline-vs-candidate comparison, keep execution context fixed.
In this MCP-only skill flow, do not assume access to benchmark artifact files
unless those values are provided explicitly in prompt/context.

Keep evaluation context fixed across compared candidates:

1. Same `vector_width`
2. Same `input_slot_count`
3. Same input policy (`default_input_value` or explicit `input_values`)

Use self-contained calibration, not benchmark-name suffix heuristics:

1. Set `input_slot_count` from the input-symbol semantics visible in the prompt
   or expression:
   - if symbols like `in_<row>_<col>`, `v_i`, or similar each denote one
     logical scalar input, use `input_slot_count = 1`
   - only use `input_slot_count > 1` when the prompt explicitly states that
     each symbol already carries packed lanes or provides per-symbol slot
     vectors
2. Set `vector_width` from explicit task context or expression semantics, then
   keep it fixed for baseline and all candidate evaluations in the same run.
3. Never infer `input_slot_count` from a trailing benchmark suffix like `_<N>`.
4. Do not vary `input_slot_count` and `vector_width` as ad hoc calibration once
   the prompt or expression semantics determine them; keep them fixed for all
   candidate comparisons in the run.
5. Use the same input policy (`default_input_value` or explicit `input_values`)
   across compared candidates.

## Hybrid Evaluation Policy (Actual vs Estimated)

Default policy:

1. Prefer **actual mode** when expected evaluation is cheap:
   - runtime is usually short (for example around <= 60-120 seconds per candidate), or
   - candidate count is small.
2. Use **estimated mode** when evaluations are expensive:
   - rank by `multiplicative_depth` -> `weighted_proxy_cost` (both minimised; keep candidates that improve either).
3. In estimated mode, always validate top candidates with actual MCP execution before final recommendation:
   - run actual checks on top 2-3 estimated candidates.

Ranking guidance:

1. Actual mode primary objective: minimize `execution_time_ms`.
2. Actual mode constraint: maintain acceptable `remaining_noise_budget` (if provided by user or available from execution).
3. For noisy benchmarks, compare finalists by median runtime over repeated calls (not a single sample).
4. When candidates differ mainly by slot layout, prefer the one with better rotation behavior under measured runtime/noise.

## Optimization Objective (Layout-Flexible)

Default objective for this skill is performance optimization, not layout preservation.

1. You may explore and keep candidates that change packing, lane ordering, lane grouping, vector width, or intermediate data layout.
2. Controlled gaps are allowed optimization tools:
   - zero gaps: intentionally empty lanes to simplify downstream alignments,
   - non-zero gaps: lanes holding valid intermediates that are currently irrelevant but useful for later reuse/fusion.
3. Treat layout as an optimization degree of freedom, including dense and gap-aware slot assignment.
4. Preserve exact output layout only when the user explicitly asks for a fixed layout contract.
5. If final output layout differs from input layout, document that clearly inside the `think` text.
6. Do not reject a candidate solely because its data layout differs.

## Dependencies

SMT verification requires the Python package `z3-solver`.
Use the skill-local virtualenv directly for reproducible runs.

**Check if Z3 is available:**

```bash
SKILL_PY=".codex/skills/fhe-optimizer/.venv/bin/python"
"$SKILL_PY" - <<'PY'
import z3
print(z3.get_version_string())
PY
```

**Install dependencies in the skill venv:**

```bash
SKILL_PY=".codex/skills/fhe-optimizer/.venv/bin/python"
"$SKILL_PY" -m pip install -r .codex/skills/fhe-optimizer/requirements.txt
```

### Tool Usage (Python)

```python
from tools.parser import parse_sexpr
from tools.semantics import validate_chehab
from tools.metrics import compute_metrics, weighted_proxy_cost
from tools.contracts import input_projection_contract, strict_contract
from tools.verify import verify_equivalence

expr = parse_sexpr("(Vec (+ a b) (+ c d))")
validate_chehab(expr)
metrics = compute_metrics(expr)
proxy = weighted_proxy_cost(expr)
eq = verify_equivalence("(+ a b)", "(+ b a)", contract=strict_contract())
eq_shape_change_strict = verify_equivalence(
    "(+ a b)",
    "(Vec (+ a b) 0 0 0)",
    contract=strict_contract(),
)
eq_shape_change_projection = verify_equivalence(
    "(+ a b)",
    "(Vec (+ a b) 0 0 0)",
    contract=input_projection_contract(),
)
eq_with_artifacts = verify_equivalence(
    "(+ a b)",
    "(+ b a)",
    contract=strict_contract(),
    smt_corroborate_with=("cvc5",),
    proof_output_dir="/tmp/fhe_proofs",
)
# replay:
# python -m tools.replay_proof /tmp/fhe_proofs/.../manifest.json
```

## Optimization Workflow (Manual)

### Step 1: Parse and Validate Input

Validate the input VecLang expression:

1. Confirm all operators are in the allowed set (see [references/veclang_spec.md](references/veclang_spec.md))
2. Confirm `+` and `*` are strictly binary (no n-ary forms)
3. If a `vector_width` is specified, confirm the outer `Vec` length matches it
4. No CSE or `let` bindings — expressions must be fully expanded trees

If invalid, report the issue and stop.

### Step 2: Compute Baseline Metrics

Compute these metrics for the input expression:

- **multiplicative_depth**: longest chain of `*` / `VecMul` / `VecMulRot` nodes from any leaf to root
- **expression_depth**: maximum tree depth
- **total_operations**: count of all operator nodes
- **operation_counts**: per-operator breakdown (`+`, `*`, `-`, `<<`, `Vec`, `VecAdd`, etc.)
- **weighted_proxy_cost**: FHE-calibrated execution cost proxy (mul=200, rotation=150, add=1, mul-by-constant=15)
- **slot-layout notes**: dense-vs-gap profile and likely compatibility friction points for downstream stages

### Step 3: Explore Search Space Efficiently

Use a bounded multi-candidate search instead of a single greedy chain.

Mandatory policy for benchmark optimization runs:

1. Keep 4-8 active candidates per round (unless fewer valid candidates exist after validation/deduplication).
2. Run actual HE checks on top 2-3 candidates each round using `chehab.run_veclang_expression`.
3. Generate both dense-pack and controlled-gap slot-assignment candidates when feasible.
4. Choose candidate generation strategy end-to-end based on measured objective and verification constraints.

At each search round:

1. **Expand** each active candidate.
2. **Deduplicate** by canonical expression string to avoid reevaluating equivalent trees.
3. **Score** with actual HE metrics.
4. **Prune** dominated candidates, then keep a bounded active candidate set.
5. **Record** selected move and strongest rejected alternative.
6. **Track slot rationale**: for each finalist, record whether gains came from denser packing or deliberate gaps.

Recommended defaults:

- Active candidate width: 4-8
- Expansions per candidate per round: 4-12
- Actual HE checks per round: top 2-3 candidates
- Early stop when frontier stalls for 2-3 rounds
- Finalist measurement: 1 warmup + 3 measured runs per finalist (median runtime ranking)

**Decision priorities:**

- Two proxy objectives (both minimised): `multiplicative_depth` and `weighted_proxy_cost`.
  A candidate that improves one without worsening the other is always better.
  Keep both sides of a trade-off alive.
- Multiplicative depth reductions are highest priority (this directly affects FHE noise budget).
- Weighted cost is dominated by multiplications (200) and rotations (150); additions (1) are negligible.
  Multiplying by a constant costs only 15 (no relinearization).
- For layout-sensitive ties, prefer slot assignments that reduce rotation and conversion pressure over raw occupancy alone.
- Keep both dense and gap-aware hypotheses alive until measured evidence separates them.
- Allow temporary regressions when they unlock stronger follow-up improvements.
- Break ties deterministically: execution_time_ms (if known) → multiplicative_depth → weighted_proxy_cost → total_operations → expression_depth.
- Return `no_more_actions` only when tested finalists are not better than baseline beyond a noise margin (for example <= 3% runtime difference).

### Step 4: Verify Equivalence

Before returning the result:

1. Verify optimized expressions with explicit contracts using `tools/contracts.py`
2. Use `tools/verify.py` (random contract checks -> exact symbolic normalization -> SMT fallback)
3. Default policy: `strict_contract()` (full shape + lane equality after identity adapters)
4. For shape-changing rewrites, use the benchmark-specific observation contract:
   - `input_projection_contract()` only when benchmark semantics observe the original-width prefix of a wider optimized output
5. If verification is inconclusive, keep status conservative and document uncertainty in `think`.

### Step 5: Return Results

Report:

- Actual and optimized expressions (canonical prefix VecLang)
- Detailed `<think>...</think>` optimization trace (what changed, why selected, what was rejected, and verification evidence)
- Symbolic and execution metrics before/after/delta

## Output Format

Return a compact JSON object only (no markdown) using this schema:

```json
{
  "schema_version": "lite-1.0",
  "benchmark_name": "<benchmark_name>",
  "status": "completed | no_more_actions | unsafe_trace_rejected | invalid_expression | codex_error | codex_timeout | invalid_json_response | unknown",
  "attempts": 1,
  "elapsed_seconds": 0.0,
  "expressions": {
    "actual_expression": "<canonical VecLang input/baseline expression>",
    "optimized_expression": "<canonical VecLang optimized expression>"
  },
  "think": "<think>full optimization trace: objective/constraints, baseline analysis, explored candidates, rejected alternatives, verification checks, and final selection rationale</think>",
  "metrics": {
    "symbolic": {
      "before": { "multiplicative_depth": 0, "weighted_proxy_cost": 0, "rotation_count": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
      "after": { "multiplicative_depth": 0, "weighted_proxy_cost": 0, "rotation_count": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
      "delta": { "multiplicative_depth": 0, "weighted_proxy_cost": 0, "rotation_count": 0, "expression_depth": 0, "total_operations": 0 }
    },
    "execution": {
      "before": { "execution_time_ms": null, "remaining_noise_budget": null },
      "after": { "execution_time_ms": null, "remaining_noise_budget": null },
      "delta": { "execution_time_ms": null, "remaining_noise_budget": null }
    }
  }
}
```

Canonical requirements:

1. Keep only the fields above; do not emit `transformation_trace`, `equivalence_report`, `evaluation_mode`, `mcp_tools_used`, `candidate_evaluations`, or legacy candidate fields.
2. `think` must be wrapped in `<think>...</think>`.
3. `think` must include a full, explicit optimization trace for the complete run:
   - objective and constraints,
   - baseline metric interpretation,
   - chosen slot-assignment strategy (dense vs controlled-gap) and why,
   - candidate exploration steps and selected transformations,
   - strongest rejected alternatives with reasons,
   - equivalence/validation evidence and uncertainty handling,
   - final decision rationale.
   - keep the trace evidence-based and explicit; do not refer to hidden/internal-only deliberation.
4. Use canonical prefix VecLang for both expressions.
5. `metrics.symbolic.before/after/delta` are baseline vs selected optimized proxy metrics.
6. `metrics.execution.before/after/delta` are baseline vs selected optimized real execution metrics when available; use `null` for unknown values.
7. `delta` values must be `after - before`.

## Guidelines

1. Never claim global optimality — this is manual, local reasoning
2. Never introduce CSE or `let` bindings
3. All expressions must remain valid prefix VecLang with binary `+`/`*`
4. Data layout changes are allowed by default; preserve layout only if the user requests it
5. Show each selected transformation with rationale and the top rejected alternative
6. If SIMD batching is claimed, it must be explicit (vector ops present in the output)

## Reference Files

- [references/fhe_optimization_principles.md](references/fhe_optimization_principles.md) — General encrypted-compute optimization concepts
- [references/veclang_spec.md](references/veclang_spec.md) — VecLang operators, syntax, and constraints
- [references/metrics.md](references/metrics.md) — Metric definitions and FHE cost interpretation
- [references/mcp_workflow.md](references/mcp_workflow.md) — MCP single-tool policy and evaluation guidance
