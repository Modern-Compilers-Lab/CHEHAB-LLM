---
name: fhe-optimizer
description: Optimize VecLang expressions for Fully Homomorphic Encryption circuits. Use when asked to optimize, simplify, or reduce the depth/cost of FHE expressions written in CHEHAB's VecLang DSL. Triggers include requests to reduce multiplicative depth, minimize operations, vectorize scalar expressions, or analyze FHE circuit cost. Also use when asked about VecLang syntax or FHE optimization strategies.
---

# FHE Expression Optimizer

Manual, reasoning-driven optimization of VecLang (Chehab S-expression) programs for FHE.  
The assistant performs optimization **by reasoning**.  
Use CHEHAB MCP for real execution metrics when practical, and use local tools for parsing, validation, metrics, and equivalence.

## Quick Reference

| Task | Action |
|------|--------|
| Optimize an expression | Perform optimization manually in the assistant; use tools only for parsing/validation/verification |
| Use real execution metrics | Use CHEHAB MCP (`tools/list` -> `chehab.configure_build` -> `chehab.build` -> `chehab.run_veclang_expression`) |
| Use fast proxy metrics | Use `tools/metrics.py` (`multiplicative_depth`, op counts, expression depth) |
| Understand VecLang syntax | Read [references/veclang_spec.md](references/veclang_spec.md) |
| Understand cost metrics | Read [references/metrics.md](references/metrics.md) |
| Understand MCP workflow | Read [references/mcp_workflow.md](references/mcp_workflow.md) |

## Local Tools (tools/)

These tools are **only** for parsing, validation, metrics, and equivalence checking.  
Do **not** implement or use automated optimization logic in code.

- `tools/parser.py`: Proper Chehab S-expression parser.
- `tools/semantics.py`: Format/type validation + evaluator.
- `tools/metrics.py`: multiplicative depth, expression depth, op counts.
- `tools/verify.py`: Random testing + SMT verification wrapper (compiler-compatible auto equivalence).
- `tools/smt.py`: SMT equivalence checker (requires `z3-solver`).

## CHEHAB MCP Workflow (Preferred For Real Metrics)

When MCP is available, use this sequence:

1. Call `tools/list` first to confirm server/tool availability.
2. Build bootstrap once per session:
   1. `chehab.configure_build`
   2. `chehab.build`
3. Evaluate VecLang candidates with `chehab.run_veclang_expression`.
4. Use returned HE metrics:
   - `he_metrics.execution_time_ms`
   - `he_metrics.remaining_noise_budget`

If `remaining_noise_budget` is missing, treat it as unknown (not automatically invalid), and rely on runtime + proxy metrics.

## Hybrid Evaluation Policy (Actual vs Estimated)

Default policy:

1. Prefer **actual mode** when expected evaluation is cheap:
   - runtime is usually short (for example around <= 60-120 seconds per candidate), or
   - candidate count is small.
2. Use **estimated mode** when evaluations are expensive:
   - rank by `multiplicative_depth` -> `total_operations` -> `expression_depth`.
3. In estimated mode, always validate top candidates with actual MCP execution before final recommendation:
   - run actual checks on top 1-3 estimated candidates.

Ranking guidance:

1. Actual mode primary objective: minimize `execution_time_ms`.
2. Actual mode constraint: maintain acceptable `remaining_noise_budget` (if provided by user or available from execution).
3. Tie-breaker: lower `multiplicative_depth`, then fewer expensive ops (`*`, rotations).

## Dependencies

SMT verification requires the Python package `z3-solver`.

**Check if Z3 is available:**

```bash
python - <<'PY'
import z3
print(z3.get_version_string())
PY
```

**Install with uv (recommended if you use uv-managed envs):**

```bash
uv venv
uv pip install z3-solver
```

**Install with pip (inside your active venv):**

```bash
python -m pip install z3-solver
```

### Tool Usage (Python)

```python
from tools.parser import parse_sexpr
from tools.semantics import validate_chehab
from tools.metrics import compute_metrics
from tools.verify import verify_equivalence

expr = parse_sexpr("(Vec (+ a b) (+ c d))")
validate_chehab(expr)
metrics = compute_metrics(expr)
eq = verify_equivalence("(+ a b)", "(+ b a)")
eq_shape_change = verify_equivalence("(+ a b)", "(Vec (+ a b) 0 0 0)")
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

### Step 3: Apply Transformations Iteratively

At each step:

1. **Enumerate** a small set of applicable algebraic or vectorization transformations
2. **Evaluate** each candidate's metrics
3. **Compare** candidates using lexicographic order: multiplicative_depth → expression_depth → total_operations
4. **Select** the best candidate with a one-line rationale
5. **Record** why the top rejected alternative was not selected

Repeat until no improving transformations remain or the user stops.

**Decision priorities:**
- Multiplicative depth reductions are highest priority (this directly affects FHE noise budget)
- Prefer SIMD vectorization when it does not worsen multiplicative depth
- Allow temporary regressions only when they enable stronger follow-up improvements
- Break ties deterministically: multiplicative_depth → expression_depth → total_operations → trace length

### Step 4: Verify Equivalence

Before returning the result:

1. Verify the optimized expression is semantically equivalent to the input with the tool's auto policy
2. Use algebraic reasoning (commutativity, associativity, identity rules) to justify equivalence
3. Use `tools/verify.py` for random testing + SMT checks
4. Auto policy details:
   - exact equality for scalar<->scalar and equal-width vector<->vector
   - lane-0 projection when comparing mismatched shapes (e.g. scalar<->vector)
5. If equivalence cannot be confirmed, revert to the last verified-safe state

### Step 5: Return Results

Report:
- Input and optimized expressions (canonical prefix VecLang)
- Baseline and optimized metrics with deltas
- Ordered transformation trace with per-step rationale
- Equivalence justification

## Output Format

```json
{
  "status": "completed | no_more_actions | unsafe_trace_rejected | invalid_expression",
  "input_expression": "<canonical VecLang>",
  "optimized_expression": "<canonical VecLang>",
  "baseline_metrics": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
  "optimized_metrics": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
  "delta": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0 },
  "transformation_trace": [
    { "step": 1, "change": "description", "rationale": "why this step", "rejected_alternative": "why not" }
  ],
  "equivalence_report": { "equivalent": true, "method": "manual_reasoning+random+SMT", "reason": "..." }
}
```

When MCP was used, include:

```json
{
  "evaluation_mode": "actual | estimated | hybrid",
  "mcp_tools_used": ["chehab.configure_build", "chehab.build", "chehab.run_veclang_expression"],
  "actual_metrics": {
    "execution_time_ms": 0.0,
    "remaining_noise_budget": null
  }
}
```

## Example

**Input:**
```
(Vec (+ (+ in_0_0 in_0_1) (+ in_1_0 in_1_1)) (+ (+ in_0_1 in_0_2) (+ in_1_1 in_1_2)))
```

**Step 1 — Baseline metrics:**
- multiplicative_depth: 0, expression_depth: 3, total_operations: 6, operation_counts: {`+`: 6, `Vec`: 1}

**Step 2 — Apply vectorization (group lane-wise adds):**
```
(VecAdd (Vec (+ in_0_0 in_0_1) (+ in_0_1 in_0_2)) (Vec (+ in_1_0 in_1_1) (+ in_1_1 in_1_2)))
```
- Rationale: groups additions across vector lanes into a single VecAdd, enabling SIMD execution
- Rejected alternative: identity padding, no structural improvement

**Result metrics:**
- multiplicative_depth: 0, expression_depth: 3, total_operations: 5 (VecAdd replaces 2 additions)
- delta: total_operations −1

## Guidelines

1. Never claim global optimality — this is manual, local reasoning
2. Never introduce CSE or `let` bindings
3. All expressions must remain valid prefix VecLang with binary `+`/`*`
4. If SIMD batching is claimed, it must be explicit (vector ops present in the output)
5. Show each selected transformation with rationale and the top rejected alternative

## Reference Files

- [references/veclang_spec.md](references/veclang_spec.md) — VecLang operators, syntax, and constraints
- [references/metrics.md](references/metrics.md) — Metric definitions and FHE cost interpretation
- [references/mcp_workflow.md](references/mcp_workflow.md) — MCP tool sequence and hybrid evaluation policy
