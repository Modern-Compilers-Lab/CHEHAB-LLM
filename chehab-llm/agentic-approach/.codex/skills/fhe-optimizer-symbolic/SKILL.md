---
name: fhe-optimizer-symbolic
description: Optimize VecLang expressions for Fully Homomorphic Encryption circuits using ONLY symbolic objectives (multiplicative_depth and weighted_proxy_cost). No real HE execution, no MCP. Use when asked to optimize, simplify, or reduce the depth/cost of FHE expressions written in CHEHAB's VecLang DSL in environments where building/running the SEAL binary is unavailable or undesired.
---
# FHE Expression Optimizer (Symbolic-Only)

Manual, reasoning-driven optimization of VecLang (Chehab S-expression) programs
for FHE, using **only the local Python tools** shipped with this skill. **No
real HE execution is performed** — there is no codegen, no cmake build, and no
SEAL binary invocation. Ranking is purely symbolic, driven by
`multiplicative_depth` and `weighted_proxy_cost`.

The assistant performs optimization **by reasoning**. Local tools are used for
parsing, validation, proxy metrics, and equivalence checking only.

## Quick Reference

| Task                                 | Action                                                                                              |
| ------------------------------------ | --------------------------------------------------------------------------------------------------- |
| Optimize an expression               | Perform optimization manually in the assistant; use tools only for parsing/validation/verification  |
| Use proxy metrics                    | Use `tools/metrics.py` (`multiplicative_depth`, `weighted_proxy_cost`, op counts, expression depth) |
| Parse / validate                     | Use `tools/parser.py`, `tools/semantics.py`                                                         |
| Verify equivalence                   | Use `tools/verify.py` with an explicit contract from `tools/contracts.py`                           |
| Explore search space                 | Keep multiple candidates alive; prune dominated ones instead of using a greedy single path          |
| Handle layout changes                | Layout is an optimization degree of freedom by default; preserve only when explicitly required      |
| Understand FHE optimization concepts | Read [references/fhe_optimization_principles.md](references/fhe_optimization_principles.md)         |
| Understand VecLang syntax            | Read [references/veclang_spec.md](references/veclang_spec.md)                                       |
| Understand cost metrics              | Read [references/metrics.md](references/metrics.md)                                                 |

## Local Tools (tools/)

These tools are **only** for parsing, validation, metrics, and equivalence
checking. Do **not** implement or use automated optimization logic in code.

- `tools/parser.py`: Proper Chehab S-expression parser.
- `tools/semantics.py`: Format/type validation + evaluator.
- `tools/metrics.py`: multiplicative depth, weighted proxy cost, expression depth, op counts, rotation count.
- `tools/contracts.py`: Equivalence contracts (`strict_contract`, `input_projection_contract`).
- `tools/verify.py`: Random testing + symbolic normalization + SMT verification.
- `tools/smt.py`: SMT equivalence checker (requires `z3-solver`).
- `tools/proof_artifacts.py`: Persistent proof artifact writer.
- `tools/replay_proof.py`: Replay checker for saved verification manifests.

## No-Execution Policy

This skill does not run any HE binary and does not call any MCP tool. In
particular:

- There is **no** `tools/veclang_runner.py` and **no** `tools/veclang_execution.py`.
- Do **not** attempt to import a VecLang runner — the module does not exist
  in this skill.
- Do **not** call `chehab.run_veclang_expression` or any `chehab.*` MCP tool.
- Do **not** attempt to discover MCP tools via `tools/list`.
- Do **not** invoke `cmake`, `veclang_runtime`, or any compiled binary as a
  side channel for measurement.

All ranking and finalist selection are based on symbolic objectives. The
output JSON `metrics.execution.before` and `metrics.execution.after` MUST be
`{"execution_time_ms": null, "remaining_noise_budget": null}`.

## Dependencies

SMT verification requires `z3-solver` in the skill-local virtualenv. Install
via `pip install -r .codex/skills/fhe-optimizer-symbolic/requirements.txt` if
missing. If `z3-solver` is missing, SMT stages return `inconclusive` instead
of hard failing; random checks and symbolic checks can still run.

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
```

## Optimization Workflow (Manual)

### Step 1: Parse and Validate Input

Validate the input VecLang expression:

1. Confirm all operators are in the allowed set (see [references/veclang_spec.md](references/veclang_spec.md))
2. Confirm `+` and `*` are strictly binary (no n-ary forms)
3. If a `vector_width` is specified, confirm the outer `Vec` length matches it
4. No CSE or `let` bindings — expressions must be fully expanded trees

Note: `validate_chehab()` enforces operator/arity/type constraints and
cross-vector consistency. It does not take `vector_width` as an argument, so
explicit runtime-width checks remain a workflow responsibility.

If invalid, report the issue and stop.

### Step 2: Compute Baseline Metrics

Compute these metrics for the input expression using `tools/metrics.py`:

- **multiplicative_depth**: longest chain of `*` / `VecMul` / `VecMulRot` nodes from any leaf to root
- **expression_depth**: maximum tree depth
- **total_operations**: count of all operator nodes
- **operation_counts**: per-operator breakdown (`+`, `*`, `-`, `<<`, `Vec`, `VecAdd`, etc.)
- **weighted_proxy_cost**: FHE-calibrated execution cost proxy (mul=200, rotation=150, add=1, mul-by-constant=15)

There is no real-execution baseline — the SEAL binary is never built or run.

### Step 3: Explore Search Space Efficiently

Use a bounded multi-candidate search instead of a single greedy chain.

Mandatory policy for benchmark optimization runs:

1. Keep 4-8 active candidates per round (unless fewer valid candidates exist after validation/deduplication).
2. Score candidates using **only** `multiplicative_depth` and `weighted_proxy_cost`.
3. Choose candidate generation strategy end-to-end based on those symbolic
   objectives and verification constraints.

At each search round:

1. **Expand** each active candidate.
2. **Deduplicate** by canonical expression string to avoid reevaluating equivalent trees.
3. **Score** with proxy metrics (`multiplicative_depth`, `weighted_proxy_cost`).
4. **Prune** dominated candidates, then keep a bounded active candidate set.
5. **Record** selected move and strongest rejected alternative.

Recommended defaults:

- Active candidate width: 4-8
- Expansions per candidate per round: 4-12
- Early stop when frontier stalls for 2-3 rounds

**Decision priorities (symbolic only):**

- Minimize the two objectives (equal priority): `multiplicative_depth` and `weighted_proxy_cost`.
- Allow temporary regressions when they unlock stronger follow-up improvements.
- Break ties deterministically: multiplicative_depth → weighted_proxy_cost → total_operations → expression_depth.
- Return `no_more_actions` only when no candidate strictly dominates the
  baseline on the two primary objectives.

### Step 4: Verify Equivalence

Before returning the result:

1. Verify optimized expressions with explicit contracts using `tools/contracts.py`
2. Use `tools/verify.py` (random contract checks → exact symbolic normalization → SMT)
3. Always pass a contract explicitly.
4. For same-shape comparisons, use `strict_contract()` (full shape + lane equality).
5. For shape-changing rewrites, use the benchmark-specific observation contract:
   - `input_projection_contract()` only when benchmark semantics observe the original-width prefix of a wider optimized output
6. If `contract` is omitted, `verify_equivalence()` falls back to
  `input_projection_contract()`; do not rely on this implicit behavior.
7. If verification is inconclusive, keep status conservative and document uncertainty in `think`.

Verification outcome handling:

- `proved`: candidate is contract-safe.
- `disproved` or `invalid`: reject candidate and keep a safe fallback.
- `inconclusive`: treat as unproved; retain a verified-safe fallback and report
  uncertainty explicitly.

### Step 5: Return Results

Report:

- Actual and optimized expressions (canonical prefix VecLang)
- Detailed `<think>...</think>` optimization trace (what changed, why selected, what was rejected, and verification evidence)
- Symbolic metrics before/after. Execution metrics MUST be null (see Output Format).

## Output Format

- **Required keys (all mandatory)**: the final JSON object MUST contain every
  one of these top-level keys — `schema_version`, `benchmark_name`, `status`,
  `attempts`, `elapsed_seconds`, `expressions`, `think`, `metrics`. A JSON with
  only `actual_expression`/`optimized_expression` (or any subset of the above)
  is invalid and will be rejected. If no improvement is found, return
  `status="no_more_actions"` with `optimized_expression` equal to
  `actual_expression`.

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
      "before": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
      "after": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} }
    },
    "execution": {
      "before": { "execution_time_ms": null, "remaining_noise_budget": null },
      "after": { "execution_time_ms": null, "remaining_noise_budget": null }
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
   - candidate exploration steps and selected transformations,
   - strongest rejected alternatives with reasons,
   - equivalence/validation evidence and uncertainty handling,
   - final decision rationale.
   - keep the trace evidence-based and explicit; do not refer to hidden/internal-only deliberation.
4. Use canonical prefix VecLang for both expressions.
5. `metrics.symbolic.before/after` are baseline vs selected optimized proxy metrics.
6. `metrics.execution.before/after` MUST always be
   `{"execution_time_ms": null, "remaining_noise_budget": null}` —
   real execution is disabled in this skill.

## Guidelines

1. Never claim global optimality — this is manual, local reasoning
2. Never introduce CSE or `let` bindings
3. All expressions must remain valid prefix VecLang with binary `+`/`*`
4. Data layout changes are allowed
5. Show each selected transformation with rationale and the top rejected alternative
6. Never call any MCP tool, never import a VecLang runner, never invoke any
   compiled binary — ranking is symbolic-only

## Reference Files

- [references/fhe_optimization_principles.md](references/fhe_optimization_principles.md) — General encrypted-compute optimization concepts
- [references/veclang_spec.md](references/veclang_spec.md) — VecLang operators, syntax, and constraints
- [references/metrics.md](references/metrics.md) — Metric definitions and FHE cost interpretation
