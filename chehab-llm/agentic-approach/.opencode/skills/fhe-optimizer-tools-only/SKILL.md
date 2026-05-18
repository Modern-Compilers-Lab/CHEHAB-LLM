---
name: fhe-optimizer-tools-only
description: Optimize VecLang expressions for Fully Homomorphic Encryption circuits using only local, in-process Python tools (no MCP). Use when asked to optimize, simplify, or reduce the depth/cost of FHE expressions written in CHEHAB's VecLang DSL. Triggers include requests to reduce multiplicative depth, minimize operations, vectorize scalar expressions, or analyze FHE circuit cost. Also use when asked about VecLang syntax or FHE optimization strategies in environments where the CHEHAB MCP server is unavailable.
---
# FHE Expression Optimizer (Tools-Only)

Manual, reasoning-driven optimization of VecLang (Chehab S-expression) programs
for FHE, using **only the local Python tools** shipped with this skill. No MCP
server is required and no MCP tool is ever called from this skill.

The assistant performs optimization **by reasoning**. Local tools are used for
parsing, validation, proxy metrics, equivalence checking, **and real HE
execution metrics**. The real execution path is provided by the in-process
`tools/veclang_runner.py` module — the same standalone runner used by
`fhe-evolve` — which drives CHEHAB codegen + cmake build + HE binary execution
without going through any MCP server.

## Quick Reference

| Task                                 | Action                                                                                                      |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| Optimize an expression               | Perform optimization manually in the assistant; use tools only for parsing/validation/verification          |
| Use real execution metrics           | Call `tools/veclang_runner.py::run_veclang_expression` or `run_veclang_expression_repeated` directly        |
| Use fast proxy metrics               | Use `tools/metrics.py` (`multiplicative_depth`, `weighted_proxy_cost`, op counts, expression depth)         |
| Parse / validate                     | Use `tools/parser.py`, `tools/semantics.py`                                                                 |
| Verify equivalence                   | Use `tools/verify.py` with an explicit contract from `tools/contracts.py`                                   |
| Explore search space                 | Keep multiple candidates alive; prune dominated ones instead of using a greedy single path                  |
| Handle layout changes                | Layout is an optimization degree of freedom by default; preserve only when explicitly required              |
| Understand FHE optimization concepts | Read [references/fhe_optimization_principles.md](references/fhe_optimization_principles.md)                 |
| Understand VecLang syntax            | Read [references/veclang_spec.md](references/veclang_spec.md)                                               |
| Understand cost metrics              | Read [references/metrics.md](references/metrics.md)                                                         |

## Local Tools (tools/)

These tools are **only** for parsing, validation, metrics, equivalence
checking, and direct HE execution. Do **not** implement or use automated
optimization logic in code.

- `tools/parser.py`: Proper Chehab S-expression parser.
- `tools/semantics.py`: Format/type validation + evaluator.
- `tools/metrics.py`: multiplicative depth, weighted proxy cost, expression depth, op counts, rotation count.
- `tools/contracts.py`: Equivalence contracts (`strict_contract`, `input_projection_contract`).
- `tools/verify.py`: Random testing + symbolic normalization + SMT verification.
- `tools/smt.py`: SMT equivalence checker (requires `z3-solver`).
- `tools/proof_artifacts.py`: Persistent proof artifact writer.
- `tools/replay_proof.py`: Replay checker for saved verification manifests.
- `tools/veclang_runner.py`: **Direct CHEHAB runner** (codegen → cmake build → HE
  execution). Replaces the MCP `chehab.run_veclang_expression*` tools with an
  in-process Python call.

## No-MCP Policy

This skill does not use any MCP tool. In particular:

- Do **not** call `chehab.run_veclang_expression`.
- Do **not** call `chehab.run_veclang_expression_repeated`.
- Do **not** call any other `chehab.*` MCP tool.
- Do **not** attempt to discover MCP tools via `tools/list`.

Real execution metrics are obtained instead by calling
`tools/veclang_runner.py` directly from Python (see the snippet below). This
runner is feature-equivalent to the MCP `run_veclang_expression*` tools, but
runs in-process with no server dependency, so it works in environments where
the CHEHAB MCP server is unavailable or misconfigured.

## Dependencies

SMT verification requires `z3-solver` in the skill-local virtualenv (the
shared `.codex/skills/fhe-optimizer/.venv` is reused). Install via
`pip install -r .codex/skills/fhe-optimizer-tools-only/requirements.txt` if
missing. If `z3-solver` is missing, SMT stages return `inconclusive` instead
of hard failing; random checks and symbolic checks can still run.

The direct runner (`tools/veclang_runner.py`) requires a built CHEHAB tree:

- Read `CHEHAB_WORKSPACE_ROOT` from the environment. It must point at the
  repository root that contains `benchmarks/veclang_runtime/he_template/`
  and a `build/` directory with
  `benchmarks/veclang_runtime/veclang_runtime` already built.
- `build_dir` defaults to `<workspace_root>/build`.
- Do NOT hardcode a workspace path — it varies by machine. Always resolve
  it from `os.environ["CHEHAB_WORKSPACE_ROOT"]`.

### Tool Usage (Python)

Static / verification tools:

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

Direct HE execution (replaces MCP):

```python
import os
from pathlib import Path
from tools.veclang_runner import (
    VecLangRunnerConfig,
    run_veclang_expression,
    run_veclang_expression_repeated,
)

config = VecLangRunnerConfig(
    workspace_root=Path(os.environ["CHEHAB_WORKSPACE_ROOT"]),
    # build_dir defaults to <workspace_root>/build
    vector_width=None,            # infer from the expression
    input_slot_count=1,           # one logical scalar per input symbol
    default_input_value=1,
    timeout_seconds=180.0,
    execution_runs=3,             # ignored by run_veclang_expression
)

# Single run
single = run_veclang_expression("(Vec (+ a b) (+ c d))", config)
if single.success:
    print(single.execution_time_ms, single.remaining_noise_budget)
else:
    print("error stage:", single.error_stage, single.error)

# Repeated run (statistically robust ranking)
repeated = run_veclang_expression_repeated("(Vec (+ a b) (+ c d))", config)
if repeated.success:
    print(repeated.mean_execution_time_ms, repeated.mean_remaining_noise_budget)
```

The runner **never raises** on execution failure — inspect `result.success`,
`result.error`, and `result.error_stage` to decide what to do.

## Direct Runner Calibration (replaces MCP calibration)

Keep the runner context fixed across compared candidates so measurements are
comparable:

1. Same `vector_width` (or always rely on inference).
2. Same `input_slot_count`.
3. Same input policy (`default_input_value` or explicit `input_values`).

Self-contained calibration (no benchmark-name suffix heuristics):

1. Set `input_slot_count` from the input-symbol semantics visible in the
   prompt or expression:
   - if symbols like `in_<row>_<col>`, `v_i`, or similar each denote one
     logical scalar input, use `input_slot_count = 1`
   - only use `input_slot_count > 1` when the prompt explicitly states that
     each symbol already carries packed lanes or provides per-symbol slot
     vectors
2. Set `vector_width` from explicit task context or expression semantics, then
   keep it fixed for baseline and all candidate evaluations in the same run.
   Passing `vector_width=None` lets the runner infer it from the outer `Vec`.
3. Never infer `input_slot_count` from a trailing benchmark suffix like `_<N>`.
4. Pass the same `default_input_value` (or explicit `input_values`) for all
   candidates in the same comparison.
5. Do not compare candidates evaluated under different `input_slot_count`,
   `vector_width`, or input settings.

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

Optionally, capture a real-execution baseline by calling
`run_veclang_expression_repeated` once on the input expression.

### Step 3: Explore Search Space Efficiently

Use a bounded multi-candidate search instead of a single greedy chain.

Mandatory policy for benchmark optimization runs:

1. Keep 4-8 active candidates per round (unless fewer valid candidates exist after validation/deduplication).
2. In actual mode, run `run_veclang_expression_repeated` on the top 2-3
   candidates per round. In estimated mode, run real execution at the finalist
   stage only.
3. Choose candidate generation strategy end-to-end based on measured
   objectives and verification constraints.

At each search round:

1. **Expand** each active candidate.
2. **Deduplicate** by canonical expression string to avoid reevaluating equivalent trees.
3. **Score** with proxy metrics (`multiplicative_depth`, `weighted_proxy_cost`); run real execution on top candidates.
4. **Prune** dominated candidates, then keep a bounded active candidate set.
5. **Record** selected move and strongest rejected alternative.

Recommended defaults:

- Active candidate width: 4-8
- Expansions per candidate per round: 4-12
- Real-execution checks per round: top 2-3 candidates
- Early stop when frontier stalls for 2-3 rounds
- Finalist measurement: 1 warmup + 3 measured runs per finalist (median runtime
  ranking). With `run_veclang_expression_repeated`, set `execution_runs=3` and
  the runner builds once and reruns the binary three times.

**Decision priorities:**

- Minimize the two objectives (equal priority): `multiplicative_depth` and `weighted_proxy_cost` (see [references/metrics.md](references/metrics.md)).
- `execution_time_ms` (from `tools/veclang_runner.py`) is a secondary
  validation signal for finalist ranking.
- `remaining_noise_budget` is a validity gate: reject or penalize candidates
  where the budget is exhausted.
- Allow temporary regressions when they unlock stronger follow-up improvements.
- Break ties deterministically: multiplicative_depth → weighted_proxy_cost → execution_time_ms (if known) → total_operations → expression_depth.
- Return `no_more_actions` only when tested finalists are not better than
  baseline beyond a noise margin (for example <= 3% runtime difference).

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
- Symbolic and execution metrics before/after. Execution metrics come from
  `tools/veclang_runner.py`, not from any MCP tool.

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
6. `metrics.execution.before/after` are baseline vs selected optimized real
   execution metrics from `tools/veclang_runner.py` when available; use `null`
   for unknown values (for example, when the runner failed or was skipped).

## Guidelines

1. Never claim global optimality — this is manual, local reasoning
2. Never introduce CSE or `let` bindings
3. All expressions must remain valid prefix VecLang with binary `+`/`*`
4. Data layout changes are allowed
5. Show each selected transformation with rationale and the top rejected alternative
6. Never call any MCP tool; use `tools/veclang_runner.py` directly for any
   real-execution needs


## Reference Files

- [references/fhe_optimization_principles.md](references/fhe_optimization_principles.md) — General encrypted-compute optimization concepts
- [references/veclang_spec.md](references/veclang_spec.md) — VecLang operators, syntax, and constraints
- [references/metrics.md](references/metrics.md) — Metric definitions and FHE cost interpretation
