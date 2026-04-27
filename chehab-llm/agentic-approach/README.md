# Agentic Approach to FHE Expression Optimization

> Reasoning-driven optimization of CHEHAB **VecLang** expressions for Fully
> Homomorphic Encryption (FHE), packaged as three Codex/Copilot **skills**
> with a shared, audit-grade verification toolbox.

---

## 1. Overview

This directory packages an **LLM-as-optimizer** approach to FHE circuit
optimization. The optimization itself is performed by an OpenAI Codex /
GitHub Copilot agent that **reasons** about VecLang programs (CHEHAB's
S-expression DSL). The Python code shipped here is a deliberately passive
*toolbox* that the agent calls to:

1. **parse and type-check** candidate expressions,
2. **score** them with a SEAL/BFV-calibrated cost proxy,
3. **prove or disprove** semantic equivalence between the baseline and each
   candidate (random → symbolic → SMT, with multi-solver corroboration),
4. **execute** candidates end-to-end through CHEHAB codegen + SEAL HE
   compilation + binary execution, returning real `execution_time_ms` and
   `remaining_noise_budget`,
5. **persist tamper-evident proof artifacts** that can be independently
   replayed.

The split between *agent reasoning* and *passive tooling* is intentional:
the tools never make optimization decisions, never auto-rewrite expressions,
and never silently fall back to weaker correctness guarantees. Search,
candidate generation, and trade-off resolution all live in the LLM.

---

## 2. Why This Approach

FHE compilation is dominated by three cost drivers:

| Driver | Why it matters |
|---|---|
| **Multiplicative depth** | Sets minimum encryption parameters; reducing depth from 3 → 2 can mean 2–4× smaller params and proportional speedup of *every* op. |
| **Weighted operation mix** | A multiplication costs ~200× an addition; a rotation ~150×; multiplying by a plaintext constant is 13× cheaper than ct-ct. |
| **Data layout** | Slot placement determines how many rotations and repacking steps a circuit needs; locally-good rewrites can become globally bad if they break downstream layout compatibility. |

Classical compiler passes optimize one driver at a time. An LLM, in
contrast, can reason *jointly* about algebraic rewrites, vectorization
choices, and packing strategy — provided it is forced to:

1. only emit valid VecLang,
2. measure rather than guess (via the proxy and real-execution backends),
3. **prove** equivalence under an explicit observation contract before
   accepting a rewrite.

The skills enforce all three through their `SKILL.md` contracts and the
shared `tools/` library.

---

## 3. The Three Skills

All three skills share the same workflow, the same JSON output schema, and
~80 % of the Python toolbox. They differ only in **how real HE metrics are
obtained**, and in the variant focus of `fhe-data-layout-optimizer`.

| Skill | Real-execution backend | Use when |
|---|---|---|
| [`.codex/skills/fhe-optimizer/`](.codex/skills/fhe-optimizer/) | CHEHAB **MCP** server (`chehab.run_veclang_expression*`) | A CHEHAB MCP server is reachable. |
| [`.codex/skills/fhe-optimizer-tools-only/`](.codex/skills/fhe-optimizer-tools-only/) | In-process Python ([`tools/veclang_runner.py`](.codex/skills/fhe-optimizer-tools-only/tools/veclang_runner.py)) | No MCP available — same pipeline, no server. |
| [`.codex/skills/fhe-data-layout-optimizer/`](.codex/skills/fhe-data-layout-optimizer/) | Hardened in-process Python ([`tools/veclang_execution.py`](.codex/skills/fhe-data-layout-optimizer/tools/veclang_execution.py)) | Layout-first variant; ships with packing-strategy literature and an exhaustive (not bounded) candidate enumeration policy. |

Each skill exposes a `SKILL.md` (the prompt the agent reads on invocation)
and an `agents/openai.yaml` (`display_name`, `default_prompt`,
`allow_implicit_invocation: true`).

### 3.1 `fhe-optimizer` (MCP-backed)
- Real metrics via two MCP tools only — never `tools/list`, never `egraph_optimize`, never `compile_benchmark`.
- Bounded multi-candidate search: 4–8 active candidates per round, 4–12 expansions each, top 2–3 measured per round; early-stop after 2–3 stalled rounds.
- Finalist measurement = 1 warmup + 3 measured runs; rank by **median** of per-call means.

### 3.2 `fhe-optimizer-tools-only` (no MCP)
- Identical search policy.
- Real metrics via direct Python call into [`veclang_runner.py`](.codex/skills/fhe-optimizer-tools-only/tools/veclang_runner.py).
- Requires `CHEHAB_WORKSPACE_ROOT` env var pointing at a built CHEHAB tree
  with `benchmarks/veclang_runtime/he_template/` and a `build/` containing
  the `veclang_runtime` binary.
- Forbids every `chehab.*` MCP call by policy.

### 3.3 `fhe-data-layout-optimizer` (layout-first)
- **Mandatory documentation graph**: `packing_foundations → data_layout → slot_assignment → verification_contracts → fhe_optimization_principles → metrics → veclang_spec → mcp_workflow`.
- Classifies the active bottleneck into one of six packing buckets (batch-axis SIMD, logical layout propagation, diagonal/window-multiplexed, bubble-aware fusion, tile/interleaved, hybrid channel/replication) and reads only the matching `packing_foundations.md` section.
- **Exhaustive** candidate enumeration: keep every verified candidate; no proxy-dominated pruning.
- Ranks primarily by measured runtime, then noise, then proxy.
- Uses a different (simpler, layout-tuned) cost weight table — see [`tools/metrics.py`](.codex/skills/fhe-data-layout-optimizer/tools/metrics.py): scalar ops 250, `<<` 50, `VecAdd*` 1, `VecMul` 100, `VecMulRot` 120, plus `+ abs(rotation_amount)` per rotation node.

---

## 4. Repository Layout

```
agentic-approach/
├── .codex/skills/
│   ├── fhe-optimizer/                    # MCP-backed skill
│   ├── fhe-optimizer-tools-only/         # No-MCP skill (in-process runner)
│   └── fhe-data-layout-optimizer/        # Layout-first skill
├── .copilot-plugin/
│   ├── plugin.json                       # Plugin metadata
│   └── skills/fhe-optimizer-tools-only   # Symlink-style pointer to .codex
├── results/
│   └── agentic_tool_trace.jsonl          # Append-only trace of every tool call
└── README.md                             # This file
```

Each skill folder:

```
<skill>/
├── SKILL.md                              # The agent's contract / prompt
├── requirements.txt                      # z3-solver
├── agents/openai.yaml                    # Display name + default prompt
├── references/                           # Markdown the agent loads
│   ├── fhe_optimization_principles.md
│   ├── metrics.md
│   ├── mcp_workflow.md
│   ├── veclang_spec.md
│   └── (data-layout only) packing_foundations.md, data_layout.md,
│        slot_assignment.md, verification_contracts.md
├── tools/                                # Passive toolbox (Python)
│   ├── ast.py
│   ├── parser.py
│   ├── semantics.py
│   ├── metrics.py
│   ├── contracts.py
│   ├── normal_form.py
│   ├── smt.py
│   ├── verify.py
│   ├── proof_artifacts.py
│   ├── replay_proof.py
│   ├── tracing.py
│   └── (per-skill) veclang_runner.py / veclang_execution.py
└── tests/                                # pytest suite (regression + dataset)
```

---

## 5. The Shared Toolbox

The agent never optimizes via Python. Every tool here is purely *analytical*.

### 5.1 Parsing & semantics

- **[`tools/ast.py`](.codex/skills/fhe-optimizer/tools/ast.py)** —
  `Const`, `Var`, `Op`, `to_sexpr`, `walk`. Frozen-dataclass AST.
- **[`tools/parser.py`](.codex/skills/fhe-optimizer/tools/parser.py)** —
  hand-written tokenizer + recursive-descent S-expression parser. Raises
  `ParseError` with byte offsets.
- **[`tools/semantics.py`](.codex/skills/fhe-optimizer/tools/semantics.py)** —
  type validator (`validate_chehab`) and reference Python interpreter
  (`evaluate_expr`). Enforces:
  - `+` and `*` are **strictly binary**,
  - `-` is unary or binary,
  - rotation amounts must be `Const` integer literals,
  - vectors inside a single expression must have **one consistent width**.

### 5.2 Cost model

- **[`tools/metrics.py`](.codex/skills/fhe-optimizer/tools/metrics.py)** —
  SEAL BFV calibrated weights:

  | Op | Weight | Reality |
  |---|---|---|
  | `+`, `-`, `VecAdd`, `VecMinus`, `VecNeg` | **1** | polynomial add (~7 µs) |
  | `*`, `VecMul` (× constant) | **15** | `multiply_plain`, no relinearization (~100 µs) |
  | `*`, `VecMul` (ct × ct) | **200** | tensor product + relinearization (~3.5 ms) |
  | `<<` | **150** | key switching (~3 ms) |
  | `VecAddRot`, `VecMinusRot` | **151** | rotation + add |
  | `VecMulRot` (ct × ct) | **350** | rotation + multiply |
  | `Vec` | **0** | plaintext packing |

  - **Multiplicative depth** (`MUL_OPS = {*, VecMul, VecMulRot}`) is the
    dominant FHE objective.
  - `weighted_proxy_cost` is type-aware: it auto-detects plaintext operands
    (a `Const`, or a `Vec` of all `Const`) and applies the cheaper pt-ct
    weight.
  - Rotation amount does **not** affect cost — all SEAL rotations are one
    key-switching, regardless of shift.

### 5.3 Equivalence contracts

- **[`tools/contracts.py`](.codex/skills/fhe-optimizer/tools/contracts.py)** —
  defines how to *observe* outputs when comparing the baseline to a
  candidate. Two contracts ship:

  | Contract | Left | Right | Comparison |
  |---|---|---|---|
  | `strict_contract()` | identity | identity | full lane-wise equality (same width) |
  | `input_projection_contract()` | identity | `input_projection(width=None)` | compares full left to first-N lanes of right (`N = left_width`); requires `left_width ≤ right_width` |

  Layout-changing rewrites typically expand the output width; `strict`
  would falsely reject them, so the verifier expands to `input_projection`
  **only when benchmark semantics genuinely observe the prefix**.

### 5.4 Three-stage verification

The agent calls **[`tools/verify.py::verify_equivalence`](.codex/skills/fhe-optimizer/tools/verify.py)**,
which runs three stages in order:

1. **Random testing** (50 trials by default; first 5 use deterministic
   edge-value mixes from `[0, 1, -1, 2, -2]`, the rest are random in
   `[-10000, 10000]`). First mismatch ⇒ **`disproved`** with a JSON
   counterexample.
2. **Symbolic normalization** ([`tools/normal_form.py`](.codex/skills/fhe-optimizer/tools/normal_form.py)) —
   encodes both sides as **canonical multivariate polynomials** with
   integer coefficients. Equality is exact dictionary comparison. Bounded
   by `SymbolicLimits(max_terms_per_poly=50_000, max_total_terms=400_000)`;
   on overflow the stage is **skipped** (not failed) and verification
   falls through to SMT.
3. **SMT** ([`tools/smt.py`](.codex/skills/fhe-optimizer/tools/smt.py)) —
   Z3 by default, with **external corroboration** (cvc5). If any
   corroborator disagrees, the verdict is **downgraded to `inconclusive`**.

Final statuses: `proved` / `disproved` / `inconclusive` / `invalid`. The
SKILL.md tells the agent to **always pass the contract explicitly** and to
treat `inconclusive` as unproved.

### 5.5 Reproducible proof artifacts

- **[`tools/proof_artifacts.py`](.codex/skills/fhe-optimizer/tools/proof_artifacts.py)** —
  writes a `verify_<UTC>_<8-hex-uuid>/` directory containing:
  - `manifest.json` (schema `fhe-proof-v1`): expressions + sha256, contract,
    config, per-stage status (`random` / `symbolic` / `smt`), tool versions,
    file index, and replay command.
  - `query.smt2`: the exact Z3 query (when SMT ran).
  - `symbolic_certificate.json`: per-lane sha256 + preview of the canonical
    polynomial.
  - `counterexample.json`: when `disproved`.
- **[`tools/replay_proof.py`](.codex/skills/fhe-optimizer/tools/replay_proof.py)** —
  CLI (`python -m tools.replay_proof <manifest>`):
  - re-hashes both expressions,
  - re-runs `verify_equivalence` with the recorded config and compares the
    new verdict,
  - replays each external solver against the saved `query.smt2`,
  - re-evaluates saved counterexamples to confirm they still violate the
    contract,
  - exits 0 only if every check passes.

### 5.6 Tracing

**[`tools/tracing.py`](.codex/skills/fhe-optimizer/tools/tracing.py)** —
the `@trace_tool` decorator appends one JSONL line per tool call to
`$AGENTIC_TRACE_DIR/tool_trace.jsonl` (default: `./results/agentic_tool_trace.jsonl`).
Each line records `ts`, `tool`, `elapsed_ms`, JSON-safe `inputs` and
`output`, `error`, and a `benchmark` tag from `$AGENTIC_BENCHMARK_NAME`.
Tracing never raises — failures are swallowed silently to keep the tools
stable.

Decorated entry points: `parse_sexpr`, `validate_chehab`, `compute_metrics`,
`weighted_proxy_cost`, `verify_equivalence`, `check_equivalence`,
`run_veclang_expression`, `run_veclang_expression_repeated`.

### 5.7 Real-execution backends

Both runners build *fresh* per-candidate CHEHAB pipelines:

```
<build_dir>/veclang_runs/<uuid>/
├── vectorized_code.txt        # "<expr>\n<width width 1 0>\n"
├── inputs.txt                 # symbol names + type indicators
└── bench/
    ├── fhe_io_example.txt     # input slot values per symbol
    └── he/                    # CMakeLists.txt, main.cpp, utils.* (copied)
        └── build/main         # the SEAL binary
```

Stages: `codegen` (`veclang_runtime`) → `he_configure` (`cmake -S . -B build`)
→ `he_build` (`cmake --build build`) → `he_execution` (`./main`).
`stdout` + `stderr` are parsed for `execution_time_(ms)` and
`Remaining_noise_budget`. The repeated variant builds once then re-runs the
binary, averaging across non-failing runs.

- **[`veclang_runner.py`](.codex/skills/fhe-optimizer-tools-only/tools/veclang_runner.py)** —
  never raises; failures surface as `RunResult(success=False, error_stage=...)`
  so the agent can score failures rather than crash.
- **[`veclang_execution.py`](.codex/skills/fhe-data-layout-optimizer/tools/veclang_execution.py)** —
  hardened: `subprocess.Popen` + drain threads + 2 MB output cap, real
  process-group termination (`os.killpg`, Windows
  `CREATE_NEW_PROCESS_GROUP`), cooperative `cancel_event`, `_run_checked`
  that raises `VecLangExecutionError` with a JSON payload. **Forces
  `input_slot_count = 1` regardless of caller** (deliberate calibration).

---

## 6. The VecLang Surface

(Full grammar in each skill's [`references/veclang_spec.md`](.codex/skills/fhe-optimizer/references/veclang_spec.md).)

```
expr   := const | symbol | "(" op_name expr+ ")"
const  := integer
symbol := /[A-Za-z_][A-Za-z0-9_]*/      ; e.g. in_<row>_<col>, c<id>
```

| Op | Form | Notes |
|---|---|---|
| Add | `(+ a b)` | binary only |
| Mul | `(* a b)` | binary only |
| Sub | `(- a b)` | binary |
| Neg | `(- a)` | unary |
| Pack | `(Vec e0 e1 ... en)` | lanes must be scalar |
| Rotate | `(<< v k)` | `k` is an integer literal |
| Vector add/sub/mul | `(VecAdd v1 v2)` etc. | equal lengths |
| Vector negate | `(VecNeg v)` | |
| Fused rot+op | `(VecAddRot v k)`, `(VecMinusRot v k)`, `(VecMulRot v k)` | semantic: `op(v, <<(v, k))` |

**Forbidden**: `VecRot`, `>>`, n-ary `+`/`*`, `let` / CSE bindings.

---

## 7. Optimization Workflow

The five steps the agent must follow (per `SKILL.md`):

### Step 1 — Parse & validate
`parse_sexpr` → `validate_chehab`. If `vector_width` is supplied,
confirm the outer `Vec` matches.

### Step 2 — Baseline metrics
`compute_metrics` + `weighted_proxy_cost`. Optionally a real-execution
baseline via the runner.

### Step 3 — Bounded multi-candidate search

| Knob | Recommended value |
|---|---|
| Active candidates per round | 4–8 |
| Expansions per candidate per round | 4–12 |
| Real HE checks per round | top 2–3 |
| Early stop | frontier stalled 2–3 rounds |
| Finalist measurement | 1 warmup + 3 measured runs (median rank) |
| Noise band for "no-change" | ≤ 3 % runtime difference |

Round procedure: **expand → dedupe (canonical string) → score → prune
dominated → record selected + strongest rejected**.

### Step 4 — Verify equivalence
Always pass an explicit contract. Use `strict_contract()` for same-shape
comparisons; expand to `input_projection_contract()` only when benchmark
semantics genuinely observe the prefix of a wider output.

| Verdict | Action |
|---|---|
| `proved` | accept candidate |
| `disproved` / `invalid` | reject; keep verified fallback |
| `inconclusive` | treat as unproved; document uncertainty in `think` |

### Step 5 — Return JSON

The output schema (`schema_version: "lite-1.0"`) is **strict** — every
top-level key is mandatory:

```json
{
  "schema_version": "lite-1.0",
  "benchmark_name": "<name>",
  "status": "completed | no_more_actions | unsafe_trace_rejected | invalid_expression | codex_error | codex_timeout | invalid_json_response | unknown",
  "attempts": 1,
  "elapsed_seconds": 0.0,
  "expressions": {
    "actual_expression": "<canonical baseline VecLang>",
    "optimized_expression": "<canonical optimized VecLang>"
  },
  "think": "<think>full optimization trace ...</think>",
  "metrics": {
    "symbolic": {
      "before": { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} },
      "after":  { "multiplicative_depth": 0, "expression_depth": 0, "total_operations": 0, "operation_counts": {} }
    },
    "execution": {
      "before": { "execution_time_ms": null, "remaining_noise_budget": null },
      "after":  { "execution_time_ms": null, "remaining_noise_budget": null }
    }
  }
}
```

The `think` block must contain: objective + constraints, baseline reading,
explored candidates, strongest rejected alternatives, equivalence/validation
evidence, and the final selection rationale. Hidden internal-only
deliberation is forbidden — the trace must be evidence-based and explicit.

---

## 8. Decision Priorities

Per [`references/metrics.md`](.codex/skills/fhe-optimizer/references/metrics.md):

1. Minimize **`multiplicative_depth`** and **`weighted_proxy_cost`** jointly (equal priority).
2. `execution_time_ms` is a **secondary** validation signal for finalist ranking.
3. `remaining_noise_budget` is a **validity gate** — reject or penalize candidates that exhaust it; never treat it as an objective.
4. Deterministic tie-break:
   `multiplicative_depth → weighted_proxy_cost → execution_time_ms → total_operations → expression_depth`.
5. Return `no_more_actions` only when tested finalists are not better than the baseline beyond the noise margin.

---

## 9. Setup

### Prerequisites
- Python 3.10+
- `z3-solver` (recommended; missing Z3 ⇒ SMT stage returns `inconclusive`)
- For real-execution: a built CHEHAB tree (`veclang_runtime` binary, `benchmarks/veclang_runtime/he_template/`, SEAL on the `cmake` path)

### Install per-skill virtualenv

```bash
python -m venv .codex/skills/fhe-optimizer/.venv
.codex/skills/fhe-optimizer/.venv/bin/pip install \
    -r .codex/skills/fhe-optimizer/requirements.txt
```

(Same for `fhe-optimizer-tools-only` and `fhe-data-layout-optimizer`.)

### Environment for the in-process runners

```bash
export CHEHAB_WORKSPACE_ROOT=/path/to/chehab          # required
export CHEHAB_BUILD_DIR=$CHEHAB_WORKSPACE_ROOT/build  # optional override
export AGENTIC_TRACE_DIR=./results                    # optional; default ./results
export AGENTIC_BENCHMARK_NAME=box_blur_32             # optional tag in trace lines
```

### Run the test suites

```bash
cd .codex/skills/fhe-optimizer && pytest -q
cd .codex/skills/fhe-data-layout-optimizer && pytest -q
```

Notable suites:

- [`tests/test_results_json_suite.py`](.codex/skills/fhe-optimizer/tests/test_results_json_suite.py) — runs all 55 historical benchmark cases through parser round-trip, type validation, metric equality with recorded `before/after`, and the strict / `input_projection` equivalence policy.
- [`tests/test_smt_modes.py`](.codex/skills/fhe-optimizer/tests/test_smt_modes.py) — covers strict vs prefix contracts, missing Z3 ⇒ `inconclusive`, unknown-result handling.
- [`tests/test_smt_corroboration.py`](.codex/skills/fhe-optimizer/tests/test_smt_corroboration.py) — backend disagreement ⇒ `inconclusive`; missing solver doesn't change verdict.
- [`tests/test_proof_artifacts.py`](.codex/skills/fhe-optimizer/tests/test_proof_artifacts.py) and [`tests/test_verify_replay_edges.py`](.codex/skills/fhe-optimizer/tests/test_verify_replay_edges.py) — full write→replay round-trip, hash tampering detected, schema-mismatch rejected.

---

## 10. Programmatic Tool Usage

Static / verification tools (all three skills):

```python
from tools.parser import parse_sexpr
from tools.semantics import validate_chehab
from tools.metrics import compute_metrics, weighted_proxy_cost
from tools.contracts import strict_contract, input_projection_contract
from tools.verify import verify_equivalence

expr = parse_sexpr("(Vec (+ a b) (+ c d))")
validate_chehab(expr)
m = compute_metrics(expr)
cost = weighted_proxy_cost(expr)

eq = verify_equivalence(
    "(+ a b)", "(+ b a)",
    contract=strict_contract(),
    proof_output_dir="/tmp/fhe_proofs",   # optional; emits replayable artifacts
)
# eq.status ∈ {"proved", "disproved", "inconclusive", "invalid"}
```

Real execution (no MCP):

```python
import os
from pathlib import Path
from tools.veclang_runner import (
    VecLangRunnerConfig, run_veclang_expression, run_veclang_expression_repeated,
)

config = VecLangRunnerConfig(
    workspace_root=Path(os.environ["CHEHAB_WORKSPACE_ROOT"]),
    vector_width=None,         # infer from the outer Vec
    input_slot_count=1,        # one logical scalar per input symbol
    default_input_value=1,
    timeout_seconds=180.0,
    execution_runs=3,          # used by the repeated variant
)

single = run_veclang_expression("(Vec (+ a b) (+ c d))", config)
if single.success:
    print(single.execution_time_ms, single.remaining_noise_budget)
else:
    print("error stage:", single.error_stage, single.error)

repeated = run_veclang_expression_repeated("(Vec (+ a b) (+ c d))", config)
if repeated.success:
    print(repeated.mean_execution_time_ms, repeated.mean_remaining_noise_budget)
```

Replay a saved proof:

```bash
python -m tools.replay_proof /tmp/fhe_proofs/verify_<UTC>_<uuid>/manifest.json
```

---

## 11. Calibration Rules (Don't Skip These)

When using either real-execution backend, keep evaluation context **fixed
across compared candidates**:

1. Same `vector_width` (or always rely on inference).
2. Same `input_slot_count`.
3. Same input policy (`default_input_value` or explicit `input_values`).

Self-contained calibration — **do not** infer from benchmark-name suffixes:

1. Set `input_slot_count` from input-symbol semantics:
   - `in_<row>_<col>`, `v_i`, etc. denoting one logical scalar each ⇒ `input_slot_count = 1`.
   - `input_slot_count > 1` only when the prompt explicitly states each symbol carries packed lanes.
2. Set `vector_width` from explicit task context or expression semantics; hold fixed.
3. **Never** infer `input_slot_count` from a trailing `_<N>` suffix.
4. Never compare candidates evaluated under different settings.

---

## 12. Reference Documents

Each skill's `references/` directory is part of the agent's prompt
context. They are loaded in the order specified in `SKILL.md`.

Common to all three:
- [`fhe_optimization_principles.md`](.codex/skills/fhe-optimizer/references/fhe_optimization_principles.md) — cost structure, three drivers, multi-candidate search, ranking rules.
- [`metrics.md`](.codex/skills/fhe-optimizer/references/metrics.md) — formal metric definitions + SEAL weight table.
- [`veclang_spec.md`](.codex/skills/fhe-optimizer/references/veclang_spec.md) — full grammar, valid/invalid examples, fused-rotation semantics, verification policy.
- [`mcp_workflow.md`](.codex/skills/fhe-optimizer/references/mcp_workflow.md) — single-tool MCP policy + calibration + measurement protocol.

`fhe-data-layout-optimizer` adds:
- [`packing_foundations.md`](.codex/skills/fhe-data-layout-optimizer/references/packing_foundations.md) (33 KB) — four layout dimensions, slot-validity states, layout-problem checks, full strategy catalogue (L1, L2, ...).
- [`data_layout.md`](.codex/skills/fhe-data-layout-optimizer/references/data_layout.md) — why layout dominates FHE perf, batch vs within-inference modes, layout-quality diagnostics.
- [`slot_assignment.md`](.codex/skills/fhe-data-layout-optimizer/references/slot_assignment.md) — five strategy types, candidate-generation procedure, anti-patterns.
- [`verification_contracts.md`](.codex/skills/fhe-data-layout-optimizer/references/verification_contracts.md) — mandatory contract order (strict first), safety rules, prefix-projection example.

---

## 13. Design Principles

1. **Tools are passive.** They never optimize, never auto-rewrite, never silently fall back. The LLM owns search and trade-off resolution.
2. **Fail safely, surface verdicts honestly.** Random → symbolic → SMT with corroboration. Single-backend `proved` is downgraded on conflict. `inconclusive` is never proof.
3. **Real measurement over heuristics.** A SEAL-calibrated proxy guides search, but final candidates are run end-to-end (codegen + cmake + HE binary) when feasible.
4. **Reproducible artifacts.** Every verification can persist a manifest + SMT2 + symbolic certificate + counterexample, and `replay_proof` independently re-derives the verdict.
5. **Crash-resistant runners.** The in-process runners never raise on subprocess failure; the hardened runner uses process-group termination, output capping, and cooperative cancellation.
6. **One source of truth per skill.** All three share ~80 % of the toolbox; only the real-execution backend (and, for the data-layout skill, the metrics weights and reference docs) varies.

---

## 14. Output Examples

Saved final outputs at the directory root illustrate the schema:

- [`box_blur_32_result.json`](box_blur_32_result.json), [`gx_kernel_32_result.json`](gx_kernel_32_result.json), [`gy_kernel_32_result.json`](gy_kernel_32_result.json), [`matrix_mul_16_result.json`](matrix_mul_16_result.json), [`matrix_mul_16_result_verified.json`](matrix_mul_16_result_verified.json), [`roberts_cross_16_result.json`](roberts_cross_16_result.json), [`roberts_cross_32_result.json`](roberts_cross_32_result.json).
- Plain-text companions: [`box_blur_32_optimized_expression.txt`](box_blur_32_optimized_expression.txt), [`roberts_cross_32_optimized_expression.txt`](roberts_cross_32_optimized_expression.txt).

Per-tool-call traces are appended to [`results/agentic_tool_trace.jsonl`](results/agentic_tool_trace.jsonl).
