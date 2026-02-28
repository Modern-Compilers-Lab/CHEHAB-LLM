# Hybrid Search + LLM Solution for FHE Optimization

## Goal

Design a practical optimizer that combines:

1. Structured search over expression rewrites.
2. LLM-guided candidate generation.
3. Strict semantic safety checks.
4. Runtime-aware objective optimization for FHE.

The target use case is VecLang/CHEHAB-style expression optimization where we care about:

- `execution_time_ms` (primary),
- `remaining_noise_budget` (hard/soft constraint),
- strict semantic correctness under rewrites.

---

## Why a Hybrid Approach

Two recent approaches suggest complementary strengths:

- **CogMCTS**: strong tree-structured exploration, preserves lineage/history, balances exploration/exploitation with UCT.
- **AdaEvolve**: strong adaptive control under non-stationary search dynamics (local intensity adaptation, global routing, stagnation-triggered strategy shifts).

For FHE optimization, pure beam/MCTS is often too rigid, while pure population evolution can lose rewrite structure and proof traceability.  
A combined method gives:

- **traceable transformations** (important for debugging/proofs),
- **adaptive exploration pressure** (important when the search stalls),
- **robustness across benchmarks** with limited manual tuning.

---

## Proposed System: Adaptive Multi-Island Tree Search

### High-Level Architecture

Each benchmark run is modeled as:

1. **State space**: canonicalized VecLang expressions (tree nodes).
2. **Actions**: LLM-generated rewrites (one-step or short-step candidates).
3. **Safety gate**: parser/type checks + equivalence verifier (`verify.py` / SMT fallback).
4. **Evaluator**:
   - repeated HE execution (`chehab.run_veclang_expression_repeated`) for ranking,
   - optional symbolic metrics only for diagnostics/analysis (not objective ranking).
5. **Controller**:
   - local exploration/exploitation adaptation per island,
   - global compute routing across islands,
   - meta-guidance generation on global stagnation.

---

## Search Representation

### Node

Each node stores:

- canonical expression hash key,
- expression text,
- depth and parent/action metadata,
- optional symbolic diagnostics (multiplicative depth, op counts),
- measured execution metrics (median runtime/noise when available),
- verification status.

### LLM-Native Operator Family (Mutation + Crossover)

Use CogMCTS action semantics and AdaEvolve prompt control to define operators that are fully LLM-driven.

#### Mutation Operators (single-parent, LLM-generated)

1. **`m1_structural_mutation` (CogMCTS `m1`)**
   - Input: one parent expression, runtime/noise history, failed-rewrite notes.
   - LLM task: produce a structurally different but equivalent expression.
   - Required style: mechanism-level changes (factor/reassociate/distribute/rotation-placement changes), not only constant cleanup.
   - Acceptance: strict equivalence proof + real runtime/noise evaluation.

2. **`m2_parametric_mutation` (CogMCTS `m2`)**
   - Input: one parent expression + operator-level sensitivity hints from recent runs.
   - LLM task: keep main structure but alter formula arrangement/parameterized subforms to reduce runtime or protect noise.
   - Required style: local formula tuning, depth balancing, operation ordering changes.
   - Acceptance: strict equivalence proof + real runtime/noise evaluation.

Paper grounding:

- Mirrors CogMCTS local mutation path where `m1` changes structure and `m2` performs parameter/strategy fine-tuning.
- Uses AdaEvolve mode-aware prompting so the same mutation operator behaves differently in exploration vs exploitation.

#### Crossover Operators (multi-parent, LLM-generated synthesis)

1. **`em1_contrastive_crossover` (CogMCTS `em1`)**
   - Parent source: top local candidates in current island/tree region (paired or small batch).
   - Input bundle to LLM: each parent expression + each parent's runtime/noise + contrastive notes (what worked / what failed).
   - LLM task: synthesize one child that keeps strong motifs from multiple parents and removes weak motifs.
   - Role: local recombination guided by measured outcomes.

2. **`em2_elite_guided_crossover` (CogMCTS `em2`)**
   - Parent source: current candidate + global elite candidate(s) + global memory.
   - Input bundle: best-known expression, best runtime/noise, positive memory `K+`, negative memory `K-`.
   - LLM task: generate a child that transfers elite global patterns into the local branch.
   - Role: long-range recombination that prevents local trap behavior.

Paper grounding:

- Mirrors CogMCTS dual crossover path:
  - `em1`: local contrastive recombination from a cognitive candidate set.
  - `em2`: global-best-guided recombination with accumulated knowledge.
- Uses AdaEvolve context construction (`parent + inspirations + optional tactic`) for richer crossover prompts.

#### Why this uses LLM power fully

The operator is not a fixed AST rewrite primitive.  
The LLM receives:

- semantic context (multiple parent expressions),
- measured outcomes (runtime/noise only),
- search memory (`K+` and `K-`),
- strategy mode (explore / exploit / tactic-injected),

and returns a synthesized child expression that may require nontrivial multi-step algebraic reasoning that manual rule templates do not capture.

#### Mode-Aware Prompting (AdaEvolve)

Each operator runs under one of three prompt modes:

1. **Exploration mode**
   - Parent selection: diversity-biased sampling.
   - Prompt instruction: generate orthogonal strategy variants.
   - Used when island improvement signal is low.

2. **Exploitation mode**
   - Parent selection: top-fitness/top-runtime candidates.
   - Prompt instruction: refine known strong structures.
   - Used when island improvement signal is high.

3. **Tactic-injected mode**
   - Trigger: global stagnation.
   - Prompt adds explicit breakthrough tactic text.
   - LLM must implement the tactic, not just mention it.

#### Operator I/O Contract (recommended)

For each operator call, pass this payload to the LLM context builder:

- `operator_type`: one of `m1_structural_mutation`, `m2_parametric_mutation`, `em1_contrastive_crossover`, `em2_elite_guided_crossover`.
- `parent_expressions`: one or more canonical expressions.
- `parent_metrics`: measured `execution_time_ms` and `remaining_noise_budget` for each parent.
- `positive_memory`: successful motifs from prior iterations.
- `negative_memory`: motifs correlated with regressions.
- `mode`: `explore | exploit | tactic`.
- `tactic`: optional tactic string during stagnation.

LLM output contract:

- one candidate expression only,
- short machine-readable self-report:
  - which parent motifs were kept/removed,
  - why the child should improve runtime/noise.

Then always run:

1. parse/type validation,
2. strict equivalence verification,
3. repeated real execution for runtime/noise.

#### Two-Pass LLM Execution per Operator (recommended)

To exploit LLM reasoning capacity fully while keeping one-candidate output:

1. **Draft pass**
   - Ask LLM to produce `K` internally diverse candidate sketches (not returned to pipeline).
2. **Self-critique pass**
   - Ask LLM to critique each sketch against:
     - expected runtime effect,
     - expected noise impact,
     - risk of equivalence failure.
3. **Finalize pass**
   - Return exactly one final expression and its motif-level justification.

This approximates CogMCTS cognitive feedback and AdaEvolve reflection behavior within each operator call, without changing the external search API.

---

## Safety and Correctness Layer

Every accepted candidate must pass:

1. Parse + DSL validation.
2. Equivalence check using contracts:
   - default strict contract,
   - lane/broadcast contracts only when benchmark semantics justify it.
3. If verification is `disproved` or `invalid`: reject.
4. If `inconclusive`: keep only as low-confidence branch, never auto-finalize without stronger validation.

This keeps optimization aggressive while preserving semantic guarantees.

---

## Objective and Ranking

### Hard Constraints

- Equivalence must be proved (or explicitly policy-allowed under uncertainty).
- If noise floor configured: candidate noise must satisfy floor for final selection.

### Primary Objective

Use repeated real execution only:

- `t(expr) = median execution_time_ms`
- `n(expr) = median remaining_noise_budget`

No symbolic/proxy approximation is used in ranking.

### Selection Rule (Execution-Only)

Two equivalent policies are recommended:

1. **Hard-noise policy (preferred)**
   - Feasible set: `n(expr) >= N_min`
   - Select `argmin t(expr)` over feasible candidates
   - Tie-break: higher `n(expr)`

2. **Soft-penalty policy**
   - Minimize `J(expr) = t(expr) + lambda * max(0, N_min - n(expr))^2`
   - Choose large `lambda` so noise violations are strongly penalized.

---

## Adaptive Control (AdaEvolve-Inspired)

### Level 1: Local Adaptation (Per Island)

For island `k`, track improvement magnitude:

- `delta_t^k = max((f'_t - f*_k) / |f*_k|, 0)` for maximization score formulation.

Maintain accumulated signal:

- `G_t^k = rho * G_{t-1}^k + (1-rho) * (delta_t^k)^2`.

Set exploration intensity:

- `I_t^k = I_min + (I_max - I_min) / sqrt(1 + G_t^k + eps)`.

Interpretation:

- High `G_t^k` => productive region => exploit more.
- Low `G_t^k` => stagnation => explore more.

### Level 2: Global Adaptation (Across Islands)

Treat each island as an arm in UCB routing:

- reward emphasizes globally meaningful improvements (not only local relative gains),
- use decayed reward/visit statistics to avoid early-winner lock-in,
- periodically migrate top candidates between islands.

### Level 3: Meta-Guidance on Stagnation

If all islands stagnate:

1. invoke a separate LLM reflection prompt,
2. infer why current rewrites fail,
3. inject new tactic directives into candidate-generation prompts.

Examples of tactic directives:

- “prioritize rotation-count reduction even if op count rises slightly”,
- “search for multiplicative depth collapse first, then refactor additions”,
- “enforce layout-normalized forms before optimizing arithmetic”.

---

## Prompting Strategy

Use prompt modes controlled by local island intensity:

1. **Exploration prompt**
   - asks for diverse structural alternatives,
   - encourages non-local rewrite hypotheses.
2. **Exploitation prompt**
   - asks for conservative refinements of best known candidate,
   - focuses on runtime and noise improvements with minimal risk.
3. **Meta-guided prompt**
   - includes tactic text from stagnation analysis,
   - constrains output to strategy family until progress resumes.

All prompt modes keep:

- strict JSON output contract,
- fixed execution context (`vector_width`, `input_slot_count`, input policy),
- explicit requirement to run repeated evaluation for before/after.

---

## Implementation Plan (Mapped to Current Repository)

Current base: `scripts/run_codex_fhe_beam_benchmarks.py` already has beam search + checkpointing + final verification.  
Recommended rollout:

### Phase 1 (Low Risk, High Impact)

1. Add per-frontier (or per-cluster) adaptive exploration intensity.
2. Add explicit exploration/exploitation prompt templates.
3. Add stagnation detector (`N` rounds without score gain).
4. Switch candidate score to runtime-first with stable noise handling.

### Phase 2 (Core Hybrid Upgrade)

1. Introduce multi-island state (separate frontiers/archives).
2. Add UCB island selection and periodic migration.
3. Add dynamic island spawning when global stagnation persists.

### Phase 3 (Meta-Guidance Layer)

1. Add reflective meta-LLM call that proposes tactics.
2. Inject tactic text into generation prompts.
3. Track tactic success and rotate tactics on failure.

### Phase 4 (Experiment Rigor)

1. Fixed evaluation budget per benchmark.
2. Repeat-run median reporting for finalists.
3. Ablations:
   - no adaptivity,
   - no islands,
   - no meta-guidance,
   - full hybrid.

---

## Suggested Default Hyperparameters

Safe starting values:

- islands `K0 = 2`,
- beam width per island `3-4`,
- expansions per selected node `2-4`,
- `rho = 0.9`,
- `I_min = 0.1`, `I_max = 0.7`,
- stagnation window `W = 2-3 rounds`,
- migration interval `M = 5-10 iterations`,
- repeated execution runs `5` (median used for ranking),
- strict final equivalence verification enabled.

---

## Failure Modes and Mitigations

1. **Runtime noise causes misranking**
   - use repeated runs + median + small improvement margin.
2. **Prompt mode collapse (all exploit or all explore)**
   - enforce min/max exploration quotas per round.
3. **Equivalent-expression dedup misses near-duplicates**
   - canonical hash + optional normalized algebra signature.
4. **Overfitting to one benchmark’s layout**
   - keep island diversity and migration frequency bounded.
5. **Inconclusive verifier outcomes**
   - never finalize inconclusive candidates without fallback proved candidate.

---

## What “Done” Looks Like

A successful hybrid system should:

1. Improve median runtime vs current beam baseline on a representative benchmark set.
2. Maintain or improve remaining noise budget under configured floor.
3. Preserve strict semantic correctness in finalized outputs.
4. Show better robustness under limited evaluation budget.

---

## Practical First Step

Start with **Phase 1** only inside the existing beam runner:

- adaptive exploration intensity,
- dual prompt modes,
- stagnation-aware mode switching,
- unchanged safety/equivalence core.

This gives immediate gains with minimal architecture risk, then scale to full multi-island control.
