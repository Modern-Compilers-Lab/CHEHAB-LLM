# FHE-EVOLVE v2 approach review

This review summarizes the current FHE-EVOLVE v2 scoring and selection
approach, identifies concrete issues and inconsistencies, and proposes focused
fixes. It prioritizes correctness and robustness without adding unnecessary
complexity.

## Executive summary

The current approach has a strong foundation: a structural FHE proxy, runtime
signal, and MOQD archive logic. The main weakness is consistency across
subsystems. Different parts of the system do not always compute or consume
fitness in the same way, which can cause ranking drift and unstable search
pressure.

The highest-priority fixes are:

1. Unify score computation and runtime preprocessing in one shared scorer.
2. Ensure failed evaluations never enter the "correct" evolutionary pool.
3. Remove scalar fallback paths that average unrelated metrics.

## What is working well

The current design contains several solid decisions that should be preserved.

- The score is bounded and interpretable.
- Structural cost and multiplicative depth are explicit.
- Runtime variance is modeled through CV damping.
- MOQD objectives (`raw_mul_depth`, `raw_weighted_cost`) are explicit and
  suitable for Pareto archive updates.

## Issues, fixes, and why each fix works

Each item below includes the issue, a focused fix, and why that fix is
effective.

### 1) Runtime scoring mismatch between evaluator and reflection

The evaluator and the reflection module use different runtime formulas and
different missing-runtime behavior. Reflection can validate updates against one
score surface, while live evolution uses another surface.

**Fix**

Create one shared scoring module, for example
`fhe_evolve/scoring/combined_score.py`, and make all call sites import the same
functions:

- `compute_structural_component(...)`
- `compute_runtime_component(...)`
- `compute_combined_score(...)`
- `compute_runtime_stats(...)` (robust aggregation + CV)

**Why this works**

This restores idempotence and comparability. The same metrics produce the same
score in evaluator, reflection, ranking, and stopping logic. It removes
context-dependent ordering flips.

### 2) Runtime input mismatch (robust time vs mean time)

Live scoring uses robust runtime statistics, while reflection recomputation uses
plain `execution_time_ms`. Even with one formula, different inputs produce
different rankings.

**Fix**

Standardize the runtime input to `robust_execution_time_ms` everywhere and
compute it once from repeated runs with the same method. Keep `execution_time_ms`
as a diagnostic field only.

**Why this works**

This aligns ranking inputs across subsystems and reduces noise sensitivity.
Reflection validation then evaluates the same runtime signal used in evolution.

### 3) Failed evaluations can be treated as correct programs

Some evaluator failure paths return error-only metrics without `correctness`.
Database admission currently treats missing `correctness` as correct, so failed
programs can enter islands and parent selection.

**Fix**

Make failure semantics explicit and strict:

- Every failure path must return `correctness: 0.0`.
- Database gating must require `correctness >= 1.0` for evolutionary
  participation.
- Keep failed programs as diagnostic-only records.

**Why this works**

This prevents lineage contamination from invalid programs while preserving
useful failure context for prompts and analysis.

### 4) Scalar selection pressure conflicts with MOQD objectives

Archive update is Pareto-based on objectives, but many sampling and ranking
paths still use scalar `combined_score`. This can pull optimization away from
the objective front.

**Fix**

Choose one policy and apply it consistently:

- If MOQD is primary: use objective-aware parent sampling from per-cell fronts.
- If scalar is primary: treat MOQD as descriptor-only and simplify policy.

For the current design, use MOQD-first sampling by default.

**Why this works**

The search pressure matches the archive acceptance rule, so evolution and
archive management optimize the same target.

### 5) Fallback fitness averaging mixes incompatible metric directions

When `combined_score` is missing, fallback logic averages all numeric metrics.
This mixes lower-is-better and higher-is-better fields and can invert quality
signals.

**Fix**

Replace numeric averaging with explicit fallback order:

1. `combined_score` if present.
2. objective-derived scalar only from declared objectives (with sign handling).
3. hard fail for selection if neither exists.

**Why this works**

It prevents accidental score corruption from unrelated diagnostics and preserves
optimization directionality.

### 6) LLM feedback blending uses incompatible scale assumptions

When enabled, evaluator blending logic treats `combined_score` as accuracy-like
while the evaluator score is in a different scale regime. This can distort
fitness.

**Fix**

Do not write LLM feedback directly into `combined_score`. Keep it as a separate
metric (`llm_quality_score`). If fusion is required, normalize both components
to the same domain and calibrate weights explicitly.

**Why this works**

It isolates subjective quality signals from core fitness and avoids scale-driven
ranking artifacts.

### 7) Reflection prompt uses an outdated score formula

The mutation reflection prompt describes an old structural-only formula and does
not reflect the runtime blend now used in scoring.

**Fix**

Update reflection prompt text to the exact current formula and field names, then
source this text from the shared scoring module or shared prompt constants.

**Why this works**

The model receives accurate optimization guidance and stops optimizing toward an
obsolete objective.

### 8) Early-stopping event mode uses float equality

Event-based stopping currently compares floats using exact equality, which is
brittle and often unreachable in practice.

**Fix**

Use inequality with tolerance:

- maximize metric: `current_score >= threshold - eps`
- minimize metric: `current_score <= threshold + eps`

with a small `eps` (for example, `1e-6`).

**Why this works**

It makes stopping behavior deterministic under floating-point arithmetic and
avoids dead conditions.

### 9) Reflection reference baseline may be invalid

Fitness reflection uses global best metrics as reference without validating that
required fields are present and valid.

**Fix**

Validate reference completeness before reflection:

- require `raw_weighted_cost`, `raw_mul_depth`, runtime baseline field
- require finite numeric values
- skip reflection when invalid and log a structured reason

**Why this works**

It avoids validating weight proposals against broken baselines and improves
trust in accepted proposals.

### 10) Cost-attribution feedback can misdiagnose bottlenecks

Some explanatory feedback estimates multiplication cost from `total_ops` rather
than true multiplication counts, which can produce incorrect guidance.

**Fix**

Compute cost attribution from `operation_counts` with exact per-op weights.
Fallback to "unknown attribution" if operation counts are missing.

**Why this works**

Feedback and hints become consistent with the score model, improving mutation
quality and reducing misleading suggestions.

## Potential future risks

These are likely failure modes if current inconsistencies persist.

- **Ranking drift:** the same candidate is ranked differently by different
  modules.
- **Selection instability:** parent sampling chases one signal while archive
  admission enforces another.
- **False confidence in reflection:** accepted weight proposals do not improve
  live evolution.
- **Prompt misguidance:** models optimize toward stale or mis-specified
  objectives.

## Minimal implementation plan

This plan fixes the highest-impact problems with minimal architectural change.

1. Add shared scoring module and route evaluator + reflection through it.
2. Enforce strict failure semantics (`correctness: 0.0` on all failures).
3. Remove average-based fallback for evolutionary selection paths.
4. Align sampling policy with MOQD objectives.
5. Update reflection prompt formula and early-stopping comparisons.

## Final conclusion

FHE-EVOLVE v2 is close to a robust design, but robustness is currently
conditional because score computation and consumption are not fully unified. The
proposed fixes are targeted and low-complexity. They work because they enforce a
single consistent objective surface, deterministic admission rules, and
directionally correct selection pressure across the entire loop.
