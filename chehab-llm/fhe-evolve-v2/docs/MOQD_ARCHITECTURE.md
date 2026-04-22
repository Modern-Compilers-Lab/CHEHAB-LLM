# MOQD Architecture: Multi-Objective Quality-Diversity for FHE-Evolve

## Overview

This document describes the MOQD (Multi-Objective Quality-Diversity) architecture
introduced into FHE-Evolve.  It replaces the scalar lexicographic ranking with
Pareto-based cell management, corrects the FHE cost model, and separates
structural descriptors from optimization objectives.

Reference papers:
- Pierrot et al., "Multi-Objective Quality Diversity Optimization", GECCO 2022 (MOME)
- Janmohamed et al., "MOME-PGX", GECCO 2023 (crowding distance eviction)
- Zhao & Nikolaidis, "MO-CMA-MAE", GECCO 2025 (hypervolume thresholds)

---

## 1. Problem: Why the Old Architecture Was Wrong

### 1.1 Total Order Kills Diversity

The old system used a single scalar `combined_score` to rank all solutions:

```
score = 100 / (1 + cost_ratio + 0.3 * mul_depth_penalty)
```

This creates a **total order** — every solution gets exactly one rank.  A solution
with slightly worse `mul_depth` but dramatically better `weighted_cost` gets
buried, even if it is practically superior for certain deployment contexts.

### 1.2 Descriptor-Objective Entanglement

The old `feature_dimensions` were `[raw_weighted_cost, raw_total_ops,
raw_expression_depth, raw_mul_depth]` — all things we want to minimise.
Behaviour descriptors should describe *what kind of solution* something is,
not *how good* it is.  When descriptors correlate with objectives, the archive
concentrates in the "good corner" and wastes cells on poor solutions that
never get selected as parents.

### 1.3 Wrong Cost Weights

The old `OP_WEIGHTS` had five fundamental errors (detailed in Section 4).

---

## 2. The MOQD Solution

### 2.1 Objectives (Pareto-compared within each cell)

**What we minimise.** Two objectives, chosen because they capture the two
dominant FHE cost drivers and exhibit genuine trade-offs:

| Objective | Metric key | Why |
|-----------|-----------|-----|
| Multiplicative depth | `raw_mul_depth` | Determines encryption parameter sizes; the single strongest predictor of latency |
| Weighted execution cost | `raw_weighted_cost` | Proxy for actual FHE execution time with type-aware operation weights |

**Why only 2:** With 2 objectives the Pareto front is a curve (small, strong
selection pressure). With 3+ it becomes a surface — almost everything is
non-dominated, selection pressure collapses.

### 2.2 Descriptors (define archive cells)

**Structural properties** that describe the *kind* of solution, not its quality.
They partition the archive so that fundamentally different strategies coexist:

| Descriptor | Metric key | Range | What it captures |
|-----------|-----------|-------|------------------|
| Vectorization ratio | `vectorization_ratio` | [0, 1] | scalar vs SIMD strategy |
| Rotation share | `rotation_share` | [0, 1] | data movement intensity |

These create four meaningful quadrants:

```
                      rotation_share
                  low              high
              +----------------+----------------+
  vec_ratio   | Pure scalar    | Scalar with    |
  low         | (no SIMD)      | explicit moves |
              +----------------+----------------+
  vec_ratio   | SIMD aligned   | SIMD with      |
  high        | (ideal)        | heavy shuffles |
              +----------------+----------------+
```

### 2.3 Per-Cell Pareto Fronts

Each archive cell stores up to `pareto_front_max_size` (default 15)
non-dominated solutions.  The update rule (MOME-PGX style):

1. If candidate is dominated by any cell member -> reject.
2. Remove any cell members dominated by candidate.
3. Insert candidate.
4. If cell exceeds size limit -> evict the member with smallest
   NSGA-II crowding distance (most crowded region).

### 2.4 Quality Metrics

Instead of comparing single scalar scores:

- **MOQD-score** = sum of per-cell hypervolumes.  Rewards both filling more
  cells (coverage) and improving Pareto fronts within cells (quality).
- **Global hypervolume** = hypervolume of the union of all Pareto fronts.
  Measures overall optimisation quality.

### 2.5 Post-Hoc Filters (placeholder)

The `post_filters` config field is reserved for deployment-time selection
criteria such as `num_distinct_rotation_amounts <= K` or
`expression_depth <= D`.  Not implemented yet — to be decided.

---

## 3. File-by-File Changes

### 3.1 `fhe_evolve/veclang_tools/metrics.py`

**What changed:**
- Replaced flat `OP_WEIGHTS` dict with two dicts: `OP_WEIGHTS_CT_CT` and
  `OP_WEIGHTS_PT_CT` for ciphertext-ciphertext vs plaintext-ciphertext
  multiplication.
- `_weighted_cost()` now uses `_has_plaintext_operand()` to check whether a
  multiplication has a constant operand (Const or Vec-of-Consts), using the
  cheaper pt-ct weight when detected.
- Removed the rotation-amount surcharge (`node_cost += abs(value)`).
- Added `vectorization_ratio(expr)` and `rotation_share(expr)` descriptor
  functions.
- Old `OP_WEIGHTS` remains as an alias for `OP_WEIGHTS_CT_CT` for backward
  compatibility.

**Why:**
Five errors in the old weights (see Section 4).

### 3.2 `fhe_evolve/utils/moqd.py` (NEW)

**What it provides:**
- `pareto_dominates(a, b)` — minimisation-based Pareto dominance check.
- `is_non_dominated(candidate, front)` — check if candidate survives.
- `non_dominated_sort(points)` — extract non-dominated indices.
- `crowding_distance(objectives)` — NSGA-II crowding distance.
- `min_crowding_index(objectives)` — index of most crowded solution.
- `hypervolume_2d(front, ref)` — exact 2D hypervolume via sweep.
- `moqd_score(cell_fronts, ref)` — sum of per-cell hypervolumes.
- `global_hypervolume(cell_fronts, ref)` — hypervolume of union.
- `update_pareto_front(...)` — MOME-PGX cell update with crowding eviction.

**Why:**
These are the core MOQD building blocks needed by `database.py`.

### 3.3 `fhe_evolve/config.py`

**What changed:**
- Added `objectives` field (default: `["raw_mul_depth", "raw_weighted_cost"]`).
- Changed `feature_dimensions` default from old metrics-based list to
  `["vectorization_ratio", "rotation_share"]`.
- Added `pareto_front_max_size` (default 15).
- Added `hypervolume_ref` (default `[20.0, 100000.0]`).
- Added `post_filters` (empty dict, placeholder).

**Why:**
Separate what we optimise (objectives) from what we diversify on (descriptors).

### 3.4 `fhe_evolve/utils/metrics_utils.py`

**What changed:**
- Added `get_objective_vector(metrics, objectives)` — extracts the ordered
  list of objective values from a metrics dict for Pareto comparison.
- All existing functions (`get_fitness_score`, `safe_numeric_average`, etc.)
  remain unchanged for backward compatibility.

**Why:**
The database needs objective vectors for Pareto operations.

### 3.5 `fhe_evolve/database.py`

**What changed:**
- `island_feature_maps` type changed from `List[Dict[str, str]]` to
  `List[Dict[str, List[str]]]` — each cell stores a list of program IDs
  (the Pareto front) instead of a single winner.
- Added `island_cell_objectives` — parallel storage of objective vectors
  per cell for fast Pareto operations.
- MAP-Elites cell update in `add_with_status()` now uses
  `update_pareto_front()` instead of `_is_better()`.
- `_is_better()` kept as fallback for programs without objective vectors.
- `_enforce_population_limit()` updated to clean Pareto front lists.
- `save()` / `load()` updated to persist `island_cell_objectives` and
  handle legacy `Dict[str, str]` format migration.
- Added `get_moqd_score()`, `get_global_hypervolume()`, and
  `get_pareto_front_summary()` methods.

**Why:**
The core architectural change from scalar ranking to Pareto fronts.

### 3.6 `evaluate_veclang.py`

**What changed:**
- Imports `vectorization_ratio` and `rotation_share` from metrics.
- Both successful evaluation paths (SKIP_COMPILER and full) now emit
  `vectorization_ratio` and `rotation_share` in the metrics dict.

**Why:**
The evaluator must provide descriptor values for the database to compute
feature coordinates.

---

## 4. Cost Weight Corrections (The Five Errors)

### Error 1: Scalar vs Vector addition had 250:1 ratio

**Old:** `"+": 250, "VecAdd": 1`
**New:** `"+": 1, "VecAdd": 1`
**Why:** Both compile to `evaluator.add(ct, ct)` — the same SEAL polynomial
addition.  The 250:1 ratio was conflating per-ciphertext cost with amortised
per-element cost, creating artificial vectorisation bias.

### Error 2: Addition and multiplication had 1:1 ratio

**Old:** `"+": 250, "*": 250`
**New:** `"+": 1, "*": 200`
**Why:** In BFV (SEAL), multiplication + relinearisation costs 300-800x more
than addition.  The old weights treated removing one addition as equivalent
to removing one multiplication.

### Error 3: Rotation was massively undervalued

**Old:** `"<<": 50, "VecAddRot": 2`
**New:** `"<<": 150, "VecAddRot": 151`
**Why:** Rotation requires key switching, which is comparable in cost to
relinearisation (~0.7-0.8x multiplication).  Weight 2 for VecAddRot
was 75x too low.

### Error 4: Rotation amount surcharge was wrong

**Old:** `node_cost += abs(rotation_amount)`
**New:** Removed.
**Why:** In SEAL, rotating by 1 or by 1000 costs the same — one key-switching
operation.  The rotation amount only determines which Galois key is used.

### Error 5: No pt-ct vs ct-ct distinction

**Old:** `"*": 250` (same regardless of operands)
**New:** `"*": 200` (ct-ct) or `"*": 15` (pt-ct)
**Why:** `evaluator.multiply_plain()` (pt-ct) needs no relinearisation and is
10-15x cheaper than `evaluator.multiply()` (ct-ct).  The cost function now
checks whether a multiplication operand is a `Const` or `Vec` of `Const`.

### Corrected weight table

| Operation | Old weight | New weight (ct-ct) | New weight (pt-ct) |
|-----------|-----------|-------------------|-------------------|
| `+`, `-` | 250 | 1 | 1 |
| `VecAdd`, `VecMinus`, `VecNeg` | 1 | 1 | 1 |
| `*`, `VecMul` | 250/100 | 200 | 15 |
| `<<` | 50 | 150 | 150 |
| `VecAddRot`, `VecMinusRot` | 2 | 151 | 151 |
| `VecMulRot` | 120 | 350 | 165 |
| `Vec` | 0 | 0 | 0 |

---

## 5. Configuration Reference

```yaml
database:
  # Objectives: minimised, Pareto-compared within each cell
  objectives:
    - raw_mul_depth
    - raw_weighted_cost

  # Descriptors: structural properties defining archive cells
  feature_dimensions:
    - vectorization_ratio
    - rotation_share

  # Per-cell Pareto front size limit
  pareto_front_max_size: 15

  # Reference point for hypervolume computation (worse than any expected solution)
  hypervolume_ref: [20.0, 100000.0]

  # Number of bins per descriptor axis
  feature_bins: 10

  # Post-hoc deployment-time filters (empty for now)
  post_filters: {}
```

---

## 6. How to Use the MOQD Metrics

```python
db = ProgramDatabase(config.database)
# ... add programs ...

# Get MOQD quality metrics
summary = db.get_pareto_front_summary()
print(f"Occupied cells: {summary['occupied_cells']}")
print(f"Total Pareto solutions: {summary['total_pareto_solutions']}")
print(f"MOQD-score: {summary['moqd_score']:.2f}")
print(f"Global hypervolume: {summary['global_hypervolume']:.2f}")
```

---

## 7. Backward Compatibility

- `OP_WEIGHTS` remains as an alias for `OP_WEIGHTS_CT_CT`.
- `get_fitness_score()` still works (uses `combined_score` when available).
- `_is_better()` still works as fallback when objective vectors are unavailable.
- Legacy `island_feature_maps` format (`Dict[str, str]`) is automatically
  migrated to `Dict[str, List[str]]` on load.
- The `combined_score` is still computed and emitted by the evaluator; it
  serves as the scalar fallback for systems that haven't adopted MOQD.
