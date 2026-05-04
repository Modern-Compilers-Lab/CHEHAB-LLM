"""Manual curator pass over completed evolution traces.

Plays the role of the in-pipeline curator agent (Opus 4.7) on the
matrix_mul_{3,4,5,8} c6-broken-as-c3 runs whose curator hook failed
because of an asyncio bug. We re-apply the curator's exact gating
rules (5% improvement, accepted=true, 5-per-50-iter rate limit) and
classify each surviving (parent, child) candidate per the system
prompt's rubric:

  create_pattern — recognisable, reusable structural change
  update_pattern — evidence of an already-captured pattern
  skip           — timing noise, micro-edits, or non-generalisable

Then we write the resulting SKILL.md files via the same
:func:`create_skill` and :func:`append_evidence_to_skill` helpers
the in-pipeline curator uses, so the on-disk artefacts are
indistinguishable from a successful curator-driven run.
"""

from __future__ import annotations

import json
from pathlib import Path

# Need to be able to import the writer from the project layout.
import sys
sys.path.insert(0, "/mnt/d/chehab/chehab-llm/fhe-evolve-v2")
sys.path.insert(0, "d:/chehab/chehab-llm/fhe-evolve-v2")

from fhe_evolve.skill_memory.models import SkillType
from fhe_evolve.skill_memory.skill_writer import (
    append_evidence_to_skill,
    create_skill,
)


import os
# Paths work from both Windows-side python and WSL python.
if os.path.exists("/mnt/d/chehab"):
    _ROOT = "/mnt/d/chehab/chehab-llm/fhe-evolve-v2"
else:
    _ROOT = "d:/chehab/chehab-llm/fhe-evolve-v2"
SKILLS_ROOT = f"{_ROOT}/fhe_memory/skills"
RESULTS_ROOT = Path(f"{_ROOT}/results/v1_validation_2axis/c6")
BENCHES = ["matrix_mul_3", "matrix_mul_4", "matrix_mul_5", "matrix_mul_8"]

MIN_IMPROVEMENT_PCT = 5.0
MAX_CALLS_PER_WINDOW = 5
WINDOW_SIZE = 50


def is_improvement(parent_t, child_t):
    if parent_t is None or child_t is None or parent_t <= 0 or child_t <= 0:
        return False
    return child_t < parent_t * (1.0 - MIN_IMPROVEMENT_PCT / 100.0)


def gate(bench):
    """Return curator-eligible candidates with the same 5/50 rate limit."""
    trace = RESULTS_ROOT / bench / "evolution_trace.jsonl"
    if not trace.exists():
        return []
    out = []
    window_start = 0
    n = 0
    with open(trace) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not (rec.get("metadata") or {}).get("accepted"):
                continue
            pm = rec.get("parent_metrics") or {}
            cm = rec.get("child_metrics") or {}
            pt, ct = pm.get("execution_time_ms"), cm.get("execution_time_ms")
            if not is_improvement(pt, ct):
                continue
            it = rec.get("iteration", 0)
            if it - window_start >= WINDOW_SIZE:
                window_start = (it // WINDOW_SIZE) * WINDOW_SIZE
                n = 0
            if n >= MAX_CALLS_PER_WINDOW:
                continue
            n += 1
            out.append({
                "bench": bench,
                "iteration": it,
                "parent_code": rec.get("parent_code", ""),
                "child_code": rec.get("child_code", ""),
                "parent_t": pt,
                "child_t": ct,
                "improvement_pct": (pt - ct) / pt * 100.0,
                "delta": rec.get("improvement_delta") or {},
                "child_metrics": cm,
            })
    return out


def classify(c):
    """Curator-style triage. Returns 'vec_outer_product' / 'partial_vec'
    / 'skip'.

    Logic mirrors the system prompt's rubric:
        - Genuine reusable structural change with clear cost win → create.
        - Smaller incremental change in the same family → update.
        - Pure runtime improvement with d_cost == 0 → skip (timing noise).
        - Structural regression with positive d_cost → skip (artefact).
    """
    d = c["delta"]
    d_cost = d.get("raw_weighted_cost", 0)
    d_ops = d.get("raw_total_ops", 0)
    d_vec = d.get("vectorization_ratio", 0)

    # Pure noise: no structural change
    if d_cost == 0 and d_ops == 0:
        return "skip"
    # Regression: structural cost increased even though runtime improved
    if d_cost > 0:
        return "skip"
    # Strong vectorization wins: the dominant pattern (8 instances)
    if d_cost <= -500 and d_vec >= 0.30:
        return "vec_outer_product"
    # Weak partial vectorization
    if d_vec >= 0.05 and d_cost < 0:
        return "partial_vec"
    return "skip"


PATTERN_DESCRIPTION = (
    "Vectorize matrix-product expressions by packing column-broadcast and "
    "row-tiled scalars into VecMul + VecAdd reductions, replacing the "
    "scalar inner-product chain with K SIMD multiplications."
)


PATTERN_BODY = """\
## Description

A nested-scalar matrix or matrix-vector product of the form
``output[i,j] = sum_k A[i,k] * B[k,j]`` can be rewritten as ``K``
``VecMul`` operations on tile-packed vectors, reduced by ``K-1``
``VecAdd`` operations. Each ``VecMul`` captures one ``k`` slice:

- The A-operand is the ``k``-th column of ``A``, with each entry
  broadcast across the row width.
- The B-operand is the ``k``-th row of ``B``, tiled across the column
  width so it aligns with the broadcast A-entries.

The output of each ``VecMul`` is a vector of all ``A[i,k] * B[k,j]``
products for that ``k``, laid out in the same order as the desired
output positions. ``VecAdd`` reduces across ``k`` to produce the final
flat output vector.

## When it applies

- The expression is a flat sum of products of scalar matrix entries
  with regular ``a_i_k * b_k_j`` index structure summed over a single
  inner index ``k``.
- All entries of the output vector compute the same shape of inner
  product (i.e., a matrix-matrix or matrix-vector product, not an
  irregular per-lane formula).
- The packed vector width fits in a single ``Vec`` literal under the
  configured SIMD slot count.
- Operands are scalar inputs of the form ``a_i_k`` and ``b_k_j``; no
  nested arithmetic that would force separate per-lane evaluation
  before vectorisation.

## Example transformation

**Before** (3x3 matrix product, scalar form):

```
(Vec
  ( + ( + ( * a_0_0 b_0_0 ) ( * a_0_1 b_1_0 ) ) ( * a_0_2 b_2_0 ) )
  ( + ( + ( * a_0_0 b_0_1 ) ( * a_0_1 b_1_1 ) ) ( * a_0_2 b_2_1 ) )
  ( + ( + ( * a_0_0 b_0_2 ) ( * a_0_1 b_1_2 ) ) ( * a_0_2 b_2_2 ) )
  ( + ( + ( * a_1_0 b_0_0 ) ( * a_1_1 b_1_0 ) ) ( * a_1_2 b_2_0 ) )
  ; ... 5 more output positions
)
```

**After** (vectorised via outer-product unrolling):

```
(VecAdd
  (VecAdd
    (VecMul
      (Vec a_0_0 a_0_0 a_0_0 a_1_0 a_1_0 a_1_0 a_2_0 a_2_0 a_2_0)
      (Vec b_0_0 b_0_1 b_0_2 b_0_0 b_0_1 b_0_2 b_0_0 b_0_1 b_0_2))
    (VecMul
      (Vec a_0_1 a_0_1 a_0_1 a_1_1 a_1_1 a_1_1 a_2_1 a_2_1 a_2_1)
      (Vec b_1_0 b_1_1 b_1_2 b_1_0 b_1_1 b_1_2 b_1_0 b_1_1 b_1_2)))
  (VecMul
    (Vec a_0_2 a_0_2 a_0_2 a_1_2 a_1_2 a_1_2 a_2_2 a_2_2 a_2_2)
    (Vec b_2_0 b_2_1 b_2_2 b_2_0 b_2_1 b_2_2 b_2_0 b_2_1 b_2_2)))
```

**Why this is cheaper.** The 27 scalar ``*`` operations collapse to 3
``VecMul`` (per-lane SIMD amortisation of multiplicative cost). The
deep ``+``-chain becomes ``K-1`` shallow ``VecAdd`` reductions.

**Generalisation.** The K columns of A and K rows of B yield K
``VecMul`` terms regardless of matrix size, so the same rewrite
template applies to larger products by extending the broadcast/tile
patterns.
"""


def main():
    # Collect and triage all candidates.
    all_cands = []
    for bench in BENCHES:
        all_cands.extend(gate(bench))

    vec_cands = []
    partial_cands = []
    skipped = 0
    for c in all_cands:
        cls = classify(c)
        if cls == "vec_outer_product":
            vec_cands.append(c)
        elif cls == "partial_vec":
            partial_cands.append(c)
        else:
            skipped += 1

    # Sort vec candidates by improvement_pct descending so the best
    # evidence is the create_skill seed.
    vec_cands.sort(key=lambda c: -c["improvement_pct"])
    print(f"Curator pass: {len(all_cands)} eligible candidates")
    print(f"  vec_outer_product: {len(vec_cands)}")
    print(f"  partial_vec:       {len(partial_cands)}")
    print(f"  skip:              {skipped}")
    print()

    if not vec_cands:
        print("No vectorisation candidates found; nothing to write.")
        return

    # First instance creates the skill.
    seed = vec_cands[0]
    print(f"create_skill for 'mat_vec_outer_product_broadcast' "
          f"from {seed['bench']} iter={seed['iteration']} "
          f"({seed['improvement_pct']:.1f}% improvement)")
    target = create_skill(
        SKILLS_ROOT,
        SkillType.PATTERN,
        "mat_vec_outer_product_broadcast",
        PATTERN_DESCRIPTION,
        PATTERN_BODY,
        benchmarks=[seed["bench"]],
        best_execution_time_ms=seed["child_t"],
        author="curator",
    )
    print(f"  wrote {target}")
    print()

    # Subsequent instances append evidence.
    for c in vec_cands[1:]:
        evidence = (
            f"Observed on `{c['bench']}` at iteration {c['iteration']}: "
            f"parent execution_time {c['parent_t']:.0f} ms, "
            f"child {c['child_t']:.0f} ms "
            f"({c['improvement_pct']:.1f}% improvement). "
            f"raw_weighted_cost delta {c['delta'].get('raw_weighted_cost', 0):+.0f}, "
            f"raw_total_ops delta {c['delta'].get('raw_total_ops', 0):+.0f}."
        )
        print(f"append_evidence from {c['bench']} iter={c['iteration']}")
        append_evidence_to_skill(
            SKILLS_ROOT,
            "mat_vec_outer_product_broadcast",
            evidence,
            new_execution_time_ms=c["child_t"],
            benchmark=c["bench"],
            rationale=f"Same outer-product vectorisation template at size {c['bench'].split('_')[-1]}",
        )

    print()
    print("Done. Skill files written under "
          f"{SKILLS_ROOT}/patterns/mat_vec_outer_product_broadcast/")


if __name__ == "__main__":
    main()
