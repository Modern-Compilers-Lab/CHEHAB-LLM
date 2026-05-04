"""Offline benchmark describer for the matrix_mul training cells.

The in-pipeline describer was disabled by the asyncio bug during the
broken c6 training runs, so benchmarks/matrix_mul_{3,4,5,8}/SKILL.md
were never written. We're Opus 4.7 (same model class as the
describer); this script writes the same kind of structured benchmark
description the in-pipeline describer would have written, following
the exact prompt structure (## What this benchmark computes,
## Structural call-outs, ## Optimisation hints).

Reuses :func:`create_skill` so the output format and frontmatter are
indistinguishable from describer-generated files.
"""

from __future__ import annotations

import os
import sys

if os.path.exists("/mnt/d/chehab"):
    _ROOT = "/mnt/d/chehab/chehab-llm/fhe-evolve-v2"
else:
    _ROOT = "d:/chehab/chehab-llm/fhe-evolve-v2"
sys.path.insert(0, _ROOT)

from fhe_evolve.skill_memory.models import SkillType
from fhe_evolve.skill_memory.skill_writer import create_skill


SKILLS_ROOT = f"{_ROOT}/fhe_memory/skills"


# Each entry below mirrors the describer system prompt's required
# structure for the corresponding NxN matrix-mul size. The descriptions
# call out the same kinds of details the in-pipeline describer would
# (mathematical operation, dominant ops, depth, vectorisable patterns,
# optimisation hints).
DESCRIPTIONS = {
    "matrix_mul_3": """\
## What this benchmark computes

This benchmark computes a 3x3 matrix-matrix product `C = A · B` and
flattens the resulting 3x3 matrix into a single 9-lane output vector.
Each of the 9 output positions is an inner product of one row of `A`
with one column of `B`, i.e. a sum of 3 element-wise scalar products.

## Structural call-outs

- 9 independent dot-products of length 3, packed into one `Vec` of
  width 9.
- Dominant ops: 27 scalar multiplications and 18 additions; no
  non-linear ops.
- Arithmetic depth is shallow: multiplications all at depth 1,
  followed by left-leaning chains of depth 2 per output lane.
- Highly regular outer-product structure: row-`i` × column-`j` for
  every `(i,j)` in [0,3) x [0,3).
- All operands are scalar inputs — no nested arithmetic blocking
  vectorisation.

## Optimisation hints

- Pack the 3 columns of A as broadcast vectors and the 3 rows of B as
  tiled vectors, replacing the 27 scalar multiplications with 3
  `VecMul` operations followed by 2 `VecAdd` reductions
  (matrix-mul outer-product unrolling).
- Hoist the shared `a_i_k` entries that are reused across multiple
  output lanes to avoid re-packing.
- Re-balance the per-lane `+` chains into shallower trees if
  vectorisation is partial — left-leaning chains add unnecessary
  multiplicative depth concerns under FHE noise budgets.
""",
    "matrix_mul_4": """\
## What this benchmark computes

This benchmark computes a 4x4 matrix-matrix product `C = A · B` and
flattens the 4x4 result into a 16-lane output vector. Each of the 16
output positions is the inner product of one row of `A` with one
column of `B`, summed over an inner index of length 4.

## Structural call-outs

- 16 independent dot-products of length 4, packed into one `Vec` of
  width 16.
- Dominant ops: 64 scalar multiplications and 48 additions; no
  non-linear ops.
- Arithmetic depth is shallow: multiplications at depth 1, then a
  balanced tree of depth 2 per output lane (`(+ (+ . .) (+ . .))`).
- Strong outer-product structure with regular `(i,k,j)` indexing,
  ideal for SIMD packing.

## Optimisation hints

- Apply the matrix-mul outer-product unrolling: 4 `VecMul`s on
  column-broadcast / row-tiled vector packings, reduced by 3
  `VecAdd`s. Replaces 64 scalar muls with 4 SIMD muls.
- The shared `a_i_k` row entries appear 4 times each across output
  lanes; pre-pack them as broadcast vectors to enable hoisting.
- Consider diagonal (Halevi-Shoup) packing of `B` so the full
  product becomes 4 `VecMul`s plus a single rotate-and-accumulate
  chain over the diagonal-packed B.
- Pre-vectorise A as a 4x4-tile broadcast pattern that aligns with
  the column-major layout of B.
""",
    "matrix_mul_5": """\
## What this benchmark computes

This benchmark computes a 5x5 matrix-matrix product `C = A · B` and
flattens the 5x5 result into a 25-lane output vector. Each of the 25
output positions is the inner product of one row of `A` with one
column of `B`, summed over an inner index of length 5.

## Structural call-outs

- 25 independent dot-products of length 5, packed into one `Vec` of
  width 25.
- Dominant ops: 125 scalar multiplications and 100 additions.
- Arithmetic depth is shallow: multiplications at depth 1, then a
  per-lane reduction tree of depth 3 (left-leaning `((a+b)+(c+d+e))`
  pattern in the seed).
- Width-25 doesn't fit a power-of-two SIMD slot evenly; vectorisation
  schemes need to handle the awkward width either by padding to 32
  lanes or by splitting into smaller sub-products.
- Same outer-product structure as smaller matrix_mul sizes.

## Optimisation hints

- Apply the matrix-mul outer-product unrolling: 5 `VecMul`s on
  column-broadcast / row-tiled vectors, reduced by 4 `VecAdd`s.
  Replaces 125 scalar muls with 5 SIMD muls.
- The non-power-of-two width may trigger lane-padding overhead;
  diagonal (Halevi-Shoup) packing of B can be more efficient at this
  size when the slot count is 32 or 64.
- Re-balance the asymmetric `((a+b)+(c+d+e))` reduction trees into
  shallower binary trees of depth 3 to reduce multiplicative-depth
  pressure on the noise budget.
- Pre-vectorise A as a 5x5-tile broadcast pattern that aligns with
  the column-major layout of B.
""",
    "matrix_mul_8": """\
## What this benchmark computes

This benchmark computes an 8x8 matrix-matrix product `C = A · B` and
flattens the 8x8 result into a 64-lane output vector. Each of the 64
output positions is the inner product of one row of `A` with one
column of `B`, summed over an inner index of length 8.

## Structural call-outs

- 64 independent dot-products of length 8, packed into one `Vec` of
  width 64.
- Dominant ops: 512 scalar multiplications and 448 additions.
- Arithmetic depth: multiplications all at depth 1, then a balanced
  binary reduction tree of depth 3 per lane (`(+ (+ (+ . .) (+ . .))
  (+ (+ . .) (+ . .)))`).
- Power-of-two width 64 vectorises cleanly under SIMD packing.
- Strong outer-product structure: shared `a_i_k` entries repeat 8
  times across output lanes per `k`, ideal for broadcast-and-multiply.

## Optimisation hints

- Apply the matrix-mul outer-product unrolling: 8 `VecMul`s on
  column-broadcast / row-tiled vector packings, reduced by 7
  `VecAdd`s. Replaces 512 scalar muls with 8 SIMD muls.
- Consider diagonal (Halevi-Shoup) packing of B so the full product
  becomes 8 `VecMul`s plus a rotate-and-accumulate chain of length 8
  — the dominant scheme for medium-large square matrix-vector
  products in FHE.
- The seed uses a balanced binary reduction tree per lane; preserve
  that shape under any vectorised rewrite to keep multiplicative
  depth at log2(8) = 3.
- Hoist the shared row vectors of A into broadcast ciphertexts that
  are reused across all 8 output positions per row block.
- Use `VecAddRot` log-depth reductions over the packed product
  vectors when the SIMD layout permits.
""",
}


def main() -> None:
    description_template = "Offline-generated description of the {} benchmark"
    for bench, body in DESCRIPTIONS.items():
        target = create_skill(
            SKILLS_ROOT,
            SkillType.BENCHMARK,
            bench,
            description_template.format(bench),
            body,
            benchmarks=[bench],
            author="benchmark_describer",
            overwrite=True,
        )
        print(f"wrote {target}")


if __name__ == "__main__":
    main()
