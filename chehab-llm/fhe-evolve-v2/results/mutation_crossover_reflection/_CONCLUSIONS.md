# Conclusions — merged c3 + c3hvfix run

(`mutation + crossover + reflection`, `c3_bare_reflection.yaml` + `c3hvfix_static_ref.yaml`)

## Coverage

- **71 / 71 benchmarks covered** — every benchmark in
  `RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt` appears at least once.
- **75 cells total** (4 benchmarks have 2 seeds each, 67 have 1).
- **No missing benchmarks.**

### Multi-seed benchmarks (4ax = `seed_a`, 2ax = `seed_b`)

| benchmark | seed_a (4ax) | seed_b (2ax) |
|---|---|---|
| box_blur_16 | cost 1,860 @ iter 0 | cost 1,860 @ iter 0 |
| gy_kernel_16 | cost 8,774 @ iter 0 | cost 8,774 @ iter 0 |
| l2_distance_4 | cost 811 @ iter 0 | cost 811 @ iter 0 |
| l2_distance_5 | run failed (no summary) | cost 1,014 @ iter 0 |

**Takeaway:** archive descriptors (4ax vs. 2ax) do not change the best cost
found by c3 on the cells we can compare. This is consistent with the fact that
in 3 of 4 dups the best is the seed itself (`best_iter = 0`), so the archive
never gets a chance to matter.

## Cell health

- **72 / 75 cells** have a complete `evolution_summary.json` (`status = done`).
- **3 cells** have no summary (run died before saving):
  - `hamming_dist_32 / seed_a`  (4ax)  — exit_code 1 in original runlog
  - `l2_distance_5 / seed_a`    (4ax)  — empty `best` in manifest
  - `tree_100-50-10_poly / seed_a`     — c3hvfix attempt; the hot-fix config exists
     because the auto‑HV‑ref derivation crashed on this seed
- **1 cell** completed but with `correctness = 0.0`:
  - `tree_100-100-10_poly / seed_a`

71 / 75 cells therefore yield a usable, correct best program.

## What the c3 baseline actually achieves

Of the 71 cells with a HE execution time and a reference time:

- **41 cells (≈58%)** end up faster than the reference (>1.00x).
- The remaining cells either break even or regress; the worst hit is
  `gy_kernel_5` at 0.53x of reference.
- **Top speedups**: roberts_cross_3 (2.10x), lin_reg_16 (1.71x),
  lin_reg_8 (1.66x), gx_kernel_8 (1.39x), roberts_cross_4 (1.39x).
- **Worst regressions**: gy_kernel_5 (0.53x), box_blur_16 (0.59x),
  sort_4 (0.61x), l2_distance_8 (0.61x), l2_distance_32 (0.67x).

So the bare baseline already gives a measurable HE speedup on roughly half
the suite, but it also produces a non-trivial slowdown on a quarter of it —
which leaves clear headroom for the reflection / stagnation / breakthrough
ladder (c4, c5, c45) to chip away at.

## Where the gain comes from (or doesn't)

`best_iteration` distribution across the 72 cells with summaries:

- median 1 · mean 20.5 · max 149
- **`best_iter == 0`** in **33 / 72 cells (≈46%)** — the seed program is
  already optimal in the c3 search.
- **`best_iter ≥ 100`** in only **6 / 72 cells (≈8%)** — late-stage
  breakthroughs are rare under c3.

Per-family pattern (median best-iter; "best=0" = how many cells where the seed wins):

| family | n | best=0 | correctness=1 | median best_iter |
|---|---:|---:|---:|---:|
| dot_product | 6 | **6** | 6 | 0 |
| l2_distance | 8 | 7 | 7 | 0 |
| box_blur | 7 | 4 | 7 | 0 |
| tree | 6 | 4 | 4 | 0 |
| matrix_mul | 6 | 3 | 6 | 3 |
| gy_kernel | 7 | 3 | 7 | 3 |
| roberts_cross | 6 | 3 | 6 | 11 |
| poly_reg | 6 | 0 | 6 | 2 |
| gx_kernel | 6 | 2 | 6 | 21 |
| lin_reg | 6 | 0 | 6 | 21 |
| hamming_dist | 6 | 0 | 5 | 16 |
| max | 3 | 0 | 3 | 31 |
| sort | 2 | 1 | 2 | 58 |

**Reading:** dot_product, l2_distance, box_blur, tree are nearly always won by
the seed under c3 — there is no signal for reflection to act on. The families
where evolution does work (lin_reg, hamming_dist, max, gx_kernel, sort) are
the ones where adding stagnation / breakthrough signals (c4 / c5 / c45) has
the most to bite into.

## What's missing

- **Benchmark coverage gaps:** none — full 71/71.
- **Run-quality gaps**: 3 cells without summaries and 1 incorrect tree cell
  (see "Cell health" above) — these are the ones to rerun before publishing
  a clean baseline table.

## Files

- `_manifest.csv` — one row per cell (75), all metrics flattened.
- `_manifest.json` — same plus `missing_benchmarks`, `duplicates`, sources.
- `_README.md` — layout description.
- `<benchmark>/[seed_a|seed_b]/` — full cell directory copied from source
  (`best/`, `checkpoints/`, `logs/`, `evolution_summary.json`,
  `resolved_config.yaml`, `run.log`, `reference.vec`).
