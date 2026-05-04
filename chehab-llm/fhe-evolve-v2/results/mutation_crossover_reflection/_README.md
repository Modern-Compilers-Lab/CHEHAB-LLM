# mutation_crossover_reflection (merged c3 + c3hvfix)

This folder merges three sources, all of which run the **c3 algorithmic
baseline** (mutation + crossover + reflection — `c3_bare_reflection.yaml`
or its `c3hvfix_static_ref.yaml` hot-fix sibling). They are treated as one
run for analysis purposes.

Sources merged:
- `v1_validation/c3 (4ax)` (4ax) [c3]
- `v1_validation_2axis/c3 (2ax)` (2ax) [c3]
- `v1_validation_2axis/c3hvfix` (2ax) [c3hvfix]

## Layout
- `<benchmark>/` if the benchmark only appears in one source.
- `<benchmark>/seed_a/`, `<benchmark>/seed_b/`, ... when the benchmark was
  run under multiple sources. `seed_a` = oldest source first (4ax c3,
  then 2ax c3, then c3hvfix).

## Files
- `_manifest.csv` — one row per (benchmark, seed); cost / iter / wall / archive / source.
- `_manifest.json` — same data plus `missing_benchmarks`, `duplicates`, sources.
