# Results manifest

`_manifest.tsv` indexes every (regime, benchmark) cell currently on disk
under `results/`. Two ablation axes run inside the matrix:

- **Archive**: `2ax` (vec_ratio + rotation_share) vs. `4ax` (legacy 4-descriptor MAP-Elites). Only c3 has cells under both archives.
- **Threshold**: `high` (reflection_min_delta=0.5, the original default) vs. `low` (=0.2, set in c4/c5/c45 yamls on 2026-05-03 alongside the breakthrough-guidance asyncio fix and the cost-plateau stagnation trigger). Only c4/c5/c45 vary on this axis; c3 and c6 are tagged `n_a`.

So the natural way to read the manifest is: `regime × archive` for c3, plain `regime` for c6, and `regime × threshold` for c4/c5/c45. There is no version of the code where you'd want the bug fixes off, so they're not separately tracked — they ride along with the `low` threshold runs.

## Columns

| column | meaning |
| --- | --- |
| `regime` | Ablation overlay: `c3`, `c4`, `c5`, `c45`, `c6`, etc. |
| `benchmark` | Benchmark stem (e.g. `matrix_mul_16`). |
| `archive` | `2ax` or `4ax`. |
| `threshold` | `high` / `low` / `n_a` (see above). |
| `status` | `done` or `in_flight`. In-flight = `run.log` mtime within 10 min and no `evolution_summary.json`. |
| `exit_code` | Last entry in the regime's `_runlog.tsv` for this cell. |
| `wall_seconds` | Wall-clock duration. |
| `started_at` / `finished_at` | ISO-8601 UTC. `started_at` from log first line (parsed as Europe/Paris); `finished_at` from `evolution_summary.json` mtime. |
| `best` | One-line summary: `cost=… best_iter=…`. |
| `rel_path` | Cell directory relative to `results/`. |

## Regenerating

```sh
python scripts/build_manifest.py
```

Cheap. Run after each new cell finishes.

## Updating the cutoff

Edit `FIX_CUTOFF_EPOCH` near the top of `scripts/build_manifest.py` whenever
a new code change lands that should bump cells from `high` → `low`.
