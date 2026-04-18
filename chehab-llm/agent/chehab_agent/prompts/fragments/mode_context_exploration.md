## Mode: exploration

The caller selected exploration for this iteration.

- Prefer structurally different rewrites over local tweaks.
- Consider changing the vectorization shape: scalar vs SIMD, lane
  count, rotation pattern.
- A rewrite that opens a different depth/cost trade-off region is
  valuable even if its objectives are not the absolute best.
- Do not introduce rotations that cost more than they save (the
  cost model still applies).
- Avoid risky forms that could push `remaining_noise_budget` to
  zero.

Objective: discover a new high-potential structure rather than
refine the current best.
