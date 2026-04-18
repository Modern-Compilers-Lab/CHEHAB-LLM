# Cost model (SEAL BFV calibrated)

Two objectives, both minimised, equal priority:

1. **Multiplicative depth** — longest chain of `*` / `VecMul` / `VecMulRot`
   from any leaf to the root. Drives encryption-parameter size and noise
   consumption. A depth reduction from 3 to 2 can shrink parameters 2-4x
   and speed up every single downstream op.
2. **Weighted proxy cost** — sum of per-op weights from the table below.

| Op | Weight | Notes |
| --- | ---: | --- |
| `+`, `-`, `VecAdd`, `VecMinus`, `VecNeg` | 1 | polynomial add, cheapest |
| `*`, `VecMul` (ct x ct) | 200 | multiplication + relinearization |
| `*`, `VecMul` with a constant operand (pt x ct) | 15 | `multiply_plain`, no relin |
| `<<` | 150 | key switching |
| `VecAddRot`, `VecMinusRot` | 151 | fused rotation + add/sub |
| `VecMulRot` (ct x ct) | 350 | rotation + multiplication |
| `Vec` | 0 | plaintext packing, setup cost only |

## Implications (these should drive your rewrites)

- **Removing one `*` is worth ~200 adds.** Adding several cheap adds to
  eliminate a single multiplication is almost always a win.
- **Rotations cost ~150 adds.** NEVER introduce a rotation just to save
  additions. Only accept rotations when they fuse cleanly into existing
  vector structure.
- **A constant operand downgrades `*` by 13x (200 -> 15).** When
  distributivity exposes a constant into a `*`, the transformation often
  wins even if total `*` count rises.
- **Rotation amount is free.** `(<< v 1)` and `(<< v 100)` both cost 150.
  Prefer rewrites that consolidate rotations into one, not ones that pick
  a smaller `k`.
- **Scalar and vector adds have the same weight.** There is no flat bonus
  for vectorizing adds; vectorization pays off through mul-depth reduction
  and rotation fusion, not add throughput.
- **`remaining_noise_budget` is a validity gate, not an objective.**
  Reject candidates whose budget is exhausted. Do not chase higher budget
  when depth and cost are already better.

## Secondary signal: execution time

`execution_time_ms` from `chehab.run_veclang_expression_repeated` is a
noisy validation signal. Use it only for tie-breaking between candidates
whose static metrics are indistinguishable, and only when the delta is
wider than the ~3% measurement noise band.

## Tie-breaking (deterministic order)

`multiplicative_depth` -> `weighted_proxy_cost` ->
`execution_time_ms` (if known) -> `total_operations` -> `expression_depth`.
