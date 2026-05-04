# v2-nocod stable retrain (β=0.1) — failure analysis

**Summary**: 71/71 benchmarks ended in `steps_taken=0`, `cost_delta=0`.
The model produced no valid action on any benchmark. Unlike the first
v2-nocod attempt (β=0.01) whose adapter crashed CUDA on 63/71 with
device-side asserts, this adapter's outputs were internally consistent
enough to avoid the CUDA fault path — but every output parsed to an
invalid action index or was a gibberish token stream.

## What the JSON shows

```
total benchmarks:     71
stopped_reason:       {'invalid_index': 64, 'no_actions': 6, 'generation_error': 1}
steps_taken:          {0: 71}                     (nothing ever stepped)
cost_delta:           {zero: 71}                  (all initial == final)
final_expr:           {same_as_initial: 71}       (nothing changed)
```

- **invalid_index (64)**: the post-training adapter produced an output
  that did not parse as `Action: <int>` within the valid range, so the
  opt-loop harness reported `Parsed action index: None → invalid_index`
  and stopped before taking any step.
- **no_actions (6)**: the six `roberts_cross_*` benchmarks. The egraph
  search produced zero applicable rewrites in their initial state, so
  the policy was never asked for an action. These are *not* evidence of
  policy failure — they're benchmarks that can't be rewritten at all.
- **generation_error (1)**: `matrix_mul_32`. A transient generation-time
  failure — most likely a CUDA kernel error on the largest prompt,
  similar to (but not as widespread as) the first attempt's 63-crash
  cascade.

## What the model actually emitted

Extracted 64 "Model Output" blocks from the log. Classification:

| Class | Count | Example |
|---|---|---|
| Long repeating "f" character | 35 | `fffffffffffffffffffffffffffffff…` (up to 16,384 chars) |
| Gibberish mixed with HTML fragments | 26 | `ffffffff </ </ </ ). </ ). ). </-Pacific`, `navigate </ </ ), (ู http </ navigation`, etc. |
| Thai tone mark spam | 3 | `ูููffffffffffffffffffffff…` (unicode U+0E49 repeated) |

**Output lengths**: min 93, max 16,384 (the MAX_NEW_TOKENS cap),
mean 14,311. The policy was generating until the length cap on almost
every benchmark, producing roughly one non-valid token per second for
5 minutes per benchmark.

Nothing resembled the expected `Action: <int>` format. Not once in 71
attempts.

## Weight trajectory (training-time diagnostic)

The adapter reached its degenerate state via a clean single-step
catastrophic explosion between step 513 and step 570 of training:

| checkpoint | abs_max | weights > 1.0 |
|---|---:|---:|
| 57 | 0.0198 | 0 |
| 114 | 0.0281 | 0 |
| 171 | 0.0476 | 0 |
| 228 | 0.0772 | 0 |
| 285 | 0.8965 | 0 |
| 342 | 1.0771 | 1 |
| 399 | 1.1875 | 1 |
| 456 | 1.1904 | 1 |
| 513 | 1.2324 | 1 |
| **570** | **165.5000** | **195** |
| 627 | 165.5000 | 195 |
| 684 | 165.5000 | 195 |
| 741 | 165.5000 | 195 |
| 798 | 165.5000 | 195 |
| 855 | 165.5000 | 195 |
| 905 | 165.5000 | 195 |

**Interpretation**:
- Steps 57–285: BETA=0.1 holding the policy close to the SFT prior
  (abs_max < 1.0). Training is "working" in the sense that it isn't
  diverging, but the structural reward is near-zero so little is
  actually being learned.
- Steps 342–513: slow drift (abs_max 1.08 → 1.23). A single weight
  starts exceeding 1.0 — this is usually the output projection of some
  attention head amplifying a noise gradient.
- Step 570: single-batch explosion — one step pushed abs_max from 1.23
  to 165.50, a >100× jump. After that, loss and KL blew up (observed
  in training log: `loss: 3.918e+08` → `4.112e+14`; `kl: 2.03e+09` →
  `4.1e+15`) and the optimizer's Adam state saturated, freezing the
  weights at abs_max=165.50 for the remaining 335 steps.
- Final result: adapter has magnitude orders outside the SFT prior's
  regime. The attention softmax under fp16 arithmetic produces
  distributions so peaked on a few tokens (the "f", "ู", "</", etc.
  seen in the outputs) that the policy has effectively collapsed to
  emitting those tokens deterministically.

## Root cause

Structural reward + 5-token nocod rollouts produces a pathological
training signal:

1. Nocod's 5-token output (`Action: N\n<|im_end|>`) is sampled from a
   highly peaked token distribution — the SFT prior concentrates ~95%
   of probability mass on ~3 favourite action indices.
2. Within a group of 16 rollouts, you get 3–4 distinct actions, most
   duplicated.
3. The v2 structural reward returns `noop_penalty=-0.05` whenever all
   four metric deltas (cost, mul_depth, rotations, vec_ratio) round to
   zero — which is the common case for most single-step rewrites on
   most benchmarks.
4. When most of the 16 rollouts receive identical reward, within-group
   reward variance is ~0 → GRPO advantage is ~0 → gradient is noise.
5. For the first ~285 steps, BETA=0.1 is strong enough to clamp this
   noise against the reference model. But the cumulative effect of
   hundreds of noise-dominated updates on a highly-peaked token
   distribution pushes the policy's per-token KL slowly upward.
6. Around step 570, a single bad batch lands on exactly the wrong
   direction, KL jumps outside the trust region, loss explodes, and
   Adam's momentum amplifies rather than damps. The result is
   `abs_max=165` within a single gradient step.

**Why β can't fix this**: β is a coefficient on the KL *penalty term*
in the loss. Penalty = β × KL. When KL itself explodes to 10¹⁵,
multiplying by any finite β produces a penalty so large that the
gradient of the penalty w.r.t. the policy parameters is also huge —
but the penalty gradient can only push the policy *back toward the
reference*, not prevent the explosion in the first place. And at that
scale fp16 arithmetic cannot represent the true gradient accurately,
so the "corrective" update is itself garbage.

## Why v2-cod works and v2-nocod doesn't

The v2 structural reward trains cleanly on cod (final
`artifacts_constrained_cod_v2_structural` has `abs_max=0.02`, zero
drift) for exactly the inverse of the reasoning above:

- Cod rollouts are 30–100 tokens of chain-of-thought before the action.
- The reasoning tokens are varied — different rollouts take different
  reasoning paths, so the final action often differs.
- Within a group of 16 cod rollouts, you get meaningfully different
  actions and therefore meaningfully different structural rewards.
- Within-group reward variance is real → GRPO advantage is a real
  signal → gradients actually point somewhere → BETA=0.1 is ample
  to prevent drift.

This is an architectural / data-level finding, not a hyperparameter
one. No further tuning of β, lr, `max_grad_norm`, `max_new_tokens`, or
`noop_penalty` will make v2-nocod trainable. The structural reward's
gradient signal requires within-group action diversity that
short-rollout policies cannot provide.

## Disposition

Abandoned. See [REPORT.md §2 Phase 5](../../REPORT.md) for the
narrative framing of this negative result within the broader GRPO
experiment story.

The first attempt's files (β=0.01, produced CUDA crashes on 63/71) are
in [../v2-nocod-structural-first-attempt/](../v2-nocod-structural-first-attempt/) if you
want to compare the two failure modes.
