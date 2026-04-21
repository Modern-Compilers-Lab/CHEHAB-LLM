# GRPO results — variant comparison layout

Each variant dir follows the same shape:

```
<variant>/
├── artifacts/                 # LoRA adapter + tokenizer (the trained model)
├── opt_loop_multi.json        # model scorecard from test_grpo_opt_loop.py
├── opt_loop_multi.log
└── he_exec/
    ├── grpo_<variant>_vs_egraph.csv   # HE execution numbers
    ├── <variant>_expressions.json     # HE input (lite-1.0 JSON)
    └── plots/                          # optional PNGs (only v1-nocod today)
```

## Main comparison variants

| Dir | Reward | Rollout | Stability | Opt-loop score | HE exec |
|---|---|---|---|---|---|
| v1-nocod              | cost (v1)        | short ~5 tok   | stable  | 35/71, sum Δ=-2757 | ✓ |
| v1-cod-stable         | cost (v1)        | CoT 30-100 tok | stable  | 38/71, sum Δ=-1970 | ✓ |
| v2-cod-structural     | structural (v2)  | CoT 30-100 tok | stable  | 40/71, sum Δ=-2227 | ✓ |

## Extras (baselines for provenance)

| Dir | Purpose |
|---|---|
| v1-cod-ckpt399        | Unstable-training baseline for cod. Proves that v1-cod-stable and v2-cod-structural achieve their numbers through reproducible training, not luck. 40/71 (accidental) before KL blew up at step 570. |
| v1-nocod-ckpt171      | Pre-divergence snapshot from the first v1-nocod retrain (that NaN'd at step 228). 33/71 — kept as historical evidence of what sub-500-step nocod training can achieve. |

## Failed / negative-result attempts (not kept)

- **v2-nocod (structural reward + short rollouts)** fails to train: KL explodes at
  step 570, weights drift to abs_max=165, adapter produces CUDA asserts at
  inference (63/71 crashes) or pure no-ops (0/71 improved). BETA=0.1 does not fix
  it — the per-token KL geometry of a peaked 5-token distribution compounds
  unbounded under noise-dominated gradients. Documented in the training logs
  preserved on HPC (`outputs_constrained_nocod_v2_stable_BROKEN_kl_explosion/`).

## Key finding

Structural reward (v2) needs rollout diversity to train stably. CoT rollouts
(cod) provide it naturally and produce equivalent-or-better results than cost
reward. Short rollouts (nocod) lack the within-group variance needed for
structural gradients to be meaningful; any attempt to train v2-nocod
produces an unusable adapter regardless of KL clamp strength.

## Per-variant hyperparameters

See each variant's training config in `slurm_jobs/configs/`:

- v1-nocod: `egraphs_benchmarks_grpo_constrained_train.conf`
- v1-cod-stable: `egraphs_benchmarks_grpo_constrained_cod_v1_stable_train.conf`
- v2-cod-structural: `egraphs_benchmarks_grpo_constrained_cod_v2_train.conf`
- v1-cod-ckpt399: `egraphs_benchmarks_grpo_constrained_cod_train.conf` (pre-stability)
- v1-nocod-ckpt171: `egraphs_benchmarks_grpo_constrained_train.conf` (run aborted at step ~228)
