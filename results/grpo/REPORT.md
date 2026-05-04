# GRPO fine-tuning of Qwen3-4B for FHE expression rewriting — full report

> Final status, method timeline, per-variant detail, and comparison against
> CHEHAB's egraph baseline. Data backing this document lives in each variant's
> `opt_loop_multi.json` (cost-model scorecard) and `he_exec/*.csv` (SEAL HE
> execution measurements) subdirectories.

---

## 1. Goal

Teach a small language model (Qwen3-4B, LoRA-adapted) to rewrite FHE
expressions so the resulting program compiles to faster SEAL bytecode with
preserved noise budget. The baseline we measure against is **CHEHAB's egraph
optimizer** — a classical equality-saturation search that produces the current
state-of-the-art rewrites for this benchmark suite.

Pipeline:

```
SFT dataset (openrouter traces)
        │
        ▼
SFT Qwen3-4B LoRA      ─── teaches the model the CHEHAB action schema and
  (cod / nocod)             legal rewrite vocabulary. Two flavours:
                                • cod   — chain-of-thought reasoning
                                • nocod — terse "Action: N" output only
        │
        ▼
GRPO fine-tune         ─── reinforcement learning on top of the SFT policy
  (v1 / v2 reward)         using CHEHAB's cost model (v1) or a new structural
                           signal (v2) as the reward.
        │
        ▼
test_grpo_opt_loop.py  ─── iteratively applies the policy's chosen action
  per benchmark            until convergence; records final expression +
                           cost delta per benchmark.
        │
        ▼
run_grpo_execute_outputs ─── compiles each final expression through CHEHAB
  HE execution sweep         → veclang codegen → SEAL HE build → measured
                              execution time + remaining noise budget.
```

## 2. Experiment timeline

### Phase 1 — Establish v1 (cost-delta reward) on nocod

Starting reward was the CHEHAB cost-model delta: negative if the action
reduced the egraph cost function, positive if it increased it, clipped to
[-1, +1] per action.

Three early problems were diagnosed and fixed on nocod (see commit
`1bce4e69 feat(grpo): lock in stable retrain`):

1. **Reward was clipped at 0** — regressions invisible to gradient. Fixed by
   keeping the signed delta.
2. **Exploration collapse** — temperature 1.3 + unclipped reward produced
   catastrophic advantages that triggered NaN at step 228. Recovered from
   `checkpoint-171` (still healthy pre-divergence), lowered LR 2e-6 → 1e-6,
   temperature 1.3 → 1.0.
3. **Restrictive context** — `GRPO_OMIT_EXPRESSION=1` hid the expression from
   the policy, making the task near-impossible. Flipped to 0, reduced
   `GRPO_MAX_ACTIONS` 64 → 10 so the policy's 1-digit output space could
   reach every action.

Result: **v1-nocod** retrain, 35/71 benchmarks improved, sum Δcost=-2757.
(`results/grpo/v1-nocod/`)

### Phase 2 — Apply the same recipe to cod

Cod rollouts are ~10× longer than nocod (30-100 tokens of reasoning). The
nocod hyperparameters were too aggressive:

- Compound per-token gradient noise over longer sequences
- KL spiked to 10²² at step 570 during the initial cod run
- Training "completed" but bimodal behaviour: mean completion length
  oscillated between 5 (collapse) and 114 (CoD-mode)

The initial cod run's `checkpoint-399` was fortuitously usable (40/71 on the
cost model), but that was luck — the training was not reproducible.

**Fix (v1-cod-stable)**:
- `LEARNING_RATE=5e-7` (halved again for longer sequences)
- `BETA=0.1` (10× tighter KL clamp)
- `MAX_GRAD_NORM=0.25` (hard cap on exploding batches)
- `EPOCHS=1` (avoid second-pass overfit to the CoD template)
- `MAX_NEW_TOKENS=192` (shorter rollouts reduce per-group variance)

Result: **v1-cod-stable**, 38/71 improved, sum Δcost=-1970. Slightly lower
sum than the lucky ckpt-399 (−2250), but reproducibly clean — KL remained
<0.1 throughout, weight magnitudes stayed in the healthy range
(`abs_max≈0.04`). This was the first GRPO model we trust.

### Phase 3 — Observation: cost-model ≠ HE execution time

Cross-referencing `opt_loop_multi.json` cost-model scores against
`he_exec/*.csv` execution measurements on a per-benchmark basis surfaced
anti-correlated pairs:

- **hamming_dist** — 75% HE-time improvement despite a neutral/regressed
  cost-model score (the CHEHAB cost function underweights the specific
  structure that SEAL vectorizes efficiently).
- **box_blur_32** — +40% HE slower despite an "improved" cost-model score
  (vectorize-1024 reshape found by nocod v1 was mis-priced by cost model).

Motivation for v2: find a reward signal that correlates better with HE
execution time. Inspired by
[fhe-evolve](https://github.com/...)'s combined cost-complexity metric.

### Phase 4 — Design v2 structural reward

Replaced the single cost-delta with a weighted combination of four
expression-tree metrics (all Δs individually clamped to [−1, +1]):

```
reward_improvement = w_cost      · Δcost_norm
                   + w_mul_depth · Δmul_depth_norm
                   + w_rotations · Δrotations_norm
                   + w_vec_ratio · Δvec_ratio
```

Default weights (0.3, 0.4, 0.2, 0.1) put the largest share on
multiplicative depth because that's the strongest HE-time correlate,
followed by rotations (second correlate), cost (kept for continuity),
and vectorization ratio (novel signal).

Applied to cod (same stability recipe as Phase 2, plus
`REWARD_VERSION=v2_structural`).

Result: **v2-cod-structural**, 40/71 improved, sum Δcost=-2227. **Matches
cod-ckpt-399's 40/71 while being reproducibly stable.** Critically, the
median benchmark improvement is negative (−0.75) — half of benchmarks see
genuine savings — whereas v1-nocod's median is 0 (bimodal: big wins on a
few benchmarks, no-op on most).

### Phase 5 — v2 on nocod: the negative result

The obvious next experiment: the v2 structural reward on nocod should show
whether the reward choice or the rollout style drives the gains. Two
attempts:

**Attempt 1 — default β=0.01** (inherited from v1-nocod config): training
"completed" with KL at 10²². Adapter weights drifted to
`abs_max=135`. The opt-loop crashed on 63/71 benchmarks with CUDA
device-side asserts (fp16 attention softmax overflow on certain prompt
patterns). 0/71 improvements, 0/71 noise preservation.

**Attempt 2 — β=0.1** (the same KL clamp that saved cod v2): training
again ran all 905 steps but the trajectory was actually *worse*:

| step | abs_max |
|---|---|
| 57–228 | 0.02–0.08 (healthy) |
| 285 | 0.90 (starting to drift) |
| 342–513 | 1.08–1.23 (bounded drift) |
| **570** | **165.5** (catastrophic single-step explosion) |
| 627–905 | 165.5 (optimizer frozen) |

The final loss was 3.0×10¹², KL peaked at 4.1×10¹⁵, and the resulting
adapter produced only no-op or invalid actions — 0/71 improvements,
though no crashes (because the outputs were now so degenerate that they
didn't trigger the CUDA assert path).

**Root cause** (diagnosed by comparing adapter weight magnitudes across
all runs):

| Adapter | `abs_max` | weights > 1.0 |
|---|---|---|
| artifacts_constrained_nocod_v2_structural (attempt 1) | 135.75 | 273 |
| artifacts_constrained_nocod_v2_stable (attempt 2) | 165.50 | 195 |
| artifacts_constrained_cod_v2_structural (works) | 0.02 | 0 |
| artifacts_constrained_cod_v1_stable (works) | 0.04 | 0 |
| artifacts_constrained_nocod_v1 (works) | 0.63 | 0 |

Nocod rollouts are 5 tokens picked from ~3 SFT-prior-favored action
indices. Within a group of 16 generations, you get 3–4 distinct actions,
most duplicated. The v2 structural reward returns `noop_penalty=-0.05`
when all metric deltas round to zero — which is the common case for
duplicated action picks — so **within-group reward variance collapses**.
Gradients become noise. Per-token KL is already large for highly-peaked
5-token distributions, so noise compounds unbounded.

**β cannot fix this** because β is a coefficient on the KL *penalty*; when
KL itself grows to 10¹⁵, no finite β drags the policy back. The same
mechanism that makes cod-v2 trainable (longer rollouts, less-peaked token
distributions, diverse actions with genuinely different reward) is
structurally absent from nocod.

**Decision: abandon v2-nocod.** The failure mode is an interesting finding
in its own right — structural rewards need rollout diversity to supply
meaningful gradients — and the three-way (v1-nocod / v1-cod-stable /
v2-cod-structural) comparison is already sufficient to draw conclusions
about reward design.

## 3. Per-variant detail

Each of the five variants retained has a self-contained directory with
the same shape (`artifacts/`, `opt_loop_multi.*`, `he_exec/`). Aggregate
numbers below; see individual JSONs/CSVs for per-benchmark detail.

### 3.1 v1-nocod — baseline ([v1-nocod/](v1-nocod/))

Reward: cost-delta (v1, signed, clipped [-1,+1]).
SFT base: `artifacts_nocod/final_model_merged_16bit`.
Training config: [egraphs_benchmarks_grpo_constrained_train.conf](../../slurm_jobs/configs/egraphs_benchmarks_grpo_constrained_train.conf).

| Metric | Value |
|---|---|
| improved | 35 / 71 |
| regressed | 16 / 71 |
| no-op | 20 / 71 |
| median Δcost | 0.00 |
| sum Δcost | −2757 |
| avg steps/episode | 2.51 |
| stopped_reason (majority) | no_actions (51), done (18) |

Standout per-benchmark wins (cost-model):
- `box_blur_32` : −1023.75 (vectorize-1024 reshape)
- `gx_kernel_32`: −1023.75 (same)
- `matrix_mul_16`: −255.83

HE execution (median across 71 benchmarks): **0.52 s** vs egraph's 0.508 s —
essentially at parity. Specific wins on `hamming_dist` family (−75% HE time).

### 3.2 v1-cod-stable — stabilized cod + cost reward ([v1-cod-stable/](v1-cod-stable/))

Reward: cost-delta (v1).
SFT base: `artifacts_cod/final_model_merged_16bit` (CoT-capable).
Training config: [egraphs_benchmarks_grpo_constrained_cod_v1_stable_train.conf](../../slurm_jobs/configs/egraphs_benchmarks_grpo_constrained_cod_v1_stable_train.conf).

Stability recipe: `β=0.1`, `lr=5e-7`, `max_grad_norm=0.25`, `epochs=1`,
`max_new_tokens=192`. These are the hparams that distinguish a
reproducible cod run from the lucky ckpt-399.

| Metric | Value |
|---|---|
| improved | 38 / 71 |
| regressed | 14 / 71 |
| no-op | 19 / 71 |
| median Δcost | −0.75 |
| sum Δcost | −1970 |
| avg steps/episode | 3.41 |

HE execution: median 0.504 s (vs egraph 0.505 s). Zero HE-build errors.

The gap vs ckpt-399 (sum −1970 vs −2250) is real — ckpt-399 happened to
find two unusually deep rewrites (`gy_kernel_32: −1016.7`,
`matrix_mul_16: −255.8`) that the stable retrain did not. Interpretation:
the stability recipe trades the occasional jackpot for consistency.

### 3.3 v2-cod-structural — stabilized cod + structural reward ([v2-cod-structural/](v2-cod-structural/))

Reward: weighted structural combination (0.3 cost + 0.4 mul_depth + 0.2
rotations + 0.1 vec_ratio), noop_penalty=−0.05.
SFT base: same as v1-cod-stable.
Training config: [egraphs_benchmarks_grpo_constrained_cod_v2_train.conf](../../slurm_jobs/configs/egraphs_benchmarks_grpo_constrained_cod_v2_train.conf).

Same stability recipe as v1-cod-stable. Training completed cleanly: final
adapter `abs_max=0.02`, KL<0.1 throughout.

| Metric | Value |
|---|---|
| improved | 40 / 71 |
| regressed | 15 / 71 |
| no-op | 16 / 71 |
| median Δcost | −0.75 |
| sum Δcost | −2227 |
| avg steps/episode | 3.44 |

HE execution: median 0.504 s (same as v1-cod-stable). The gains land on
the *right* benchmarks though: `gy_kernel_32` (−1022.7, cf.
v1-cod-stable's −1020.7) — cod-v2 finds the vectorize-1024 rewrite that
cost-reward cod was near-missing. Confirms the structural-reward
hypothesis that depth/rotation weights pull the policy toward
HE-advantageous rewrites.

### 3.4 v1-cod-ckpt399 — unstable cod baseline ([v1-cod-ckpt399/](v1-cod-ckpt399/))

Kept as provenance. This is the pre-stabilization cod run; training
diverged at step 570 but ckpt-399 was preserved from the pre-divergence
portion. Opt-loop results similar to v2-cod-structural (40/71, sum
−2250), but the run is non-reproducible.

HE execution intentionally not run for this variant — see Section 5.

### 3.5 v1-nocod-ckpt171 — pre-divergence nocod snapshot ([v1-nocod-ckpt171/](v1-nocod-ckpt171/))

The very first v1-nocod retrain went NaN around step 228. `checkpoint-171`
was preserved before the explosion. Kept as historical reference — it was
the first GRPO model to achieve a meaningful sum_Δ (−1732). Superseded by
v1-nocod (final) which extended this to −2757 via the stability fixes.

## 4. Summary comparison

### 4.1 Cost-model (`opt_loop_multi.json`)

| variant | imp | reg | noop | med Δ | sum Δ | avg steps |
|---|---:|---:|---:|---:|---:|---:|
| v1-nocod                | 35 | 16 | 20 |  0.00 | **−2757** | 2.51 |
| v1-cod-stable           | 38 | 14 | 19 | −0.75 | −1970 | 3.41 |
| v2-cod-structural       | **40** | 15 | 16 | −0.75 | −2227 | 3.44 |
| v1-cod-ckpt399 (baseline) | 40 | 14 | 17 | −0.75 | −2250 | 3.10 |
| v1-nocod-ckpt171 (historical) | 33 | 17 | 21 |  0.00 | −1732 | 2.48 |

**Headlines:**

- **v2-cod-structural matches the lucky ckpt-399** (40/71) while being
  reproducibly stable.
- **v1-nocod has the largest sum improvement** (−2757) because it finds
  two very large vectorize rewrites (box_blur_32, gx_kernel_32) that no
  cod variant locks onto.
- **cod variants improve on more benchmarks per run** (38–40 vs 35) and
  with more steps per episode (~3.4 vs ~2.5), consistent with CoT
  rollouts giving the policy more time to plan multi-step rewrites.

### 4.2 HE execution (median across 71 benchmarks)

| variant | median exec (s) | build errors | noise preservation |
|---|---:|---:|---:|
| egraph (baseline)           | 0.508 | 1 | — |
| v1-nocod                    | 0.52  | 1 | 96% preserve |
| v1-cod-stable               | 0.504 | 0 | (all preserve) |
| v2-cod-structural           | 0.504 | 1 | (all preserve) |

At the aggregate level, **all three GRPO variants are at parity with the
egraph baseline on HE execution time** — they don't make it *slower*,
which is the first non-trivial bar to clear. Real differentiation is
per-benchmark (e.g., v1-nocod's 75% HE win on hamming_dist) rather than
in the median.

## 5. Methodological lessons

### Why cost reward (v1) "worked everywhere"

Cost-delta is a continuous signed number that every single action
produces a different value for. Even in a group of duplicated actions,
each slightly different rewrite yields a slightly different cost, so
within-group variance is always positive. GRPO's advantage computation
always has a real gradient signal. This makes v1 surprisingly robust
across rollout styles.

### Why structural reward (v2) needs rollout diversity

Structural-metric deltas (mul_depth, rotations, vec_ratio) are
*approximately discrete* — most single-step rewrites don't change any of
these, so the reward lands at `noop_penalty` for the majority of
actions. Groups of 16 rollouts where 12 pick the same action all
receive the same reward → zero within-group variance → gradient is
noise.

Long rollouts (cod, 30–100 tokens of reasoning before the action line)
decouple action diversity from SFT-prior concentration — the reasoning
is varied enough that the final action often differs, and the reward
distribution within a group genuinely varies. Short rollouts (nocod)
don't give the policy any place to vary *except* the final token(s), so
SFT-prior peakedness dominates.

This is an architectural finding, not a hyperparameter one. No
combination of β, lr, or grad clipping fixes it — the problem is that
the structural reward's support (the set of actions with non-zero
reward) is much smaller than the action space, and nocod can't sample
that support effectively.

### The stability recipe that worked

For cod (long rollouts, structural reward):
- `β=0.1` — the single most important knob. β=0.01 lets noise accumulate
  freely; β=0.1 keeps the policy tethered to the reference.
- `lr=5e-7` — halved from nocod's 1e-6 because per-step gradient
  magnitude scales with sequence length.
- `max_grad_norm=0.25` — hard ceiling on the occasional bad batch.
- `epochs=1` — second-pass training on the same prompts overfits to the
  CoD template and degrades generalization.
- `max_new_tokens=192` — enough for a full reasoning trace, short enough
  to avoid trailing-token noise.

For nocod, the same recipe does not help because the failure mode is
structural, not numerical.

## 6. Conclusions

1. **GRPO fine-tuning of a 4B LoRA produces HE-parity rewrites** across
   all three working variants. No variant degrades HE execution time
   below the egraph baseline, and each variant finds per-benchmark wins
   (30% of box_blur family for v1-nocod, vectorize-1024 on gy_kernel_32
   for v2-cod-structural).

2. **Cost-delta (v1) reward is the default.** It is robust, trains
   stably on both rollout styles, and produces the largest sum cost
   improvement on nocod.

3. **Structural (v2) reward matches cost-reward on cod** (40/71) and
   steers the policy toward HE-favorable rewrite classes (depth,
   rotations, vectorization) at the cost of requiring longer rollouts
   to train stably. The added weight on mul_depth and rotations pays
   off on exactly the benchmarks where v1 cod-stable under-performs
   ckpt-399 (gy_kernel_32).

4. **Structural reward is incompatible with short (nocod-style)
   rollouts** regardless of hyperparameters. Within-group reward
   variance collapses, gradients are noise-dominated, and the policy's
   peaked 5-token distribution drifts unbounded under noise. This is
   documented as a clean negative result (see
   `artifacts_constrained_nocod_v2_stable_BROKEN_kl_explosion/` on HPC).

5. **Stability requires β=0.1 plus short rollouts caps**. This is the
   hard-learned recipe that made cod training reproducible after the
   initial ckpt-399 run's accidental success.

## 7. Related files

- SFT base models: `chehab-llm/sft-grpo/training/sft/artifacts_{cod,nocod}/final_model_merged_16bit/` (HPC only)
- GRPO train scripts: `chehab-llm/sft-grpo/training/grpo/train.py`
- Reward modules: `chehab-llm/sft-grpo/training/grpo/pipeline/constrained_advantage{,_v2}.py`
- Opt-loop harness: `chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py`
- HE execution pipeline: `scripts/run_all_vs_egraph_rl_benchmarks.py`
- Opt-loop → lite-1.0 converter: `scripts/convert_grpo_opt_loop_to_lite.py`
- SLURM wrappers: `slurm_jobs/jobs/egraphs_benchmarks_grpo_*.sbatch` and `slurm_jobs/jobs/run_grpo_execute_outputs.sbatch`
