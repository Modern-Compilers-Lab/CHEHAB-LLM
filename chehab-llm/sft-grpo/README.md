# SFT-GRPO

A two-stage pipeline that trains a small specialised policy to rewrite
VecLang expressions into cheaper homomorphic equivalents while preserving
their semantics. The full design rationale is in
[`chapter_sft_grpo_v3.tex`](chapter_sft_grpo_v3.tex).

## What's here

```
sft-grpo/
├── chapter_sft_grpo_v3.tex      # method chapter (final)
├── chapter_sft_grpo_revised.tex # earlier revision (kept for diff)
├── chapter_sft_grpo.tex         # original draft (kept for diff)
├── data_generation/             # Stage 0: build the thinking corpus
└── training/
    ├── common/                  # shared action-format and prompting code
    ├── sft/                     # Stage I: supervised fine-tuning
    └── grpo/                    # Stage II: GRPO with constrained reward
```

## Pipeline

```
egraph traces  ─► data_generation/  ─► thinking corpus (jsonl)
                                              │
                                              ▼
                                       training/sft/   ─► SFT model (cot / nocot)
                                              │
                                              ▼
                                       training/grpo/  ─► trained policy
```

Soundness is structural: every action the policy can emit is a rule
application drawn from the existing compiler's rule grammar, and every
rule in that grammar is a proven equational identity, so there is no
separate verifier in the loop.

## Stage 0: data generation

Pairs each step of an equality-saturation trace with a synthesised
reasoning chain so the supervised target carries both a decision and the
why behind it.

* **Entry point:** `data_generation/main.py`
* **Generators:**
  - `cot_generator_rationalization.py` — feeds the model the ground-truth
    action and asks it to justify the choice (used for the bulk of the
    corpus).
  - `cot_generator_rejection.py` — feeds only the expression, draws
    candidate chains, and keeps those whose extracted decision matches
    the ground truth (smaller high-confidence subset).
* **System prompts:** `data_generation/prompts/` (rule-name list,
  node-type vocabulary, four-step template).
* **Detailed parameter reference:** `data_generation/USAGE_GUIDE.md`.
* **Example shipped corpus:**
  `data_generation/thinking_benchmarks_dataset_openrouter.cleaned.jsonl`.

## Stage I: SFT

Fine-tunes the base model on the thinking corpus with a LoRA adapter
until the policy reliably emits parseable, applicable actions in the
expected chat format. We train **two** SFT variants from the same corpus,
one per downstream GRPO reasoning channel:

| Variant   | Assistant target                              | Used by               |
|-----------|-----------------------------------------------|-----------------------|
| cot-SFT   | `<think>...</think>` reasoning + `Action: N`  | cot-GRPO (v1, v2)     |
| nocot-SFT | `Action: N` only                              | nocot-GRPO (v1)       |

* **Data preparation:** `training/sft/prepare_data.py` (toggle the
  reasoning span via `--include_cot` / `--no_include_cot`).
* **Training:** `training/sft/train.py` (Unsloth + TRL `SFTTrainer`,
  LoRA `r=16, α=16, dropout=0`, single epoch).
* **Adapter merge for downstream loading:**
  `training/sft/merge_adapter.py`.
* **Smoke test on a checkpoint:** `training/sft/test_sft_model.py`.

## Stage II: GRPO

Sharpens the SFT-trained policy against an FHE-cost reward, with a
constrained Lagrangian over format and validity.

* **Data preparation:** `training/grpo/prepare_data.py` (also handles
  prompt-construction restrictions: candidate cap, identity-rule filter,
  shallow target preview).
* **Training:** `training/grpo/train.py` (TRL `GRPOTrainer` + co-resident
  vLLM, LoRA `r=32, α=64, dropout=0.05`, default `N=16` rollouts/prompt).
* **Reward implementation:** `training/grpo/rewards.py`.
* **Reward variants:**
  - `pipeline/constrained_advantage.py` — v1 (signed cost delta).
  - `pipeline/constrained_advantage_v2.py` — v2-structural (4-axis
    decomposition: cost / mul-depth / rotations / vec-ratio).
* **Lagrangian dual ascent:** `pipeline/lagrangian.py`.
* **AST + cost utilities:** `expr_utils.py` (rule application, cost
  weights, action-triple parsing).
* **Common action format and parser:**
  `training/common/action_formats.py` (accepts bare integer,
  `Action: N` keyword, and trailing-integer fallback).
* **Inference loop on a benchmark suite:**
  `training/grpo/test_grpo_opt_loop.py` (iteratively applies the trained
  policy until convergence, records the final expression and cost
  delta).
* **Single-step smoke test:** `training/grpo/test_grpo_model.py`.

## Variants we trained

The 2×2 design space (reasoning channel × reward shape) is described in
the chapter. Three of four cells trained stably; one collapsed:

| Variant     | Outcome                       |
|-------------|-------------------------------|
| nocot-v1    | stable; cheapest to serve     |
| cot-v1      | stable; longer rollouts       |
| cot-v2      | stable; structural reward usable |
| nocot-v2    | training collapse (degenerate group variance) |

See the chapter §6 (*Variants: Reasoning Channel and Reward Shape*) for
the failure analysis on `nocot-v2`.

## Key dependencies

Each stage has its own `requirements.txt`:

* `data_generation/requirements.txt` — LangChain, LiteLLM, OpenRouter
  client.
* `training/sft/requirements.txt` — Unsloth, TRL, transformers, PEFT.
* `training/grpo/requirements.txt` — same plus vLLM for rollout
  generation.

## Where the numbers live

The chapter intentionally keeps only **load-bearing** hyperparameter
values. Concrete values for the rest (effective batch size, learning
rate, warmup, optimiser, step counts, the Lagrangian constants
`η`, `λ_max`, `τ_v`, `τ_f`, the reward-formula coefficients
`w_appl`, `w_imp`, `w_inv`, etc.) live in the **evaluation chapter**.
For the artefact run the values are also in the corresponding
`adapter_config.json` and `trainer_state.json` files inside each
`outputs_*/checkpoint-*/` directory.

## Reading order

1. **Chapter** — `chapter_sft_grpo_v3.tex` (design rationale).
2. **Data generation entry** — `data_generation/USAGE_GUIDE.md`.
3. **SFT entry** — `training/sft/train.py`.
4. **GRPO entry** — `training/grpo/train.py`.
5. **Inference loop** — `training/grpo/test_grpo_opt_loop.py`.
