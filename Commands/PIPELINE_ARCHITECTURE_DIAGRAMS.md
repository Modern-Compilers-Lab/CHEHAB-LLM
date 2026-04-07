# CHEHAB Pipeline: Visual Architecture & Data Flow

**This document provides diagrams and high-level visual summaries of the execution pipeline**

---

## 1. OVERALL PIPELINE FLOW

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CHEHAB EXECUTION PIPELINE (4 PHASES)                     │
└─────────────────────────────────────────────────────────────────────────────┘

                         ┌──────────────────────┐
                         │   SETUP & CHECKS     │
                         │  ✓ Data available    │
                         │  ✓ CR-1 resolved     │
                         │  ✓ CR-2 resolved     │
                         └──────────────┬───────┘
                                        │
                    ┌───────────────────▼──────────────────┐
                    │   PHASE 1: Baseline CoT vs Non-CoT   │
                    │   Duration: ~1 hour                  │
                    │   GPU: 1x A100 or 2x A40             │
                    └───────────────────┬──────────────────┘
                                        │
                    ┌───────────────────▼──────────────────┐
                    │   Decision: Non-CoT won?             │
                    │                                      │
                    │   if YES → Phase 1.6 (SFT refine)   │
                    │   if NO  → Skip Phase 1.6           │
                    └───────────────────┬──────────────────┘
                                        │
                    ┌───────────────────▼──────────────────┐
                    │ PHASE 2: Validate Actions/Indexing   │
                    │ Duration: ~30 mins                   │
                    │ Output: Diagnosis                    │
                    └───────────────────┬──────────────────┘
                                        │
                    ┌───────────────────▼──────────────────┐
                    │ Decision: Issues detected?           │
                    │                                      │
                    │ if YES → Phase 2.2 (indexed retrain)│
                    │ if NO  → Skip Phase 2.2             │
                    └───────────────────┬──────────────────┘
                                        │
        ┌───────────────────┬───────────▼──────────────────┬────────────────────┐
        │                   │                              │                    │
        ▼                   ▼                              ▼                    ▼
  ┌───────────┐      ┌───────────────┐         ┌──────────────────┐   ┌──────────────┐
  │ PHASE 3   │      │ PHASE 3.B     │         │ PHASE 3.C        │   │ PHASE 3.D    │
  │ (Alt)     │      │ Constrained   │         │ Constrained      │   │ Constrained  │
  │ Free-Text │──────│ Fixed Lambda  │─────────│ Lagrangian       │   │ Final        │
  │ Scalar    │      │ Duration: 1hr │         │ Duration: 1 hr   │   │ Aggregation  │
  └───────────┘      └───────────────┘         └──────────────────┘   └──────────────┘
                                                                               │
                                                                    ┌──────────▼──────────┐
                                                                    │  RESULTS            │
                                                                    │ comparison.json     │
                                                                    │ ✓ Pipeline Complete │
                                                                    └─────────────────────┘
```

---

## 2. PHASE 1: CoT vs Non-CoT BASELINE

```
┌─────────────────────────────────────────────────────┐
│         PHASE 1: Baseline CoT vs Non-CoT            │
│              (1 hour + optional 1 hour)             │
└─────────────────────────────────────────────────────┘

        STEP 1.1               STEP 1.2                STEP 1.3
    Prepare Datasets      Train Non-CoT GRPO      Load CoT-GRPO
        ↓                       ↓                        ↓
    ✓ hf_dataset_         ✓ grpo_no_cot_          ✓ Verify path
      no_cot_             baseline_
    ✓ hf_dataset_         ✓ Loss curves
      cot_                shown

        STEP 1.4A          STEP 1.4B              STEP 1.5
    Eval Non-CoT       Eval CoT              Decision Logic
        ↓                   ↓                      ↓
    ✓ exp0 summary    ✓ exp0 summary         ┌─ Valid<0.05?
      (non-CoT)         (CoT)                │  ├─ YES  → INCONCLUSIVE
                                             │  └─ NO   → Compare
                                             │     ├─ Non-CoT wins → PROCEED
                                             │     └─ CoT wins → Use CoT
                                             └─ OUTPUT: WINNER_PROMPT


    ┌─ IF: WINNER_PROMPT = "no_cot" ──────────────────────────┐
    │                                                           │
    │     STEP 1.6A          STEP 1.6B         STEP 1.6C      │
    │  Prepare SFT      Convert JSONL→HF    Train SFT        │
    │                                                           │
    │  ✓ sft_*_json     ✓ hf_sft_no_   ✓ sft_no_cot_      │
    │  ✓ sft_*_indexed    cot_/            final_model       │
    │                                                           │
    │     STEP 1.6D            STEP 1.6E                       │
    │  Train GRPO         Eval Refined                       │
    │  from SFT                                               │
    │                                                           │
    │  ✓ grpo_no_cot_    ✓ exp0 summary    ┌─ Improved? │
    │    from_sft_         (refined)       │  ├─ YES → USE REFINED
    │                                       │  └─ NO  → USE BASE
    │                                       └─ OUTPUT: CHOSEN_MODEL
    └──────────────────────────────────────────────────────────┘
```

---

## 3. PHASE 2: VALIDATION & DIAGNOSIS

```
┌─────────────────────────────────────────────────────┐
│      PHASE 2: Validate Actions & Indexing           │
│              (30 mins + optional 1.5 hrs)           │
└─────────────────────────────────────────────────────┘

        STEP 2.1: Sanity Check (exp2a)
              ↓
        Run diagnosis on CHOSEN_MODEL
              ↓
        Extract DIAGNOSIS field
              ↓
    ┌─────────────────────────────────────────┐
    │ DIAGNOSIS Options:                      │
    │  ├─ NONE (no issues)                    │
    │  ├─ NODE_CONFUSION (invalid actions)    │
    │  ├─ RULE_HALLUCINATION (wrong rules)    │
    │  └─ SEVERE_MISALIGNMENT (both)          │
    └─────────────────────────────────────────┘
              │
    ┌─────────▼─────────────────────────────────────┐
    │ IF DIAGNOSIS = NONE: SKIP Phase 2.2           │
    │ ELSE: PROCEED Phase 2.2 (Indexed Retrain)    │
    └──────────┬──────────────────────────────────────┘
               │
    ┌──────────▼──────────────────┐
    │   STEP 2.2A-E:              │
    │   (If diagnosis != NONE)    │
    │                             │
    │   1. Prepare SFT (indexed)  │
    │   2. Convert JSONL→HF       │
    │   3. Train indexed SFT      │
    │   4. Train indexed GRPO     │
    │   5. Validate (exp2b)       │
    │                             │
    │   Output:                   │
    │   ✓ FINAL_PROMPT="indexed"  │
    │   ✓ CHOSEN_MODEL=(indexed)  │
    └─────────────────────────────┘
```

---

## 4. DATA FORMAT CONVERSION FLOW

```
┌─────────────────────────────────────────────────────────────┐
│       DATA FORMAT CONVERSION CHALLENGE (CR-1)              │
│     This is the critical gap that must be resolved         │
└─────────────────────────────────────────────────────────────┘

    STAGE 1: SFT DATA PREPARATION
    ─────────────────────────────────
    Input: JSONL
    ┌───────────────────────────┐
    │ {                         │
    │   "input": "expr01",      │
    │   "output": {             │
    │     "reasoning": "...",   │
    │     "prediction": {...}   │
    │   }                       │
    │ }                         │
    └───────────────────────────┘
               │ scripts/prepare_sft_data.py
               ▼
    STAGE 2: CONVERSION TO MESSAGES FORMAT
    ──────────────────────────────────────
    Output: JSONL (messages)
    ┌──────────────────────────────────┐
    │ {                                │
    │   "messages": [                  │
    │     {"role": "system", ...},     │
    │     {"role": "user", ...},       │
    │     {"role": "assistant", ...}   │
    │   ]                              │
    │ }                                │
    └──────────────────────────────────┘
               │ scripts/messages_jsonl_to_hf.py (???)
               │ ⚠️  THIS UTILITY MAY BE MISSING
               ▼
    STAGE 3: HF DATASET FORMAT
    ──────────────────────────
    Output: HF DatasetDict
    ┌────────────────────────────────┐
    │ datasets/                      │
    │  ├── train/                    │
    │  │   ├── dataset_info.json     │
    │  │   ├── state.json            │
    │  │   └── ...                   │
    │  └── validation/               │
    │      ├── dataset_info.json     │
    │      ├── state.json            │
    │      └── ...                   │
    └────────────────────────────────┘
               │ training/sft/train.py
               ▼
    STAGE 4: TRAINED SFT MODEL
    ──────────────────────────
    Output: Checkpoint
    ┌──────────────────────────┐
    │ checkpoints/sft_*.../    │
    │  ├── pytorch_model.bin   │
    │  ├── config.json         │
    │  ├── tokenizer.model     │
    │  └── adapter_config.json │
    └──────────────────────────┘
               │ training/grpo/train.py (--policy_model)
               ▼
    STAGE 5: GRPO TRAINING
    ─────────────────────
    Output: GRPO Checkpoint
    ┌──────────────────────────┐
    │ checkpoints/grpo_...../  │
    │  ├── pytorch_model.bin   │
    │  ├── config.json         │
    │  ├── tokenizer.model     │
    │  └── training_args.bin   │
    └──────────────────────────┘

    🔴 MISSING LINK: Stage 2 → Stage 3
    Need to create or verify:
    scripts/messages_jsonl_to_hf.py
```

---

## 5. DECISION FLOW

```
┌────────────────────────────────────┐
│    PHASE 1: DECISION LOGIC         │
└────────────────────────────────────┘

    Get metrics from both models:
    • Non-CoT valid_action_rate: X
    • CoT valid_action_rate: Y
    • Non-CoT cost_improvement: A
    • CoT cost_improvement: B

                  ↓

    ┌─────────────────────────────────────────────────┐
    │ Decision Logic:                                 │
    │                                                 │
    │ if |X - Y| < 0.05 AND |A - B| < 0.02:         │
    │    → INCONCLUSIVE_DEFAULT_COT                   │
    │    → Use CoT                                    │
    │                                                 │
    │ else if X ≥ Y AND A ≥ B AND (X > Y OR A > B): │
    │    → NON_COT_WINS                              │
    │    → Use Non-CoT                               │
    │    → OPTIONALLY refine via SFT (Phase 1.6)    │
    │                                                 │
    │ else:                                           │
    │    → COT_WINS                                   │
    │    → Use CoT                                    │
    │    → SKIP Phase 1.6 (SFT refinement)          │
    └─────────────────────────────────────────────────┘

                  ↓

    Output: results_summary/step1_choice.env
    ├── STEP1_DECISION=NON_COT_WINS
    ├── WINNER_PROMPT=no_cot
    └── CHOSEN_MODEL=checkpoints/grpo_no_cot_baseline_*/final_model


┌────────────────────────────────────┐
│  PHASE 2: DIAGNOSIS ROUTING        │
└────────────────────────────────────┘

    Run exp2a_sanity_current.py on CHOSEN_MODEL
                  ↓
    Extract DIAGNOSIS from summary:
    • A_full_match_rate
    • B_rule_name_only_rate
    • C_no_match_rate
    • diagnosis (NONE | NODE_CONFUSION | ...)

                  ↓

    ┌─────────────────────────────────────┐
    │ if DIAGNOSIS in [NONE, UNKNOWN]:    │
    │    → No further action needed       │
    │    → Proceed to Phase 3             │
    │                                     │
    │ else if DIAGNOSIS in [              │
    │    NODE_CONFUSION,                  │
    │    RULE_HALLUCINATION,              │
    │    SEVERE_MISALIGNMENT              │
    │ ]:                                  │
    │    → INDEXED RETRAIN RECOMMENDED    │
    │    → Proceed to Phase 2.2           │
    │    → Prepare indexed SFT            │
    │    → Train indexed GRPO             │
    └─────────────────────────────────────┘

                  ↓

    Output: results_summary/step2_route.env
    ├── DIAGNOSIS=NODE_CONFUSION
    └── DO_INDEXED_RETRAIN=1
```

---

## 6. CONSTRAINED REWARD ARCHITECTURE

```
┌────────────────────────────────────────────────────┐
│     PHASE 3 & 4: Constrained Reward Formulation   │
└────────────────────────────────────────────────────┘

    Unconstrained Reward (Phases 1-2):
    R(action) = cost_improvement(action)

                    ↓↓↓

    Scalarized Reward (Phase 3 - Fixed Lambda):
    R(action) = λ_reward × cost_improvement(action)
                - λ_validity × validity_violation(action)
                - λ_format × format_violation(action)

    Where:
    • λ_reward = 0.7      (desired: high cost improvement)
    • λ_validity = 0.2    (constrain: valid actions)
    • λ_format = 0.1      (constrain: parseable output)

                    ↓↓↓

    Lagrangian Reward (Phase 4 - Adaptive):
    R(action) = λ_reward × cost_improvement(action)
                - λ_validity(t) × validity_violation(action)
                - λ_format(t) × format_violation(action)

    Where λ values are UPDATED per step based on:
    • current validity constraint violation
    • current format constraint violation
    • Lagrange multiplier learning rate (0.01)

    Update rule (post-step):
    λ_validity(t+1) = λ_validity(t) + η × (violation - threshold)
    λ_format(t+1) = λ_format(t) + η × (violation - threshold)


    ┌────────────────────────────────┐
    │ Output Comparison (Phase 5):    │
    │                                │
    │ Phase 3: Fixed λ               │
    │ └─ valid_action_rate           │
    │ └─ mean_cost_improvement       │
    │ └─ λ_reward=0.7 (static)       │
    │                                │
    │ Phase 4: Lagrangian λ(t)       │
    │ └─ valid_action_rate           │
    │ └─ mean_cost_improvement       │
    │ └─ λ_reward(final) (adaptive)  │
    │                                │
    │ Question: Does adaptation      │
    │ improve both objectives?       │
    └────────────────────────────────┘
```

---

## 7. FOLDER STRUCTURE

```
a:\chehab/
│
├── README.md                          ← Project overview
├── PIPELINE_ANALYSIS_AND_CORRECTIONS.md  ← Technical analysis (THIS)
├── CORRECTED_EXECUTION_GUIDE.md       ← Step-by-step guide
├── IMPLEMENTATION_CHECKLIST.md        ← Fix tracking
├── PRE_EXECUTION_CHECKLIST.md         ← Quick checks before running
│
├── training/
│   ├── grpo/                          ← GRPO training
│   │   ├── train.py                   ✓
│   │   ├── prepare_data.py            ✓
│   │   ├── prompts.py                 ✓
│   │   ├── rewards.py                 ✓
│   │   └── data/                      (will be created)
│   │
│   └── sft/                           ← SFT training
│       ├── train.py                   ✓
│       ├── prepare_data.py            ✓
│       ├── prompts.py                 ✓
│       └── data/                      (will be created)
│
├── scripts/                           ← Evaluation & utilities
│   ├── exp0_test_grpo_baseline.py     ✓
│   ├── exp1_cot_vs_no_cot.py          ✓
│   ├── exp2a_sanity_current.py        ✓
│   ├── exp2b_sanity_indexed.py        ✓
│   ├── run_constrained_grpo.py        ✓
│   ├── build_comparison.py            ✓
│   ├── prepare_sft_data.py            ✓
│   ├── prepare_grpo_dataset.py        ✓
│   ├── messages_jsonl_to_hf.py        ❌ (MISSING or unconfirmed)
│   └── orchestrate_modular_pipeline.py ✓
│
├── slurm_jobs/                        ← SLURM job management
│   ├── jobs/
│   │   ├── exp0_test_grpo_baseline.sbatch       ✓
│   │   ├── egraphs_benchmarks_grpo.sbatch       ✓
│   │   ├── run_constrained_grpo.sbatch          ✓
│   │   └── ...
│   │
│   ├── scripts/job_specific/
│   │   ├── exp0_test_grpo_baseline.sh           ✓
│   │   ├── egraphs_benchmarks_grpo.sh           ✓
│   │   ├── run_constrained_grpo.sh              ✓
│   │   └── ...
│   │
│   └── data/
│       └── thinking_benchmarks_dataset_openrouter.jsonl  (required)
│
├── checkpoints/                       ← Trained models (will be created)
│   ├── sft_*/
│   ├── grpo_*/
│   └── ...
│
├── experiments/                       ← Evaluation results (will be created)
│   ├── exp0_grpo_baseline/run_*/summary.json
│   ├── exp2a_sanity_current/run_*/summary.json
│   ├── exp2b_sanity_indexed/run_*/summary.json
│   ├── exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json
│   └── exp3_constrained_grpo_lagrangian/run_*/final_metrics.json
│
├── results_summary/                   ← Final outputs (will be created)
│   ├── step1_choice.env
│   ├── step2_route.env
│   └── comparison.json
│
└── logs/                              ← Job logs (will be created)
    └── ...
```

---

## 8. EXECUTION TIME WATERFALL

```
Hours:  0        1        2        3        4        5        6        7        8
        │────────│────────│────────│────────│────────│────────│────────│────────│

Phase 1 │◆◆◆◆◆◆ (60 min)                                                      │
        │  Prepare (5) │ Train non-CoT (20) │ Load CoT (1) │ Eval (20) │ Decide (14) │

Phase 1.6 (if non-CoT wins)
        │                                   ◆◆◆◆◆◆ (60 min)                        │
        │                                   │ Prep (10) │ Train SFT (20) │ Train GRPO (20) │

Phase 2 │                                                   ◆◆◆ (30 min)          │
        │                                                   │ Diagnose (20) │ Route (10) │

Phase 2.2 (if diagnosis != NONE)
        │                                                               ◆◆◆◆◆◆ (90 min)  │
        │                                                               │ Prep (10) │ Train SFT (30) │ Train GRPO (35) │ Val (15) │

Phase 3 │                                                                           ◆◆◆◆◆◆ (60 min)
        │                                                                           │ Prep (10) │ Train (50) │

Phase 4 │                                                                                       ◆◆◆◆◆◆ (60 min)
        │                                                                                       │ Train (50) │

Final   │                                                                                                   ◆ (5 min)
        │                                                                                                   │ Aggregate │

Either path:
┌─ Minimal (skip optional): 3-4 hours
│  └─ Phases 1,2,3,4 only (no 1.6, no 2.2)
│
└─ Full (all branches): 5-8 hours
   └─ Phases 1,1.6,2,2.2,3,4
```

---

## 9. CRITICAL DEPENDENCY GRAPH

```
┌────────────────────────────────┐
│   External Inputs              │
├────────────────────────────────┤
│ • GRPO_TRAIN_JSONL             │
│ • BENCHMARKS.txt               │
│ • Existing CoT-GRPO checkpoint │
└────────────────────────────────┘
          │          │                  │
          ▼          ▼                  ▼
    ┌─────────┐  ┌────────┐      ┌──────────────┐
    │Prepare  │  │Compare │      │  Load CoT    │
    │GRPO     │  │Models  │      │  Model       │
    │Dataset  │  │        │      │  (from HPC)  │
    └────┬────┘  └───┬────┘      └──────┬───────┘
         │           │                   │
         ├───────────┴───────────────────┤
         │                               │
         ▼                               ▼
    ┌──────────────┐         ┌───────────────────┐
    │Train non-CoT │         │Evaluate both      │  ← Phase 1.4
    │GRPO          │         │models             │
    └────┬─────────┘         └────────┬──────────┘
         │                            │
         └────────────┬───────────────┘
                      │
                      ▼
            ┌──────────────────┐
            │Decision: Winner?  │   ← Phase 1.5
            │(CoT vs Non-CoT)  │
            └────┬──────────┬──┘
                 │          │
         non-CoT │          │ CoT
                 ▼          ▼
         ┌─────────────┐ ┌──────────┐
         │Phase 1.6    │ │Phase 2   │
         │(SFT refine) │ │(Diagnose)│
         │optional     │ │          │
         └──────┬──────┘ └────┬─────┘
                │             │
                └──────┬──────┘
                       │
                       ▼
            ┌──────────────────────┐
            │Phase 2: Run exp2a    │
            │(Sanity check)        │
            └────┬─────────────┬───┘
                 │             │
         issues? │             │ no issues
                 ▼             ▼
         ┌─────────────┐ ┌──────────┐
         │Phase 2.2    │ │Phase 3   │
         │(Indexed     │ │(Fixed    │
         │ retrain)    │ │ lambda)  │
         │optional     │ │          │
         └──────┬──────┘ └────┬─────┘
                │             │
                └──────┬──────┘
                       │
                       ▼
            ┌──────────────────────┐
            │Phase 4: Lagrangian   │
            │(Adaptive lambda)     │
            └────────┬─────────────┘
                     │
                     ▼
            ┌──────────────────────┐
            │Final: Aggregation    │
            │(build_comparison)    │
            └──────────────────────┘

⚠️ BLOCKING DEPENDENCIES:
   • CR-1 (SFT format) blocks Phase 1.6 and Phase 2.2
   • CR-2 (modes) blocks Phase 3/4 and Final aggregation
```

---

## 10. QUICK REFERENCE: FILE I/O

```
┌─────────────────────────────────────────────────────────┐
│              INPUT / OUTPUT FILES                       │
└─────────────────────────────────────────────────────────┘

PHASE 1: BASELINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 1.1 (Prepare)
  Input:  slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl
  Output: training/grpo/data/hf_dataset_no_cot_*/
          training/grpo/data/hf_dataset_cot_*/

Step 1.2 (Train non-CoT)
  Input:  training/grpo/data/hf_dataset_no_cot_*/
  Output: checkpoints/grpo_no_cot_baseline_*/final_model/

Step 1.3 (Load CoT)
  Input:  checkpoints/<your_cot_run_name>/final_model/
  Output: (verify only)

Step 1.4 (Evaluate)
  Input:  checkpoints/grpo_no_cot_baseline_*/final_model/
          checkpoints/<your_cot_run_name>/final_model/
          RL/fhe_rl/datasets/benchmarks.txt
  Output: experiments/exp0_grpo_baseline/run_*/summary.json (2 entries)

Step 1.5 (Decision)
  Input:  experiments/exp0_grpo_baseline/run_*/summary.json (2 entries)
  Output: results_summary/step1_choice.env

Step 1.6 (Optional SFT refine)
  Input:  slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl
  Output: checkpoints/sft_no_cot_refine_*/final_model/
          checkpoints/grpo_no_cot_from_sft_*/final_model/
          experiments/exp0_grpo_baseline/run_*/summary.json (3rd entry)

PHASE 2: VALIDATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Step 2.1 (Sanity check - exp2a)
  Input:  $CHOSEN_MODEL/
          RL/fhe_rl/datasets/benchmarks.txt
  Output: experiments/exp2a_sanity_current/run_*/summary.json

Step 2.2 (Optional indexed retrain)
  Input:  slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl
  Output: checkpoints/sft_indexed_*/final_model/
          checkpoints/grpo_indexed_*/final_model/
          experiments/exp2b_sanity_indexed/run_*/summary.json

PHASE 3: CONSTRAINED FIXED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  $CHOSEN_MODEL/
        training/grpo/data/hf_dataset_constrained_*/
Output: experiments/exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json

PHASE 4: CONSTRAINED LAGRANGIAN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  $CHOSEN_MODEL/
        training/grpo/data/hf_dataset_constrained_*/
Output: experiments/exp3_constrained_grpo_lagrangian/run_*/final_metrics.json

FINAL: AGGREGATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input:  experiments/exp0_grpo_baseline/run_*/summary.json
        experiments/exp2a_sanity_current/run_*/summary.json
        experiments/exp2b_sanity_indexed/run_*/summary.json (optional)
        experiments/exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json
        experiments/exp3_constrained_grpo_lagrangian/run_*/final_metrics.json
Output: results_summary/comparison.json
```

---

**Document Version**: 1.0  
**Created**: February 28, 2026
