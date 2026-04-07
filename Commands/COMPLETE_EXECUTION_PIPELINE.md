================================================================================
COMPLETE EXECUTION PIPELINE — FHE-RL OPTIMIZATION EXPERIMENTS
================================================================================
Date: March 3, 2026
Status: COMPREHENSIVE WORKFLOW WITH ALL PHASES

================================================================================
📋 PIPELINE OVERVIEW
================================================================================

This pipeline runs 9 major experiment sequences with 40+ individual steps,
tracking metrics and artifacts at each stage. The goal is to find the optimal
configuration for FHE-RL optimization combining:
  - CoT vs no-CoT prompts
  - SFT alignment and fine-tuning
  - Indexed action selection
  - Constrained rewards with Lagrangian adaptation
  - Stability improvements

Final output: Best configuration ready for production GRPO training.

================================================================================
🗂️ ARTIFACT ORGANIZATION
================================================================================

All outputs will be saved in training/grpo/artifacts_*/ folders:

artifacts_cod/
  ├── sft_model/                    # SFT baseline (CoT)
  ├── grpo_outputs_round1/          # Initial GRPO (CoT)
  └── evaluation_metrics_round1.json

artifacts_nocod/
  ├── sft_model/                    # SFT fine-tuned for no-CoT
  ├── grpo_outputs_round1/          # Initial GRPO (no-CoT)
  ├── grpo_outputs_round2/          # Re-trained GRPO (no-CoT, post-finetune)
  ├── sft_finetuned/                # Optional SFT fine-tune (if needed)
  └── evaluation_metrics_*.json

artifacts_indexed/
  ├── sft_model/                    # SFT re-trained on indexed data
  ├── grpo_outputs_sanity_check/    # Indexed action sanity test
  ├── grpo_outputs_round1/          # Full indexed GRPO training
  └── evaluation_metrics_*.json

artifacts_constrained/
  ├── grpo_outputs_scalarized/      # Scalarized advantages (no Lagrangian)
  └── evaluation_metrics_*.json

artifacts_indexed_constrained/
  ├── grpo_outputs_scalarized_lagrangian/  # With Lagrangian adaptation
  └── evaluation_metrics_*.json

backup_models/
  ├── baseline_sft_cod.pt           # Saved before any changes
  ├── baseline_sft_nocod.pt         # Saved before any changes
  └── all_intermediate_checkpoints/

comparison_results/
  ├── metrics_all_runs.csv
  ├── best_config.json              # TRACKED throughout pipeline
  └── final_comparison_report.txt

================================================================================
PIPELINE EXECUTION PHASES
================================================================================

PHASE A: BASELINE COMPARISION (CoT vs no-CoT)
  └─ A1: Prepare no-CoT GRPO data
  └─ A2: Train no-CoT GRPO (on original SFT)
  └─ A3: Train CoT GRPO (baseline)
  └─ A4: Evaluate & compare both

PHASE B: FINE-TUNING (no-CoT SFT improvement)
  └─ B1: Diagnose no-CoT SFT alignment (Phase 2)
  └─ B2: Fine-tune no-CoT SFT if needed
  └─ B3: Re-train no-CoT GRPO from fine-tuned SFT
  └─ B4: Evaluate improvement

PHASE C: INDEXED ACTION MODE (Fix node confusion)
  └─ C1: Run indexed action sanity check
  └─ C2: Train SFT on indexed data
  └─ C3: Train GRPO with indexed prompts
  └─ C4: Evaluate indexed mode

PHASE D: SCALING & VALIDATION
  └─ D1: Prepare more SFT training data (if needed)
  └─ D2: Validate scaling behavior

PHASE E: SCALARIZED REWARDS (Balance constraints)
  └─ E1: Train GRPO with scalarized advantages
  └─ E2: Evaluate constraint balancing

PHASE F: LAGRANGIAN ADAPTATION
  └─ F1: Train GRPO with scalarized + Lagrangian
  └─ F2: Evaluate curriculum learning

PHASE G: STABILITY TESTING
  └─ G1: Test degenerate group filter
  └─ G2: Test KL regularization impact
  └─ G3: Test diversity bonus impact

PHASE H: FINAL COMPARISON & SELECTION
  └─ H1: Run ablation table across all conditions
  └─ H2: Select best configuration
  └─ H3: Document final pipeline

PHASE I: OPTIONAL — PRODUCTION TRAINING
  └─ I1: Train final model with best config
  └─ I2: Full evaluation suite

================================================================================
DETAILED EXECUTION STEPS
================================================================================

PHASE A: BASELINE COMPARISON (CoT vs no-CoT)
─────────────────────────────────────────────

A1: PREPARE NO-COT GRPO DATA
   Location: training/grpo/prepare_data.py
   Config:   slurm_jobs/configs/egraphs_benchmarks_grpo_nocod.conf
   
   Steps:
     1. Set INPUT_JSONL to no-CoT formatted data
     2. Set DATASET_OUT to training/grpo/data/hf_dataset_nocod
     3. Set RUN_PREPARE=1, RUN_TRAIN=0
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     5. Save: data/hf_dataset_nocod → backup_models/
     6. Log: "A1 COMPLETE: no-CoT GRPO data prepared"

   Expected Output:
     ✓ training/grpo/data/hf_dataset_nocod/
     ✓ Metrics: dataset size, token distribution

─

A2: TRAIN NO-COT GRPO (original SFT)
   Location: training/grpo/train.py
   Config:   slurm_jobs/configs/egraphs_benchmarks_grpo_nocod.conf
   
   Steps:
     1. Set POLICY_MODEL = training/sft/artifacts/final_model
     2. Set RUN_PREPARE=0, RUN_TRAIN=1
     3. Set WANDB_RUN_NAME = "nocot_grpo_baseline_v0"
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     5. Monitor: GPU memory, loss curves
     6. Save: Final adapter to artifacts_nocod/grpo_outputs_round1/
     7. Log: "A2 COMPLETE: no-CoT GRPO trained (baseline SFT)"
   
   Expected Output:
     ✓ artifacts_nocod/grpo_outputs_round1/adapter/
     ✓ Metrics: valid rate, cost reduction, convergence
     ✓ WANDB: nocot_grpo_baseline_v0

─

A3: TRAIN COT GRPO (baseline)
   Location: training/grpo/train.py
   Config:   slurm_jobs/configs/egraphs_benchmarks_grpo_cod.conf
   
   Steps:
     1. Set POLICY_MODEL = training/sft/artifacts/final_model
     2. Set RUN_TRAIN=1
     3. Set WANDB_RUN_NAME = "cot_grpo_baseline_v0"
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     5. Monitor: Compare with no-CoT training curves
     6. Save: Final adapter to artifacts_cod/grpo_outputs_round1/
     7. Log: "A3 COMPLETE: CoT GRPO trained (baseline)"
   
   Expected Output:
     ✓ artifacts_cod/grpo_outputs_round1/adapter/
     ✓ Metrics: valid rate, cost reduction, convergence
     ✓ WANDB: cot_grpo_baseline_v0

─

A4: EVALUATE & COMPARE
   Location: training/grpo/ablation_phase7.py (modified for partial runs)
   
   Steps:
     1. Load: artifacts_cod/grpo_outputs_round1/
     2. Load: artifacts_nocod/grpo_outputs_round1/
     3. Run: python training/grpo/ablation_phase7.py
     4. Compute:
         - Valid action rate (%) - higher is better
         - Cost reduction (%) - higher is better
         - Convergence steps - lower is better
         - Inference latency - lower is better
     5. Save: comparison_results/baseline_comparison.json
     6. Decision:
         IF no-CoT valid rate >= CoT rate:
             Mark: "no-CoT performs well, continue"
         ELSE:
             Mark: "CoT is necessary, may skip B phase"
     7. Log: "A4 COMPLETE: Baseline comparison"
   
   Expected Output:
     ✓ comparison_results/baseline_comparison.json
     ✓ Decision point for Phase B

================================================================================

PHASE B: FINE-TUNING (no-CoT SFT improvement)
──────────────────────────────────────────────

B1: DIAGNOSE NO-COT SFT ALIGNMENT
   Location: training/grpo/diagnose_phase2.py
   
   Steps:
     1. Run: python training/grpo/diagnose_phase2.py \
              --model_path training/sft/artifacts/final_model \
              --dataset_path RL/fhe_rl/datasets/fully_random_dataset.txt \
              --max_expressions 50
     2. Analyze output:
         - A% (full triple match)
         - B% (rule only, wrong node/direction)
         - C% (unknown rule)
     3. Decision:
         IF A > 70%:
             Mark: "SFT aligned, skip fine-tune"
             → Jump to A4 completion
         ELIF 30% < A < 70% AND B high:
             Mark: "Node confusion, index mode may help"
             → Continue to B2
         ELSE:
             Mark: "Model hallucinating, mandatory fine-tune"
             → Continue to B2
     4. Save: logs/phase2_diagnosis_nocod.json
     5. Log: "B1 COMPLETE: Alignment diagnosed"

─

B2: FINE-TUNE NO-COT SFT (if needed)
   Location: training/sft/train.py
   Config:   Custom fine-tune config (create)
   
   Steps:
     IF B1 indicates fine-tune NOT needed:
         Mark: "B2 SKIPPED: Alignment already good"
         Jump to B3
     ELSE:
         1. Prepare no-CoT SFT data:
            - Remove <think>...</think> from training data
            - Keep only JSON output format
            - Set max_expressions to 1 epoch
         
         2. Create config: slurm_jobs/configs/egraphs_benchmarks_sft_nocod_finetune.conf
         3. Set:
            - POLICY_MODEL = training/sft/artifacts/final_model
            - NUM_EPOCHS = 1
            - LEARNING_RATE = 1e-5 (low, to avoid catastrophic forgetting)
            - SAVE_DIR = artifacts_nocod/sft_finetuned/
         
         4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_sft.sbatch
         5. Monitor: Loss curves, eval loss (should stay stable)
         6. Save: artifacts_nocod/sft_finetuned/
         7. Log: "B2 COMPLETE: no-CoT SFT fine-tuned"

─

B3: RE-TRAIN NO-COT GRPO (from fine-tuned SFT)
   Location: training/grpo/train.py
   Config:   slurm_jobs/configs/egraphs_benchmarks_grpo_nocod.conf (modified)
   
   Steps:
     IF B2 was skipped:
         1. Set POLICY_MODEL = training/sft/artifacts/final_model
         2. Mark run as: "nocot_grpo_round2_no_sft_finetune"
     ELSE:
         1. Set POLICY_MODEL = artifacts_nocod/sft_finetuned/
         2. Mark run as: "nocot_grpo_round2_with_sft_finetune"
     
     3. Set WANDB_RUN_NAME = above mark
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     5. Monitor: Compare with A2 baseline
     6. Save: artifacts_nocod/grpo_outputs_round2/
     7. Metrics:
         - Valid rate (should improve or stay same)
         - Cost reduction (should improve or stay same)
         - Convergence (should be faster or same)
     8. Log: "B3 COMPLETE: no-CoT GRPO re-trained"

─

B4: EVALUATE IMPROVEMENT
   Location: training/grpo/ablation_phase7.py
   
   Steps:
     1. Load: artifacts_nocod/grpo_outputs_round1/ (A2 baseline)
     2. Load: artifacts_nocod/grpo_outputs_round2/ (B3 re-train)
     3. Compare metrics:
         - ΔValid rate = round2_valid - round1_valid
         - ΔCost reduction = round2_cost - round1_cost
         - ΔConvergence = round1_steps - round2_steps
     4. Decision:
         IF improvement > 5%:
             Mark: "B3 improvement significant, use round2"
             Set: best_nocod = round2
         ELSE:
             Mark: "B3 improvement minimal, use round1"
             Set: best_nocod = round1
     5. Save: comparison_results/b_phase_evaluation.json
     6. Log: "B4 COMPLETE: Improvement evaluated"

================================================================================

PHASE C: INDEXED ACTION MODE (Fix node confusion)
─────────────────────────────────────────────────

C1: RUN INDEXED ACTION SANITY CHECK
   Location: training/grpo/train.py (with indexed prompts)
   Config:   Custom sanity check (small batch)
   
   Steps:
     1. Load: training/grpo/prompts_phase3.py
     2. Prepare: 5-10 test expressions
     3. Set:
         - BATCH_SIZE = 1
         - NUM_GENERATIONS = 2
         - MAX_NEW_TOKENS = 64
         - Use SYSTEM_PROMPT_INDEXED
         - Use USER_PROMPT_TEMPLATE_INDEXED
     
     4. Expected behavior:
         - Model outputs single integer (1, 2, 3, etc.)
         - Integer corresponds to action index
         - No JSON parsing errors
     
     5. Quick test: 30 seconds
     6. Decision:
         IF all outputs are valid integers:
             Mark: "Indexed prompts work, proceed"
             → Continue to C2
         ELSE:
             Mark: "Indexed prompts need adjustment"
             → Debug & fix prompts
     7. Log: "C1 COMPLETE: Sanity check passed/failed"

─

C2: TRAIN SFT ON INDEXED DATA
   Location: training/sft/train.py
   Config:   Custom indexed SFT config
   
   Steps:
     1. Prepare SFT training data:
        - Format: "Expression: ... → Action: 1" (integer only)
        - Remove JSON, remove <think>
        - Create: data/sft_indexed_dataset.jsonl
     
     2. Create config: slurm_jobs/configs/egraphs_benchmarks_sft_indexed.conf
     3. Set:
        - INPUT_DATA = data/sft_indexed_dataset.jsonl
        - NUM_EPOCHS = 3
        - SAVE_DIR = artifacts_indexed/sft_model/
     
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_sft.sbatch
     5. Monitor: Loss curves
     6. Save: artifacts_indexed/sft_model/
     7. Log: "C2 COMPLETE: Indexed SFT trained"

─

C3: TRAIN GRPO WITH INDEXED PROMPTS
   Location: training/grpo/train.py (with prompts_phase3.py integration)
   Config:   slurm_jobs/configs/egraphs_benchmarks_grpo_indexed.conf
   
   Steps:
     1. Create config file (if not exists)
     2. Set:
        - POLICY_MODEL = artifacts_indexed/sft_model/
        - DATASET_OUT = training/grpo/data/hf_dataset_indexed
        - USE_INDEXED_PROMPTS = 1
        - SYSTEM_PROMPT = prompts_phase3.SYSTEM_PROMPT_INDEXED
        - USER_PROMPT_TEMPLATE = prompts_phase3.USER_PROMPT_TEMPLATE_INDEXED
        - Output parser: parse_integer_action()
        - WANDB_RUN_NAME = "indexed_grpo_v0"
     
     3. Modify train.py:
        a. Import from prompts_phase3
        b. Update prompt building logic
        c. Update output parsing (integer instead of JSON)
     
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     5. Monitor:
        - Valid action rate (should be high, no JSON errors)
        - Cost reduction
        - Convergence
     
     6. Save: artifacts_indexed/grpo_outputs_round1/
     7. Log: "C3 COMPLETE: Indexed GRPO trained"

─

C4: EVALUATE INDEXED MODE
   Location: training/grpo/ablation_phase7.py
   
   Steps:
     1. Load: artifacts_indexed/grpo_outputs_round1/
     2. Load: artifacts_nocod/grpo_outputs_round2/ (best no-CoT)
     3. Compare:
        - Valid action rate (indexed should be ≥ 95%)
        - Cost reduction vs no-CoT
        - Node-ID error rate (indexed should have fewer)
     
     4. Decision:
         IF indexed_valid > nocod_valid:
             Mark: "Indexed improves validity"
             Set: best_config_includes_indexing = true
         ELSE:
             Mark: "Indexed doesn't help"
             Set: best_config_includes_indexing = false
     
     5. Save: comparison_results/c_phase_evaluation.json
     6. Log: "C4 COMPLETE: Indexed mode evaluated"

================================================================================

PHASE D: SCALING & VALIDATION
──────────────────────────────

D1: PREPARE MORE SFT TRAINING DATA (optional)
   Location: data_generation/
   
   Steps:
     1. Check current dataset size
     2. IF dataset < 1000 examples:
        a. Generate more expressions
        b. Add to training pool
        c. Re-train SFT on expanded dataset
        d. Re-train GRPO with expanded SFT
     
     3. Else: Mark "D1 SKIPPED: Dataset size sufficient"
     
     4. Save: data/sft_large_dataset.jsonl
     5. Log: "D1 COMPLETE or SKIPPED"

─

D2: VALIDATE SCALING BEHAVIOR
   Location: training/grpo/train.py
   
   Steps:
     1. If D1 expanded dataset:
        a. Train GRPO with expanded SFT weights
        b. Compare vs. original SFT GRPO
        c. Measure: Scaling factor improvement
     
     2. Save: comparison_results/d_phase_scaling.json
     3. Log: "D2 COMPLETE or SKIPPED"

================================================================================

PHASE E: SCALARIZED REWARDS (Balance constraints)
───────────────────────────────────────────────────

E1: TRAIN GRPO WITH SCALARIZED ADVANTAGES
   Location: training/grpo/train.py (with constrained_advantages.py)
   Config:   slurm_jobs/configs/egraphs_benchmarks_grpo_constrained.conf
   
   Steps:
     1. Determine best base model:
        IF best_config_includes_indexing:
            base_policy = artifacts_indexed/sft_model/
        ELSE:
            base_policy = artifacts_nocod/best_sft_model/
     
     2. Create config: egraphs_benchmarks_grpo_constrained.conf
     3. Modify train.py:
        a. Import constrained_advantages
        b. In training loop:
           - Compute cost_improvements
           - Compute validity_violations
           - Compute format_violations
           - Call: compute_scalarized_advantages()
           - Use result as advantage
        
        c. Set lambdas:
           - lambda_r = 1.0 (cost)
           - lambda_validity = 1.0 (validity penalty)
           - lambda_format = 1.0 (format penalty)
     
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     5. Monitor:
        - Valid action rate
        - Cost reduction
        - Constraint violations
     
     6. Save: artifacts_constrained/grpo_outputs_scalarized/
     7. Log: "E1 COMPLETE: Scalarized GRPO trained"

─

E2: EVALUATE CONSTRAINT BALANCING
   Location: training/grpo/ablation_phase7.py
   
   Steps:
     1. Load: artifacts_constrained/grpo_outputs_scalarized/
     2. Load: best from previous phases
     3. Metrics:
        - Valid action rate (should be high)
        - Cost reduction (should still be good)
        - Validity/format violation rates (should be low)
     
     4. Decision:
         IF valid_rate >= 95% AND cost_reduction maintained:
             Mark: "Scalarized approach works"
         ELSE:
             Mark: "Scalarized needs tuning"
     
     5. Save: comparison_results/e_phase_evaluation.json
     6. Log: "E2 COMPLETE: Constraint balancing evaluated"

================================================================================

PHASE F: LAGRANGIAN ADAPTATION
───────────────────────────────

F1: TRAIN GRPO WITH SCALARIZED + LAGRANGIAN
   Location: training/grpo/train.py (with lagrangian_adapter.py)
   Config:   slurm_jobs/configs/egraphs_benchmarks_grpo_constrained.conf
   
   Steps:
     1. Determine best base model (same as E1)
     
     2. Modify train.py:
        a. Import lagrangian_adapter
        b. Initialize: adapter = LagrangianMultiplierAdapter(
             lambda_r=1.0,
             lambda_validity=1.0,
             lambda_format=1.0,
             lr_lambda=0.01,
             validity_threshold=0.05
           )
        
        c. In training loop after each batch:
           - Compute: invalid_count, malformed_count
           - Call: adapter.step(batch_size, invalid_count, malformed_count, iteration)
           - Unpack: state["lambda_validity_norm"], state["lambda_format_norm"]
           - Use in next batch's advantage computation
        
        d. Log lambda evolution: Every 100 batches, save state
     
     3. Expected behavior:
        - Early iterations: lambda_validity high → model learns validity
        - Mid iterations: Balanced tradeoff
        - Late iterations: lambda_validity shrinks → cost dominates
     
     4. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     5. Save: artifacts_indexed_constrained/grpo_outputs_scalarized_lagrangian/
     6. Log: "F1 COMPLETE: Lagrangian GRPO trained"

─

F2: EVALUATE CURRICULUM LEARNING
   Location: training/grpo/ablation_phase7.py
   
   Steps:
     1. Load: artifacts_indexed_constrained/grpo_outputs_scalarized_lagrangian/
     2. Load: artifacts_constrained/grpo_outputs_scalarized/ (no Lagrangian)
     3. Compare:
        - Valid rate improvement
        - Cost improvement
        - Convergence speed (iterations to plateau)
        - Stability (loss curves smoothness)
     
     4. Analyze lambda evolution:
        - Extract and plot: lambda_validity vs iteration
        - Check: Does it follow expected curriculum?
     
     5. Decision:
         IF Lagrangian improves over non-Lagrangian:
             Mark: "Lagrangian helps"
             best_config_use_lagrangian = true
         ELSE:
             Mark: "Lagrangian doesn't help"
             best_config_use_lagrangian = false
     
     6. Save: comparison_results/f_phase_evaluation.json
     7. Log: "F2 COMPLETE: Curriculum learning evaluated"

================================================================================

PHASE G: STABILITY TESTING
───────────────────────────

G1: TEST DEGENERATE GROUP FILTER
   Location: training/grpo/train.py (with stability_additions.py)
   
   Steps:
     1. Take best config from F1
     2. Enable: use_degenerate_filter = True
     3. Monitor:
        - % batches skipped due to degeneracy
        - Training stability (loss variance)
        - Convergence speed
     
     4. Compare with G2, G3 (no filter)
     5. Save: comparison_results/g1_degenerate_filter.json
     6. Log: "G1 COMPLETE: Degenerate filter tested"

─

G2: TEST KL REGULARIZATION
   Location: training/grpo/train.py
   
   Steps:
     1. Take best config from F1
     2. Add KL regularization:
        stability = StabilityManager(
            use_kl_regularization=True,
            beta_kl=0.01
        )
     
     3. In advantage computation:
        kl_penalty = stability.compute_kl_penalty(log_probs_model, log_probs_sft)
        advantage += kl_penalty
     
     4. Monitor:
        - KL divergence from SFT (should be small)
        - Valid rate maintained
        - Cost reduction maintained
     
     5. Save: comparison_results/g2_kl_regularization.json
     6. Log: "G2 COMPLETE: KL regularization tested"

─

G3: TEST DIVERSITY BONUS
   Location: training/grpo/train.py
   
   Steps:
     1. Take best config from F1
     2. Add diversity bonus:
        stability = StabilityManager(
            use_diversity_bonus=True,
            diversity_bonus=0.05,
            diversity_window=3
        )
     
     3. In training loop:
        - Track: rules_used_this_step
        - Call: stability.record_step(rules_used_this_step)
        - In advantage: bonus = stability.compute_diversity_bonus(rule)
        - advantage += bonus
     
     4. Monitor:
        - Rule diversity (# unique rules used)
        - Valid rate maintained
        - Cost reduction maintained
     
     5. Save: comparison_results/g3_diversity_bonus.json
     6. Log: "G3 COMPLETE: Diversity bonus tested"

================================================================================

PHASE H: FINAL COMPARISON & SELECTION
──────────────────────────────────────

H1: RUN ABLATION TABLE ACROSS ALL CONDITIONS
   Location: training/grpo/ablation_phase7.py
   
   Steps:
     1. Collect all artifacts:
        - artifacts_cod/grpo_outputs_round1/
        - artifacts_nocod/grpo_outputs_round2/
        - artifacts_indexed/grpo_outputs_round1/
        - artifacts_constrained/grpo_outputs_scalarized/
        - artifacts_indexed_constrained/grpo_outputs_scalarized_lagrangian/
     
     2. Ensure all have: metrics.json with fields:
        {
          "valid_rate": float,
          "avg_cost_reduction": float,
          "std_cost_reduction": float,
          "convergence_steps": int,
          "avg_latency_ms": float,
          "total_expressions": int
        }
     
     3. Run: python training/grpo/ablation_phase7.py \
              --cod_dir artifacts_cod/grpo_outputs_round1/ \
              --nocod_dir artifacts_nocod/grpo_outputs_round2/ \
              --indexed_dir artifacts_indexed/grpo_outputs_round1/ \
              --constrained_dir artifacts_constrained/grpo_outputs_scalarized/ \
              --output_dir comparison_results/
     
     4. Output:
        ✓ ASCII comparison table (stdout)
        ✓ comparison_results/ablation_results.json
        ✓ comparison_results/ablation_results.csv
     
     5. Log: "H1 COMPLETE: Ablation table generated"

─

H2: SELECT BEST CONFIGURATION
   Location: comparison_results/
   
   Steps:
     1. Analyze ablation table for 4 metrics:
        a. Valid action rate (target: ≥ 95%)
        b. Cost reduction (target: maximize)
        c. Convergence (target: minimize steps)
        d. Latency (target: minimize ms)
     
     2. Scoring:
        IF valid_rate < 95%:
            penalize = -1000 (validity is mandatory)
        ELSE:
            score = (valid_rate/100) × cost_reduction × (1/convergence) × (1/latency)
     
     3. Select condition with highest score
     4. Document in: comparison_results/best_config.json
        {
          "condition_name": "indexed_constrained_lagrangian",
          "artifact_dir": "artifacts_indexed_constrained/grpo_outputs_...",
          "metrics": {...},
          "configuration": {
            "use_indexed": true,
            "use_scalarized": true,
            "use_lagrangian": true,
            "lambda_r": 1.0,
            "lambda_validity": 1.0,
            "lambda_format": 1.0,
            "lr_lambda": 0.01,
            "use_degenerate_filter": true,
            "beta_kl": 0.01,
            "use_diversity_bonus": true
          }
        }
     
     5. Log: "H2 COMPLETE: Best config selected"

─

H3: DOCUMENT FINAL PIPELINE
   Location: comparison_results/final_comparison_report.txt
   
   Steps:
     1. Generate final report with:
        a. All metrics table
        b. Best config details
        c. Key findings:
           - Was CoT necessary?
           - Did indexed help?
           - Did scalarized improve?
           - Did Lagrangian add value?
           - Which stability features helped?
        
        d. Recommendations:
           - What to use in production
           - What to skip
           - Potential improvements
     
     2. Save: comparison_results/final_comparison_report.txt
     3. Log: "H3 COMPLETE: Final report generated"

================================================================================

PHASE I (OPTIONAL): PRODUCTION TRAINING
─────────────────────────────────────────

I1: TRAIN FINAL MODEL WITH BEST CONFIG
   Location: training/grpo/train.py
   Config:   Create production_config.conf
   
   Steps:
     1. Read: comparison_results/best_config.json
     2. Extract: optimal_config parameters
     3. Create config file with all settings
     4. Set:
        - POLICY_MODEL = best base SFT model
        - All feature flags from best_config.json
        - All lambda values
        - All hyperparameters
     
     5. Run: sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
     6. Monitor: Full training run
     7. Save: artifacts_final_production/
     8. Log: "I1 COMPLETE: Production model trained"

─

I2: FULL EVALUATION SUITE
   Location: training/grpo/evaluate_*.py
   
   Steps:
     1. Run Phase 1 evaluation (CoT vs no-CoT on final model)
     2. Run Phase 2 diagnosis (action alignment on final model)
     3. Compute final metrics:
        - Valid rate
        - Cost reduction
        - Convergence speed
        - Inference latency
     
     4. Save: comparison_results/final_evaluation.json
     5. Log: "I2 COMPLETE: Full evaluation finished"

================================================================================
📊 MASTER LOG LOCATIONS
================================================================================

Primary tracking:
  logs/experiment_master_log.txt    ← Append all phase completions

Phase-specific logs:
  logs/phase_a_baseline_comparison.log
  logs/phase_b_fine_tuning.log
  logs/phase_c_indexed_mode.log
  logs/phase_d_scaling.log
  logs/phase_e_scalarized.log
  logs/phase_f_lagrangian.log
  logs/phase_g_stability.log
  logs/phase_h_final_selection.log

Result summaries:
  comparison_results/best_config.json
  comparison_results/ablation_results.csv
  comparison_results/final_comparison_report.txt

Backup:
  backup_models/                    ← Save all intermediate checkpoints

================================================================================
🔑 DECISION CHECKPOINTS
================================================================================

Decision A4: CoT vs no-CoT
  IF no-CoT_valid >= CoT_valid:
      → Continue full pipeline with no-CoT
  ELSE:
      → Can skip B phase, but still continue C-F

Decision B1: SFT fine-tune necessary?
  IF A > 70%:
      → Skip B2, continue with existing SFT
  ELSE:
      → Run B2 fine-tune

Decision C4: Indexed mode worth it?
  IF indexed_valid > nocod_valid:
      → Use indexed in later phases (E-F)
  ELSE:
      → Use no-CoT baseline in later phases

Decision H2: Best config selection
  Weighted scoring on: valid_rate, cost_reduction, convergence, latency
  → Document in best_config.json

================================================================================
⏱️ EXPECTED TIMELINE
================================================================================

Phase A (Baseline):           3-6 hours   (SFT prepared, 2 GRPO trains)
Phase B (Fine-tuning):        2-4 hours   (diagnosis + optional retrain)
Phase C (Indexed):            4-8 hours   (SFT retrain + GRPO)
Phase D (Scaling):            1-2 hours   (optional)
Phase E (Scalarized):         2-4 hours   (GRPO train + eval)
Phase F (Lagrangian):         2-4 hours   (GRPO train + eval)
Phase G (Stability):          3-6 hours   (3x test runs)
Phase H (Comparison):         1-2 hours   (analysis + selection)

TOTAL (A-H):                  18-36 hours (depends on dataset size)
OPTIONAL Phase I:             4-8 hours   (production training)

TOTAL WITH I:                 22-44 hours (can run over multiple days)

================================================================================
✅ CHECKLIST
================================================================================

PHASE A: Baseline Comparison
  [ ] A1: no-CoT GRPO data prepared
  [ ] A2: no-CoT GRPO trained (round 1)
  [ ] A3: CoT GRPO trained (baseline)
  [ ] A4: Baseline comparison complete → Decision A4

PHASE B: Fine-tuning
  [ ] B1: SFT alignment diagnosed → Decision B1
  [ ] B2: no-CoT SFT fine-tuned (optional)
  [ ] B3: no-CoT GRPO re-trained (round 2)
  [ ] B4: Improvement evaluated

PHASE C: Indexed Mode
  [ ] C1: Indexed sanity check passed
  [ ] C2: SFT trained on indexed data
  [ ] C3: GRPO trained with indexed prompts
  [ ] C4: Indexed mode evaluated → Decision C4

PHASE D: Scaling
  [ ] D1: More data prepared (optional)
  [ ] D2: Scaling behavior validated (optional)

PHASE E: Scalarized Rewards
  [ ] E1: Scalarized GRPO trained
  [ ] E2: Constraint balancing evaluated

PHASE F: Lagrangian Adaptation
  [ ] F1: Lagrangian GRPO trained
  [ ] F2: Curriculum learning evaluated

PHASE G: Stability Testing
  [ ] G1: Degenerate filter tested
  [ ] G2: KL regularization tested
  [ ] G3: Diversity bonus tested

PHASE H: Final Comparison
  [ ] H1: Ablation table generated
  [ ] H2: Best config selected → Decision H2
  [ ] H3: Final report generated

PHASE I (Optional): Production
  [ ] I1: Production model trained
  [ ] I2: Full evaluation completed

================================================================================
🚀 HOW TO USE THIS PIPELINE
================================================================================

1. BEFORE STARTING:
   - Review all phases above
   - Prepare datasets
   - Set up configs
   - Create artifact folders

2. FOR EACH PHASE:
   - Read phase section
   - Follow steps exactly
   - Save outputs to specified locations
   - Log completion in master log
   - Check decision point (if any)

3. WHEN RUNNING EXPERIMENTS:
   - Monitor WANDB dashboards
   - Check GPU memory/utilization
   - Verify loss curves are reasonable
   - Save checkpoints regularly

4. IF SOMETHING FAILS:
   - Check logs: logs/phase_*.log
   - Verify artifact paths
   - Re-read decision points
   - Consider skipping optional phases (D, I)

5. AFTER COMPLETION:
   - Review final report
   - Check best_config.json
   - Verify all metrics reasonable
   - Document findings

================================================================================

START DATE: March 3, 2026
PHASE A START TIME: [SCHEDULE THIS]
EXPECTED END: [+18-44 hours]

Good luck with your FHE-RL optimization!

================================================================================
