# CHEHAB GRPO Pipeline: CORRECTED Execution Guide

**Purpose**: Step-by-step execution guide aligned with actual codebase  
**Target Audience**: ML engineers running the full 4-phase pipeline  
**Prerequisites**: HPC access, GPU availability, GRPO/SFT trained models or checkpoints

---

## OVERVIEW

This guide walks through **4 phases** of training and evaluation:

1. **Phase 1**: CoT vs non-CoT baseline GRPO (2-3 hours)
2. **Phase 2**: Validate action/indexing strategy (1-2 hours, conditional)
3. **Phase 3**: Constrained reward with fixed lambda (1 hour)
4. **Phase 4**: Constrained reward with Lagrangian (1 hour)
5. **Final**: Compare all experiments (15 minutes)

**Total Time**: 5-8 hours on GPU cluster

---

## SETUP: Before Any Phase

```bash
# 1. Navigate to repo root
cd a:\chehab

# 2. Create necessary directories
mkdir -p training/grpo/data training/sft/data results_summary experiments logs

# 3. Set environment variables (ADJUST PATHS TO YOUR SYSTEM)
export REPO_ROOT="${PWD}"
export SLURM_SUBMIT_DIR="${REPO_ROOT}/slurm_jobs"

# 4. Define canonical dataset paths
export GRPO_TRAIN_JSONL="${REPO_ROOT}/slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl"
export SFT_RAW_JSONL="${GRPO_TRAIN_JSONL}"  # Same as GRPO for SFT preparation
export BENCHMARKS="${REPO_ROOT}/RL/fhe_rl/datasets/benchmarks.txt"

# 5. Validate files exist
test -f "$GRPO_TRAIN_JSONL" || { echo "ERROR: GRPO JSONL not found: $GRPO_TRAIN_JSONL"; exit 1; }
test -f "$BENCHMARKS" || { echo "ERROR: Benchmarks not found: $BENCHMARKS"; exit 1; }

# 6. Set training parameters
export SEED=42
export N_EVAL=200           # Expressions to evaluate (use 50 for quick test)
export GRPO_EPOCHS=1
export SFT_EPOCHS=1
export TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# 7. Activate conda environment
conda activate chehabEnv
cd "$REPO_ROOT"
```

---

## PHASE 1: CoT vs Non-CoT Baseline GRPO

**Objective**: Compare standard CoT-GRPO with non-CoT-GRPO, decide which prompt style to use downstream

### Step 1.1: Prepare GRPO Training Datasets

```bash
echo "=== Phase 1.1: Preparing GRPO Datasets ==="

# Prepare non-CoT dataset
python training/grpo/prepare_data.py \
  --input "$GRPO_TRAIN_JSONL" \
  --output "training/grpo/data/hf_dataset_no_cot_${TIMESTAMP}" \
  --prompt_type no_cot \
  --overwrite

if [ $? -ne 0 ]; then echo "FAILED: prepare_data.py (no_cot)"; exit 1; fi

# Prepare CoT dataset
python training/grpo/prepare_data.py \
  --input "$GRPO_TRAIN_JSONL" \
  --output "training/grpo/data/hf_dataset_cot_${TIMESTAMP}" \
  --prompt_type cot \
  --overwrite

if [ $? -ne 0 ]; then echo "FAILED: prepare_data.py (cot)"; exit 1; fi

echo "✓ Phase 1.1 Complete: Datasets ready"
```

### Step 1.2: Train Non-CoT GRPO Model

```bash
echo "=== Phase 1.2: Training Non-CoT GRPO ==="

# Train non-CoT GRPO from base model
python training/grpo/train.py \
  --dataset_path "training/grpo/data/hf_dataset_no_cot_${TIMESTAMP}" \
  --policy_model "auto" \
  --prompt_type no_cot \
  --artifact_dir checkpoints \
  --artifact_name final_model \
  --run_name "grpo_no_cot_baseline_${TIMESTAMP}" \
  --epochs "$GRPO_EPOCHS" \
  --output_dir "training/grpo/outputs" \
  --batch_size 4 \
  --grad_accum 2 \
  --learning_rate 2e-5 \
  --max_seq_length 32768 \
  --max_prompt_length 24576 \
  --max_new_tokens 512 \
  --load_in_4bit \
  --seed "$SEED" \
  --report_to none

if [ $? -ne 0 ]; then echo "FAILED: train.py (non-CoT)"; exit 1; fi

export NO_COT_MODEL="${REPO_ROOT}/checkpoints/grpo_no_cot_baseline_${TIMESTAMP}/final_model"
test -d "$NO_COT_MODEL" || { echo "ERROR: Model not found: $NO_COT_MODEL"; exit 1; }

echo "✓ Phase 1.2 Complete: Non-CoT GRPO model ready at $NO_COT_MODEL"
```

### Step 1.3: Load Existing CoT-GRPO Model

**IMPORTANT**: This step assumes you already have a trained CoT-GRPO model from a prior HPC job or checkpoint.

```bash
echo "=== Phase 1.3: Verifying CoT-GRPO Model ==="

# Set path to your existing CoT-GRPO model
# EITHER: From HPC checkpoint (adjust path to your checkpoint directory)
export COT_MODEL="${REPO_ROOT}/checkpoints/<your_cot_grpo_run_name>/final_model"

# OR: Resolve to newest checkpoint
# export COT_MODEL=$(python scripts/resolve_model_path.py --model_path "auto" | grep -i cot | head -n1)

# Validate
if [ ! -d "$COT_MODEL" ]; then
  echo "ERROR: CoT model not found: $COT_MODEL"
  echo "Please set COT_MODEL manually to your existing CoT-GRPO checkpoint"
  exit 1
fi

echo "✓ Phase 1.3 Complete: CoT model verified at $COT_MODEL"
```

### Step 1.4: Evaluate Both Models (Non-CoT and CoT)

**Non-CoT Evaluation:**
```bash
echo "=== Phase 1.4A: Evaluating Non-CoT GRPO ==="

python scripts/exp0_test_grpo_baseline.py \
  --model_path "$NO_COT_MODEL" \
  --prompt_type no_cot \
  --benchmarks "$BENCHMARKS" \
  --n "$N_EVAL" \
  --temperature 0.0 \
  --max_new_tokens 2048

if [ $? -ne 0 ]; then echo "FAILED: exp0 (non-CoT)"; exit 1; fi

export NO_COT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | head -n1)
test -f "$NO_COT_SUM" || { echo "ERROR: Summary not found"; exit 1; }

echo "✓ Non-CoT evaluation complete: $NO_COT_SUM"
cat "$NO_COT_SUM" | python -m json.tool | head -30
```

**CoT Evaluation:**
```bash
echo "=== Phase 1.4B: Evaluating CoT GRPO ==="

python scripts/exp0_test_grpo_baseline.py \
  --model_path "$COT_MODEL" \
  --prompt_type cot \
  --benchmarks "$BENCHMARKS" \
  --n "$N_EVAL" \
  --temperature 0.0 \
  --max_new_tokens 2048

if [ $? -ne 0 ]; then echo "FAILED: exp0 (cot)"; exit 1; fi

export COT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | tail -n +2 | head -n1)
test -f "$COT_SUM" || { echo "ERROR: Summary not found"; exit 1; }

echo "✓ CoT evaluation complete: $COT_SUM"
cat "$COT_SUM" | python -m json.tool | head -30
```

### Step 1.5: Apply Decision Logic

```bash
echo "=== Phase 1.5: Deciding Winner ==="

python - <<'DECISION_LOGIC'
import json
import os

cot_summary = json.load(open(os.environ['COT_SUM']))
noc_summary = json.load(open(os.environ['NO_COT_SUM']))

cot_valid = cot_summary.get('valid_action_rate', 0.0)
noc_valid = noc_summary.get('valid_action_rate', 0.0)
cot_cost = cot_summary.get('mean_cost_improvement_when_valid', 0.0)
noc_cost = noc_summary.get('mean_cost_improvement_when_valid', 0.0)

print(f"\n=== Phase 1 Summary ===")
print(f"CoT Valid Actions: {cot_valid:.4f} | Cost Improvement: {cot_cost:.4f}")
print(f"Non-CoT Valid Actions: {noc_valid:.4f} | Cost Improvement: {noc_cost:.4f}")

# Decision logic
VALIDITY_THRESHOLD = 0.05
COST_THRESHOLD = 0.02

if abs(noc_valid - cot_valid) < VALIDITY_THRESHOLD and abs(noc_cost - cot_cost) < COST_THRESHOLD:
    decision = 'INCONCLUSIVE_DEFAULT_COT'
    winner = 'cot'
elif noc_valid >= cot_valid and noc_cost >= cot_cost:
    decision = 'NON_COT_WINS'
    winner = 'no_cot'
elif noc_valid > cot_valid or noc_cost > cot_cost:
    decision = 'SLIGHT_NON_COT'
    winner = 'no_cot' if noc_valid > cot_valid else 'no_cot'
else:
    decision = 'COT_WINS'
    winner = 'cot'

print(f"\nDecision: {decision}")
print(f"Winner Prompt: {winner}")

# Save decision
decision_env = f"""STEP1_DECISION={decision}
WINNER_PROMPT={winner}
"""
with open('results_summary/step1_choice.env', 'w') as f:
    f.write(decision_env)

print(f"\n✓ Decision saved to results_summary/step1_choice.env")
DECISION_LOGIC

source results_summary/step1_choice.env
if [ "$WINNER_PROMPT" = "no_cot" ]; then
  export CHOSEN_MODEL="$NO_COT_MODEL"
else
  export CHOSEN_MODEL="$COT_MODEL"
fi

echo "FINAL CHOICE:"
echo "  Prompt Type: $WINNER_PROMPT"
echo "  Model: $CHOSEN_MODEL"
echo "  Reason: $STEP1_DECISION"
```

### Step 1.6 (CONDITIONAL): Non-CoT Refinement via SFT

**Only run this if `WINNER_PROMPT = no_cot` AND you want to refine it further.**

```bash
if [ "$WINNER_PROMPT" = "no_cot" ]; then
  echo "=== Phase 1.6: Non-CoT SFT Refinement (Optional) ==="
  
  # Step 1.6a: Prepare SFT datasets (all 4 variants)
  echo "Preparing SFT datasets..."
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"
  
  if [ $? -ne 0 ]; then echo "FAILED: prepare_sft_data.py"; exit 1; fi
  
  # Step 1.6b: Convert sft_no_think_json.jsonl to HF DatasetDict
  # NOTE: Requires scripts/messages_jsonl_to_hf.py (SEE NOTE BELOW)
  echo "Converting SFT data to HF format..."
  
  # CURRENT ISSUE: This utility may not exist. Try one of:
  # Option A: If it exists
  if command -v messages_jsonl_to_hf.py &>/dev/null || [ -f scripts/messages_jsonl_to_hf.py ]; then
    python scripts/messages_jsonl_to_hf.py \
      --input data/processed/sft_no_think_json.jsonl \
      --output "training/sft/data/hf_sft_no_cot_${TIMESTAMP}" \
      --split 0.1 --seed "$SEED" --overwrite
  
  # Option B: If not, use training/sft/prepare_data.py directly
  else
    echo "NOTE: Using training/sft/prepare_data.py as fallback"
    # This expects messages format input; verify data/processed/sft_no_think_json.jsonl has 'messages' field
    python training/sft/prepare_data.py \
      --input data/processed/sft_no_think_json.jsonl \
      --output "training/sft/data/hf_sft_no_cot_${TIMESTAMP}"
  fi
  
  if [ $? -ne 0 ]; then echo "FAILED: SFT data conversion"; exit 1; fi
  
  # Step 1.6c: Train non-CoT SFT
  echo "Training non-CoT SFT model..."
  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_no_cot_${TIMESTAMP}" \
    --output_dir "training/sft/outputs" \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "sft_no_cot_refine_${TIMESTAMP}" \
    --epochs "$SFT_EPOCHS" \
    --batch_size 4 \
    --learning_rate 2e-4 \
    --seed "$SEED" \
    --report_to none
  
  if [ $? -ne 0 ]; then echo "FAILED: SFT training (no-CoT)"; exit 1; fi
  
  export SFT_NO_COT_MODEL="checkpoints/sft_no_cot_refine_${TIMESTAMP}/final_model"
  
  # Step 1.6d: Train GRPO from refined non-CoT SFT
  echo "Training GRPO from refined SFT..."
  python training/grpo/train.py \
    --dataset_path "training/grpo/data/hf_dataset_no_cot_${TIMESTAMP}" \
    --policy_model "$SFT_NO_COT_MODEL" \
    --prompt_type no_cot \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "grpo_no_cot_from_sft_${TIMESTAMP}" \
    --epochs "$GRPO_EPOCHS" \
    --batch_size 4 \
    --learning_rate 2e-5 \
    --load_in_4bit \
    --seed "$SEED" \
    --report_to none
  
  if [ $? -ne 0 ]; then echo "FAILED: GRPO train (from SFT)"; exit 1; fi
  
  export NO_COT_SFT_GRPO_MODEL="checkpoints/grpo_no_cot_from_sft_${TIMESTAMP}/final_model"
  
  # Step 1.6e: Evaluate refined non-CoT GRPO
  echo "Evaluating refined non-CoT GRPO..."
  python scripts/exp0_test_grpo_baseline.py \
    --model_path "$NO_COT_SFT_GRPO_MODEL" \
    --prompt_type no_cot \
    --benchmarks "$BENCHMARKS" \
    --n "$N_EVAL" \
    --temperature 0.0
  
  if [ $? -ne 0 ]; then echo "FAILED: exp0 (refined)"; exit 1; fi
  
  export NO_COT_SFT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | tail -n +2 | head -n1)
  
  # Step 1.6f: Compare base vs refined
  python - <<'REFINED_DECISION'
import json, os

base = json.load(open(os.environ['NO_COT_SUM']))
refined = json.load(open(os.environ['NO_COT_SFT_SUM']))

base_v = base.get('valid_action_rate', 0)
refined_v = refined.get('valid_action_rate', 0)
base_c = base.get('mean_cost_improvement_when_valid', 0)
refined_c = refined.get('mean_cost_improvement_when_valid', 0)

use_refined = (refined_v >= base_v) and (refined_c >= base_c) and \
              (refined_v > base_v or refined_c > base_c)

print(f"Base Non-CoT Valid: {base_v:.4f} | Cost: {base_c:.4f}")
print(f"Refined Non-CoT Valid: {refined_v:.4f} | Cost: {refined_c:.4f}")
print(f"Use Refined: {use_refined}")

with open('results_summary/no_cot_refine.env', 'w') as f:
    f.write(f"USE_REFINED_NO_COT={'1' if use_refined else '0'}\n")
REFINED_DECISION
  
  source results_summary/no_cot_refine.env
  if [ "$USE_REFINED_NO_COT" = "1" ]; then
    export CHOSEN_MODEL="$NO_COT_SFT_GRPO_MODEL"
    echo "✓ Using refined non-CoT GRPO model"
  else
    echo "✓ Using base non-CoT GRPO model (refinement did not improve)"
  fi
fi

echo "=== Phase 1 Complete ==="
echo "Chosen Model: $CHOSEN_MODEL"
echo "Chosen Prompt: $WINNER_PROMPT"
```

---

## PHASE 2: Validate Actions and Indexing Strategy

**Objective**: Diagnose if the chosen prompt/model has action validity or output format issues and decide if indexed prompts are needed.

### Step 2.1: Run Sanity Check (Current Prompt)

```bash
echo "=== Phase 2.1: Sanity Check (Current Prompt) ==="

python scripts/exp2a_sanity_current.py \
  --model_path "$CHOSEN_MODEL" \
  --prompt_type "$WINNER_PROMPT" \
  --benchmarks "$BENCHMARKS" \
  --n "$N_EVAL"

if [ $? -ne 0 ]; then echo "FAILED: exp2a"; exit 1; fi

export EXP2A_SUM=$(ls -t experiments/exp2a_sanity_current/run_*/summary*.json | head -n1)
export DIAGNOSIS=$(python -c "import json; d=json.load(open('$EXP2A_SUM')); print(d.get('diagnosis', 'UNKNOWN'))")

echo "✓ Sanity check complete"
echo "Diagnosis: $DIAGNOSIS"
cat "$EXP2A_SUM" | python -m json.tool | head -40
```

### Step 2.2 (CONDITIONAL): Indexed Retrain

**Only run this if diagnosis shows issues (NODE_CONFUSION, RULE_HALLUCINATION, SEVERE_MISALIGNMENT).**

```bash
export DO_INDEXED_RETRAIN=0
export FINAL_PROMPT="$WINNER_PROMPT"

if [ "$DIAGNOSIS" = "NODE_CONFUSION" ] || [ "$DIAGNOSIS" = "RULE_HALLUCINATION" ] || [ "$DIAGNOSIS" = "SEVERE_MISALIGNMENT" ]; then
  echo "=== Phase 2.2: Indexed Retrain Required ==="
  export DO_INDEXED_RETRAIN=1
  
  # Step 2.2a: Prepare all SFT variants
  echo "Preparing SFT datasets..."
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"
  
  if [ $? -ne 0 ]; then echo "FAILED: prepare_sft_data.py"; exit 1; fi
  
  # Step 2.2b: Select indexed variant based on winner prompt
  if [ "$WINNER_PROMPT" = "no_cot" ]; then
    IDX_VARIANT="data/processed/sft_no_think_indexed.jsonl"
  else
    IDX_VARIANT="data/processed/sft_with_think_indexed.jsonl"
  fi
  
  # Step 2.2c: Convert to HF format
  echo "Converting indexed SFT data to HF format..."
  
  # Same conversion issue as Phase 1.6b
  if command -v messages_jsonl_to_hf.py &>/dev/null || [ -f scripts/messages_jsonl_to_hf.py ]; then
    python scripts/messages_jsonl_to_hf.py \
      --input "$IDX_VARIANT" \
      --output "training/sft/data/hf_sft_indexed_${TIMESTAMP}" \
      --split 0.1 --seed "$SEED" --overwrite
  else
    python training/sft/prepare_data.py \
      --input "$IDX_VARIANT" \
      --output "training/sft/data/hf_sft_indexed_${TIMESTAMP}"
  fi
  
  if [ $? -ne 0 ]; then echo "FAILED: indexed data conversion"; exit 1; fi
  
  # Step 2.2d: Train indexed SFT
  echo "Training indexed SFT model..."
  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_indexed_${TIMESTAMP}" \
    --output_dir "training/sft/outputs" \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "sft_indexed_${TIMESTAMP}" \
    --epochs "$SFT_EPOCHS" \
    --batch_size 4 \
    --learning_rate 2e-4 \
    --seed "$SEED" \
    --report_to none
  
  if [ $? -ne 0 ]; then echo "FAILED: SFT training (indexed)"; exit 1; fi
  
  export SFT_INDEXED_MODEL="checkpoints/sft_indexed_${TIMESTAMP}/final_model"
  
  # Step 2.2e: Prepare indexed GRPO dataset
  echo "Preparing indexed GRPO dataset..."
  python training/grpo/prepare_data.py \
    --input "$GRPO_TRAIN_JSONL" \
    --output "training/grpo/data/hf_dataset_indexed_${TIMESTAMP}" \
    --prompt_type indexed \
    --overwrite
  
  if [ $? -ne 0 ]; then echo "FAILED: prepare_data.py (indexed)"; exit 1; fi
  
  # Step 2.2f: Train indexed GRPO
  echo "Training indexed GRPO model..."
  python training/grpo/train.py \
    --dataset_path "training/grpo/data/hf_dataset_indexed_${TIMESTAMP}" \
    --policy_model "$SFT_INDEXED_MODEL" \
    --prompt_type indexed \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "grpo_indexed_${TIMESTAMP}" \
    --epochs "$GRPO_EPOCHS" \
    --batch_size 4 \
    --learning_rate 2e-5 \
    --load_in_4bit \
    --seed "$SEED" \
    --report_to none
  
  if [ $? -ne 0 ]; then echo "FAILED: GRPO training (indexed)"; exit 1; fi
  
  export CHOSEN_MODEL="checkpoints/grpo_indexed_${TIMESTAMP}/final_model"
  export FINAL_PROMPT="indexed"
  
  # Step 2.2g: Validate indexed prompt
  echo "Validating indexed prompt..."
  python scripts/exp2b_sanity_indexed.py \
    --model_path "$CHOSEN_MODEL" \
    --benchmarks "$BENCHMARKS" \
    --n "$N_EVAL"
  
  if [ $? -ne 0 ]; then echo "FAILED: exp2b (non-fatal)"; fi
  
  export EXP2B_SUM=$(ls -t experiments/exp2b_sanity_indexed/run_*/summary*.json | head -n1)
  if [ -f "$EXP2B_SUM" ]; then
    export EXP2B_DECISION=$(python -c "import json; d=json.load(open('$EXP2B_SUM')); print(d.get('decision', 'UNKNOWN'))")
    echo "Indexed Validation Decision: $EXP2B_DECISION"
    if [ "$EXP2B_DECISION" != "INDEXED_PROMPT_WORKS" ]; then
      echo "⚠ WARNING: Indexed prompt did not improve as much as expected"
      echo "Consider reviewing dataset quality or trying other approaches"
    fi
  fi
  
else
  echo "=== Phase 2.2: Diagnosis OK, No Indexed Retrain Needed ==="
  echo "Diagnosis was: $DIAGNOSIS (no issues detected)"
fi

echo "=== Phase 2 Complete ==="
echo "Final Prompt Type: $FINAL_PROMPT"
echo "Final Model: $CHOSEN_MODEL"
```

---

## PHASE 3: Constrained Reward (Fixed Lambda)

**Objective**: Train GRPO with scalarized constrained reward (fixed lambda weights).

```bash
echo "=== Phase 3: Constrained GRPO (Fixed Lambda) ==="

# Step 3.1: Prepare constrained GRPO dataset
echo "Step 3.1: Preparing constrained dataset..."
python scripts/prepare_grpo_dataset.py \
  --input_jsonl "$GRPO_TRAIN_JSONL" \
  --prompt_type "$FINAL_PROMPT" \
  --output_dir "training/grpo/data/hf_dataset_constrained_${TIMESTAMP}" \
  --overwrite

if [ $? -ne 0 ]; then echo "FAILED: prepare_grpo_dataset.py"; exit 1; fi

# Step 3.2: Train constrained GRPO with fixed lambda
echo "Step 3.2: Training constrained GRPO (fixed lambda)..."
python scripts/run_constrained_grpo.py \
  --mode fixed_lambda \
  --model_path "$CHOSEN_MODEL" \
  --dataset_path "training/grpo/data/hf_dataset_constrained_${TIMESTAMP}" \
  --prompt_type "$FINAL_PROMPT" \
  --n_steps 100 \
  --n_eval "$N_EVAL" \
  --learning_rate 5e-5 \
  --batch_size 4 \
  --grad_accum 2 \
  --max_seq_length 32768 \
  --max_new_tokens 512 \
  --lambda_reward 0.7 \
  --lambda_validity 0.2 \
  --lambda_format 0.1 \
  --validity_threshold 0.05 \
  --format_threshold 0.01 \
  --artifact_dir checkpoints \
  --artifact_name final_model \
  --run_name "grpo_constrained_fixed_${TIMESTAMP}" \
  --seed "$SEED" \
  --load_in_4bit \
  --report_to none

if [ $? -ne 0 ]; then echo "FAILED: run_constrained_grpo.py (fixed)"; exit 1; fi

echo "✓ Phase 3 Complete: Fixed lambda model trained"
```

---

## PHASE 4: Constrained Reward with Lagrangian

**Objective**: Train GRPO with constrained reward using Lagrangian multiplier adaptation.

```bash
echo "=== Phase 4: Constrained GRPO (Lagrangian) ==="

python scripts/run_constrained_grpo.py \
  --mode lagrangian \
  --model_path "$CHOSEN_MODEL" \
  --dataset_path "training/grpo/data/hf_dataset_constrained_${TIMESTAMP}" \
  --prompt_type "$FINAL_PROMPT" \
  --n_steps 100 \
  --n_eval "$N_EVAL" \
  --learning_rate 5e-5 \
  --batch_size 4 \
  --grad_accum 2 \
  --max_seq_length 32768 \
  --max_new_tokens 512 \
  --lambda_reward 0.7 \
  --lambda_validity 0.2 \
  --lambda_format 0.1 \
  --lagrange_lr 0.01 \
  --validity_threshold 0.05 \
  --format_threshold 0.01 \
  --artifact_dir checkpoints \
  --artifact_name final_model \
  --run_name "grpo_constrained_lagrange_${TIMESTAMP}" \
  --seed "$SEED" \
  --load_in_4bit \
  --report_to none

if [ $? -ne 0 ]; then echo "FAILED: run_constrained_grpo.py (lagrangian)"; exit 1; fi

echo "✓ Phase 4 Complete: Lagrangian model trained"
```

---

## FINAL PHASE: Global Comparison

**Objective**: Aggregate results from all experiments into a single comparison table.

```bash
echo "=== Final Phase: Building Comparison ==="

python scripts/build_comparison.py

if [ $? -ne 0 ]; then echo "FAILED: build_comparison.py"; exit 1; fi

# Display results
echo ""
echo "=== COMPARISON RESULTS ==="
if [ -f results_summary/comparison.json ]; then
  cat results_summary/comparison.json | python -m json.tool | head -100
  echo "... (truncated)"
fi

echo ""
echo "✓ Pipeline Complete!"
echo "Results saved to results_summary/"
```

---

## EXECUTION MODES

### Mode A: Manual Sequential (Full Control)

Run each phase section above in order, saving terminal output to a log file.

```bash
bash -x phase1.sh 2>&1 | tee logs/phase1.log
bash -x phase2.sh 2>&1 | tee logs/phase2.log
bash -x phase3.sh 2>&1 | tee logs/phase3.log
bash -x phase4.sh 2>&1 | tee logs/phase4.log
bash -x final.sh 2>&1 | tee logs/final.log
```

### Mode B: Orchestrator (Automated)

Use the end-to-end wrapper script if all dependencies are satisfied.

```bash
cd "$REPO_ROOT"
python scripts/orchestrate_modular_pipeline.py \
  --grpo_train_jsonl "$GRPO_TRAIN_JSONL" \
  --sft_train_jsonl "$SFT_RAW_JSONL" \
  --start_model "auto" \
  --base_model "" \
  --benchmarks "$BENCHMARKS" \
  --n_eval "$N_EVAL" \
  --grpo_epochs "$GRPO_EPOCHS" \
  --sft_epochs "$SFT_EPOCHS" \
  --constrained_steps 100 \
  --group_size 4
```

### Mode C: SLURM Batch Jobs

Submit SLURM jobs for long-running phases (training jobs especially).

```bash
# Submit GRPO training
cd "$REPO_ROOT"
INPUT_JSONL="$GRPO_TRAIN_JSONL" \
PROMPT_TYPE="no_cot" \
POLICY_MODEL="$START_MODEL" \
RUN_PREPARE=1 RUN_TRAIN=1 \
sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch

# Submit evaluation (after training job completes)
MODEL_PATH="$NO_COT_MODEL" \
PROMPT_TYPE="no_cot" \
N_EXPRESSIONS="$N_EVAL" \
sbatch slurm_jobs/jobs/exp0_test_grpo_baseline.sbatch
```

**See `HPC_COMMANDS_RUNBOOK.md` Section 4 for detailed SLURM submission examples.**

---

## TROUBLESHOOTING

### Issue: `messages_jsonl_to_hf.py` not found

**Solution**: 

This utility is referenced in the pipeline but may not exist in the repository. **TWO OPTIONS:**

**Option 1 (Recommended)**: 
Create the file. Reference template: `training/sft/prepare_data.py` shows how to create HF DatasetDict with `messages` format.

**Option 2**: 
Modify the pipeline to use `training/sft/prepare_data.py` directly (it consumes a single JSONL with messages field).

### Issue: Constrained GRPO modes unclear

**Check**: Run this diagnostic:
```bash
python scripts/run_constrained_grpo.py --help | grep -A5 "mode\|lagrangian"
```

The output will clarify available modes.

### Issue: Model checkpoint not found after training

**Solution**: 
```bash
# Find where model was saved
find checkpoints -name "final_model" -type d | sort -t- -k3 | tail -5

# Update export variable
export CHOSEN_MODEL="$(find checkpoints -name 'final_model' -type d | sort | tail -1)"
```

### Issue: Out of GPU memory during training

**Solution**: 
Reduce:
- `--batch_size` (from 4 to 2)
- `--grad_accum` (from 2 to 1)
- `--max_new_tokens` (from 512 to 256)
- `--max_seq_length` (from 32768 to 16384)

### Issue: Experiment output directories not created

**Solution**: 
Ensure these exist before running:
```bash
mkdir -p experiments/exp0_grpo_baseline
mkdir -p experiments/exp2a_sanity_current
mkdir -p experiments/exp2b_sanity_indexed
mkdir -p experiments/exp3_constrained_grpo_fixed_lambda
mkdir -p experiments/exp3_constrained_grpo_lagrangian
mkdir -p results_summary
```

---

## OUTPUT STRUCTURE

After completing all phases, your workspace will have:

```
checkpoints/
  ├── grpo_no_cot_baseline_*/
  ├── sft_no_cot_refine_*/        (if Phase 1.6 ran)
  ├── grpo_no_cot_from_sft_*/     (if Phase 1.6 ran)
  ├── sft_indexed_*/              (if Phase 2.2 ran)
  ├── grpo_indexed_*/             (if Phase 2.2 ran)
  ├── grpo_constrained_fixed_*/
  └── grpo_constrained_lagrange_*/

experiments/
  ├── exp0_grpo_baseline/run_*/summary.json
  ├── exp2a_sanity_current/run_*/summary.json
  ├── exp2b_sanity_indexed/run_*/summary.json
  ├── exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json
  └── exp3_constrained_grpo_lagrangian/run_*/final_metrics.json

results_summary/
  ├── step1_choice.env
  ├── no_cot_refine.env             (if Phase 1.6 ran)
  └── comparison.json               (final aggregation)

logs/
  └── (training job logs from SLURM or Python runs)
```

---

## NEXT STEPS

1. **Pre-Execution**: Run with `N_EVAL=10` on a small subset to validate
2. **Execution**: Follow one of the three modes above
3. **Monitoring**: Check logs and experiment summaries as each phase completes
4. **Analysis**: After final phase, analyze `results_summary/comparison.json`
5. **Iteration**: If results unsatisfactory, adjust hyperparameters and re-run specific phases

---

**Document Version**: 1.0  
**Last Updated**: February 28, 2026
**Status**: Aligned with codebase (v1.0)
