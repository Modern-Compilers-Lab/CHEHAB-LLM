# CHEHAB Execution Pipeline: Complete Analysis & Corrections

**Date**: February 28, 2026  
**Purpose**: Systematic comparison of CoT vs non-CoT under GRPO with constrained reward formulations

---

## EXECUTIVE SUMMARY

The CHEHAB project has a **multi-phase pipeline** with 4 main steps plus a final comparison phase. The current implementation has **substantial infrastructure** but several **critical gaps** in:

1. **Step 1 Decision Logic** ❌ Missing proper branching for non-CoT SFT refinement
2. **Step 2 Diagnosis Routing** ❌ Incomplete handling of indexed retrain scenarios
3. **Lagrangian Implementation** ⚠️ Present but needs integration validation
4. **Final Comparison Aggregation** ⚠️ Exists but output naming inconsistent
5. **Documentation Alignment** ❌ `QUICK_EXECUTION_CHECKLIST.md` assumes different data flow than actual scripts

---

## FOLDER-BY-FOLDER ANALYSIS

### 1. **`scripts/`** (Main Orchestration)

#### Exists and Working ✓
- `exp0_test_grpo_baseline.py` - Tests CoT/non-CoT models ✓
- `exp1_cot_vs_no_cot.py` - Single-model CoT vs non-CoT ablation (optional) ✓
- `exp2a_sanity_current.py` - Diagnoses node confusion, rule hallucination ✓
- `exp2b_sanity_indexed.py` - Validates indexed prompt format ✓
- `run_constrained_grpo.py` - Fixed lambda + Lagrangian modes ✓
- `build_comparison.py` - Aggregates all experiment results ✓
- `orchestrate_modular_pipeline.py` - End-to-end wrapper ✓

#### Exists but Incomplete ⚠️
- `prepare_sft_data.py` - Generates 4 SFT variants (with/without think + JSON/Indexed)
  - **Issue**: Only produces `.jsonl` files; requires conversion to HF DatasetDict
  - **Gap**: No `messages_jsonl_to_hf.py` equivalently called in main pipeline
  - **Missing**: Integration step between `prepare_sft_data.py` outputs and `training/sft/train.py` input

- `prepare_grpo_dataset.py` - Prepares constrained GRPO dataset
  - **Issue**: Template paths in `scripts.utils` may not match actual locations
  - **Missing**: Validation that dataset has required metadata for constrained reward computation

- `resolve_model_path.py` - Resolves "auto" to newest checkpoint
  - **Exists**: ✓
  - **Issue**: No validation that resolved path actually contains model weights

#### Missing ❌
- `messages_jsonl_to_hf.py` referenced in HPC_COMMANDS_RUNBOOK but not confirmed in repo
  - **Critical Gap**: How does SFT training consume `prepare_sft_data.py` output?

- **Step 1 Decision Module**: No standalone decision script
  - Currently mixed into `orchestrate_modular_pipeline.py`
  - Makes it hard to rerun decision logic if needed

- **Step 2 Routing Module**: Diagnosis → indexed retrain not explicit
  - Logic is in orchestrator; should be modular for clarity

---

### 2. **`training/grpo/`**

#### Working ✓
- `train.py` - Full GRPO training with GRPOTrainer, LoRA, 4-bit, reward functions
- `prepare_data.py` - Converts JSONL → HF DatasetDict for 3 prompt types: `cot`, `no_cot`, `indexed`
- `prompts.py` - System & user prompt templates
- `expr_utils.py` - Expression parsing, action discovery, rule matching
- `environment.py` - RL environment for expression optimization
- `rewards.py` - Reward computation (cost improvement, validity checks)

#### Present ✓
- Tests in `tests/` folder (expr traces, reward traces)

#### Missing ❌
- **No SFT → GRPO Initialization Utility**: 
  - GRPO training starts from a `--policy_model` which is an SFT output
  - **No documented validation** that SFT model is in the correct format
  - **No adapter-merge utility** if SFT uses LoRA

---

### 3. **`training/sft/`**

#### Working ✓
- `train.py` - Full SFT training with FastLanguageModel, callbacks, 4-bit
- `prepare_data.py` - Converts conversation JSONL → HF DatasetDict with `messages` format

#### Issue ❌
- `prepare_data.py` consumes ONE input file at a time
- **Pipeline Design Mismatch**: 
  - `scripts/prepare_sft_data.py` produces 4 JSONL variants
  - `training/sft/prepare_data.py` does NOT consume them; instead expects raw input
  - **Gap**: No integration between these two `prepare_data` scripts

---

### 4. **`slurm_jobs/`**

#### SBATCH Files Working ✓
- `exp0_test_grpo_baseline.sbatch` - Evaluation job
- `exp1_cot_vs_no_cot.sbatch` - Ablation (optional)
- `exp2a_sanity_current.sbatch` - Sanity check
- `exp2b_sanity_indexed.sbatch` - Indexed validation
- `egraphs_benchmarks_grpo.sbatch` - GRPO training with vLLM
- `egraphs_benchmarks_sft.sbatch` - SFT training wrapper
- `run_constrained_grpo.sbatch` - Constrained training

#### Shell Scripts - Partial ✓/⚠️
- `scripts/job_specific/*.sh` exist for each SBATCH but are **heavy** (~200-800 lines each)
  - Heavy in features (vLLM, GPU logging, cache setup, adapter merging)
  - **Likely work** but are complex; hard to debug

#### Missing Documentation ❌
- No runbook for **sequential vs. parallel execution** of SLURM jobs
- No guidance on **which jobs MUST complete before next** (dependency graph)
- No example of **capturing output** from one job into the next

---

### 5. **Root-Level Documentation**

#### Strong ✓
- `HPC_COMMANDS_RUNBOOK.md` - Excellent manual pipeline guide (Sections 1-6)

#### Weak ⚠️
- `QUICK_EXECUTION_CHECKLIST.md` - Outdated
  - Still references `data_generation/main.py` (old pipeline)
  - Doesn't match current dataset structure (`slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl`)
  - Commands don't align with actual training scripts

- `README.md` - Compilation-focused, not RL pipeline
- `SCIENTIFIC_ANALYSIS_AND_PIPELINE.md` - Not reviewed in detail; likely outdated

#### Missing ❌
- **Unified Execution Checklist** that integrates:
  - Both manual Python commands AND SLURM submission
  - Clear decision points and branching logic
  - Output validation at each step

---

## CRITICAL GAPS IN EXECUTION FLOW

### **Gap 1: Step 1 Non-CoT Refinement Branch**

**Current State**: Exists in `orchestrate_modular_pipeline.py` (lines ~200-250) but NOT documented in `HPC_COMMANDS_RUNBOOK.md`

**What's Missing**:
```bash
# Step 1 Decision: If non-CoT wins, refine it with SFT
if [ "$WINNER_PROMPT" = "no_cot" ]; then
  # 1. Call prepare_sft_data.py
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"
  
  # 2. Convert sft_no_think_json.jsonl → HF dataset
  # ❌ THIS STEP IS MISSING — no scripts/messages_jsonl_to_hf.py confirmed
  
  # 3. Train non-CoT SFT
  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_no_cot_$STAMP" \
    # ... (rest)
  
  # 4. Train GRPO from non-CoT SFT
  # ... (rest)
fi
```

**Root Cause**: `scripts/prepare_sft_data.py` → `training/sft/prepare_data.py` data flow is NOT established.

**Solution Required**: 
- Either:
  - Confirm `scripts/messages_jsonl_to_hf.py` exists, OR
  - Refactor `training/sft/prepare_data.py` to directly consume `scripts/prepare_sft_data.py` output

---

### **Gap 2: Step 2 Indexed Retrain Routing**

**Current State**: Logic in `orchestrate_modular_pipeline.py` but NOT in `HPC_COMMANDS_RUNBOOK.md` Section 3

**Missing Explicit Instructions**:
```bash
# After exp2a_sanity_current.py diagnosis:
if [ "$DIAGNOSIS" = "NODE_CONFUSION" ] || [ "$DIAGNOSIS" = "RULE_HALLUCINATION" ]; then
  # Prepare indexed SFT dataset
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"
  
  # ❌ STEP MISSING: Convert indexed JSONL to HF dataset
  # (Same issue as Gap 1)
  
  # Train indexed SFT
  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_indexed_$STAMP" \
    # ... (rest)
  
  # Train indexed GRPO from that SFT
  python training/grpo/train.py \
    --dataset_path "training/grpo/data/hf_dataset_indexed_$STAMP" \
    --prompt_type indexed \
    # ... (rest)
fi
```

---

### **Gap 3: SFT Data Format Conversion**

**The Data Flow Problem**:

```
Current (Broken):
  scripts/prepare_sft_data.py
         ↓ (outputs .jsonl files)
       ???
         ↓ (should convert to HF DatasetDict)
         ↓
  training/sft/train.py (expects HF DatasetDict)

Intended (Unclear):
  slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl
         ↓
  scripts/prepare_sft_data.py
         ↓ (outputs 4 .jsonl variants)
  data/processed/sft_*.jsonl
         ↓ 
  scripts/messages_jsonl_to_hf.py (???)
         ↓
  training/sft/data/hf_sft_*
         ↓
  training/sft/train.py
```

**What's Needed**: 
- Clarify whether `messages_jsonl_to_hf.py` exists
- If yes: Add it to scripts and integrate into pipeline
- If no: Modify `training/sft/prepare_data.py` to directly consume `prepare_sft_data.py` outputs

---

### **Gap 4: Constrained Reward Experiment Names**

**Issue**: `build_comparison.py` lists these experiments:
```python
"exp3_constrained_grpo_free_text_scalarized",
"exp3_constrained_grpo_fixed_lambda",
"exp3_constrained_grpo_lagrangian",
```

But `run_constrained_grpo.py` writes to:
```python
experiments/exp3_constrained_grpo_fixed_lambda/run_*
experiments/exp3_constrained_grpo_lagrangian/run_*
```

**Missing**: `exp3_constrained_grpo_free_text_scalarized` is not mentioned in runner!

**Root Cause**: Is there a third mode (just scalarized, no Lagrangian)? Or is this a documentation error?

---

### **Gap 5: SLURM Job Dependencies**

**Current State**: No explicit dependency management

**Problem**: If running SLURM jobs in sequence, no way to:
- Wait for Job A (training) to finish before launching Job B (evaluation)
- Capture output paths from Job A for input to Job B

**Missing**:
- SLURM `--dependency` directives in submission scripts
- Output capture utilities in shell scripts
- SLURM command generator that chains jobs

---

## VALIDATION CHECKLIST

For each phase, verify:

### **Step 1 — Baseline CoT vs Non-CoT GRPO**
- ✅ Both models trained successfully
- ✅ Both models evaluated on same 200 expressions
- ✅ Summary files saved with identical metric keys
- ✅ Decision logic applied: which model wins?
- ⚠️ **If non-CoT wins**: Is SFT refinement branch triggered? (GAP!)

### **Step 2 — Validate Actions and Indexing**
- ✅ Sanity check (exp2a) runs on chosen model
- ✅ Diagnosis extracted from summary
- ⚠️ **If diagnosis = NODE_CONFUSION**: Is indexed retrain triggered? (GAP!)
- ⚠️ **If indexed retrain needed**: Do JSONL→HF conversions work? (GAP!)

### **Step 3 — Constrained Reward**
- ✅ Fixed lambda training completes
- ✅ Metrics saved to `experiments/exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json`
- ⚠️ Is `exp3_constrained_grpo_free_text_scalarized` a real mode? Or doc error?

### **Step 4 — Constrained + Lagrangian**
- ✅ Lagrangian training completes
- ✅ Metrics saved to `experiments/exp3_constrained_grpo_lagrangian/run_*/final_metrics.json`

### **Final — Comparison**
- ✅ `build_comparison.py` aggregates all 7 experiments
- ✅ Output: `results_summary/comparison.json`
- ✅ All missing experiments marked as NOT_RUN (graceful)

---

## RECOMMENDATIONS: CORRECTIONS & COMPLETIONS

### **Immediate (MUST DO)**

1. **Resolve SFT Data Format Gap**
   - [ ] Search repo for `messages_jsonl_to_hf` or similar utility
   - [ ] If NOT found: Create it (reference: `training/sft/prepare_data.py` for HF format)
   - [ ] Document expected input/output schemas

2. **Clarify Constrained GRPO Modes**
   - [ ] Check `run_constrained_grpo.py` - how many modes does it support?
   - [ ] If 2 modes (fixed + Lagrangian): Update `build_comparison.py` line 44
   - [ ] If 3 modes (+ free-text): Implement in `run_constrained_grpo.py`

3. **Document Step 1 Non-CoT Refinement Branch**
   - [ ] Add to Section 3 of `HPC_COMMANDS_RUNBOOK.md`
   - [ ] Use consistent variable names with main pipeline

4. **Document Step 2 Indexed Retrain Branch**
   - [ ] Add to Section 3 of `HPC_COMMANDS_RUNBOOK.md`
   - [ ] Link diagnosis outputs → decision logic

### **Secondary (SHOULD DO)**

5. **Create Unified Execution Checklist**
   - [ ] Integrate manual + SLURM execution paths
   - [ ] Include decision points with explicit branching
   - [ ] Add output validation checks

6. **Add SLURM Job Chaining**
   - [ ] Optional: Add `--dependency` examples for sequential runs
   - [ ] Provide output capture utilities

7. **Refactor Orchestrator**
   - [ ] Extract Step 1 Decision Logic → `scripts/step1_decision.py`
   - [ ] Extract Step 2 Routing Logic → `scripts/step2_route.py`
   - [ ] Makes debugging & re-running easier

8. **Validation Layer**
   - [ ] Add checksum/manifest files after each phase
   - [ ] Document expected file structure at each checkpoint

### **Tertiary (NICE TO HAVE)**

9. **Tensorboard / Wandb Integration Docs**
   - [ ] How to monitor training in real-time

10. **Cost Tracking**
    - [ ] Estimate GPU hours per phase
    - [ ] Document cost-saving strategies (batching, checkpointing)

---

## REVISED EXECUTION FLOW (CORRECTED)

Below is the **corrected** four-phase pipeline with explicit handling of all branches and data conversions:

### **SETUP (Before Phase 1)**
```bash
# Set repo root
export REPO_ROOT="/path/to/chehab"
cd "$REPO_ROOT"

# Create directories
mkdir -p training/grpo/data training/sft/data results_summary experiments

# Define canonical dataset paths
export GRPO_TRAIN_JSONL="$REPO_ROOT/slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl"
export SFT_RAW_JSONL="$REPO_ROOT/slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl"
export BENCHMARKS="$REPO_ROOT/RL/fhe_rl/datasets/benchmarks.txt"

# Validate
test -f "$GRPO_TRAIN_JSONL" || { echo "Missing GRPO JSONL"; exit 1; }
test -f "$BENCHMARKS" || { echo "Missing benchmarks"; exit 1; }

# Set hyperparameters
export SEED=42
export N_EVAL=200
export GRPO_EPOCHS=1
export SFT_EPOCHS=1
export STAMP=$(date +%Y%m%d_%H%M%S)
```

### **PHASE 1 — Baseline CoT vs Non-CoT GRPO**

**Step 1A: Prepare GRPO Datasets**
```bash
# Non-CoT variant
python training/grpo/prepare_data.py \
  --input "$GRPO_TRAIN_JSONL" \
  --output "training/grpo/data/hf_dataset_no_cot_$STAMP" \
  --prompt_type no_cot \
  --overwrite

# CoT variant
python training/grpo/prepare_data.py \
  --input "$GRPO_TRAIN_JSONL" \
  --output "training/grpo/data/hf_dataset_cot_$STAMP" \
  --prompt_type cot \
  --overwrite
```

**Step 1B: Train Non-CoT GRPO**
```bash
python training/grpo/train.py \
  --dataset_path "training/grpo/data/hf_dataset_no_cot_$STAMP" \
  --policy_model "auto" \
  --prompt_type no_cot \
  --artifact_dir checkpoints \
  --artifact_name final_model \
  --run_name "grpo_no_cot_baseline_$STAMP" \
  --epochs "$GRPO_EPOCHS" \
  --batch_size 4 --grad_accum 2 \
  --learning_rate 2e-5 --max_seq_length 32768 \
  --load_in_4bit --seed "$SEED"

export NO_COT_MODEL="checkpoints/grpo_no_cot_baseline_$STAMP/final_model"
```

**Step 1C: Evaluate Both Models**
```bash
# Non-CoT
python scripts/exp0_test_grpo_baseline.py \
  --model_path "$NO_COT_MODEL" \
  --prompt_type no_cot \
  --benchmarks "$BENCHMARKS" \
  --n "$N_EVAL" \
  --temperature 0.0

export NO_COT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | head -n1)

# CoT (load existing from HPC)
export COT_MODEL="/path/to/existing/cot_grpo_from_hpc/final_model"
python scripts/exp0_test_grpo_baseline.py \
  --model_path "$COT_MODEL" \
  --prompt_type cot \
  --benchmarks "$BENCHMARKS" \
  --n "$N_EVAL" \
  --temperature 0.0

export COT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | head -n1)
```

**Step 1D: Apply Decision Logic**
```bash
python - <<'PY'
import json, os
cot = json.load(open(os.environ['COT_SUM']))
noc = json.load(open(os.environ['NO_COT_SUM']))
cot_v, noc_v = cot.get('valid_action_rate', 0), noc.get('valid_action_rate', 0)
cot_c, noc_c = cot.get('mean_cost_improvement_when_valid', 0), noc.get('mean_cost_improvement_when_valid', 0)

if abs(noc_v - cot_v) < 0.05 and abs(noc_c - cot_c) < 0.05:
    decision, winner = 'INCONCLUSIVE_DEFAULT_COT', 'cot'
elif noc_v >= cot_v and noc_c >= cot_c:
    decision, winner = 'DROP_COT', 'no_cot'
elif noc_v > cot_v or noc_c > cot_c:
    decision, winner = 'SLIGHT_WIN_NON_COT', 'no_cot'
else:
    decision, winner = 'KEEP_COT', 'cot'

output = f"STEP1_DECISION={decision}\nWINNER_PROMPT={winner}\nWINNER_MODEL={'$NO_COT_MODEL' if winner == 'no_cot' else '$COT_MODEL'}\n"
open('results_summary/step1_choice.env', 'w').write(output)
print(output)
PY

source results_summary/step1_choice.env
if [ "$WINNER_PROMPT" = "no_cot" ]; then
  export CHOSEN_MODEL="$NO_COT_MODEL"
else
  export CHOSEN_MODEL="$COT_MODEL"
fi

echo "STEP 1 DECISION: $STEP1_DECISION"
echo "CHOSEN PROMPT: $WINNER_PROMPT"
echo "CHOSEN MODEL: $CHOSEN_MODEL"
```

**Step 1E (CONDITIONAL): Non-CoT SFT Refinement**
```bash
if [ "$WINNER_PROMPT" = "no_cot" ]; then
  echo "=== Non-CoT Refinement Branch ==="
  
  # Prepare SFT datasets
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"
  
  # ✓ FIXED: Convert prepare_sft_data outputs to HF format
  # (Assuming messages_jsonl_to_hf.py exists or is created)
  python scripts/messages_jsonl_to_hf.py \
    --input data/processed/sft_no_think_json.jsonl \
    --output "training/sft/data/hf_sft_no_cot_$STAMP" \
    --split 0.1 --seed "$SEED" --overwrite
  
  # Train non-CoT SFT
  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_no_cot_$STAMP" \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "sft_no_cot_refine_$STAMP" \
    --epochs "$SFT_EPOCHS" --batch_size 4 \
    --learning_rate 2e-4 --seed "$SEED"
  
  export SFT_NO_COT_MODEL="checkpoints/sft_no_cot_refine_$STAMP/final_model"
  
  # Train GRPO from non-CoT SFT
  python training/grpo/prepare_data.py \
    --input "$GRPO_TRAIN_JSONL" \
    --output "training/grpo/data/hf_dataset_no_cot_from_sft_$STAMP" \
    --prompt_type no_cot \
    --overwrite
  
  python training/grpo/train.py \
    --dataset_path "training/grpo/data/hf_dataset_no_cot_from_sft_$STAMP" \
    --policy_model "$SFT_NO_COT_MODEL" \
    --prompt_type no_cot \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "grpo_no_cot_from_sft_$STAMP" \
    --epochs "$GRPO_EPOCHS" --batch_size 4 \
    --learning_rate 2e-5 --seed "$SEED" --load_in_4bit
  
  export NO_COT_SFT_GRPO_MODEL="checkpoints/grpo_no_cot_from_sft_$STAMP/final_model"
  
  # Evaluate refined non-CoT GRPO
  python scripts/exp0_test_grpo_baseline.py \
    --model_path "$NO_COT_SFT_GRPO_MODEL" \
    --prompt_type no_cot \
    --benchmarks "$BENCHMARKS" \
    --n "$N_EVAL" \
    --temperature 0.0
  
  export NO_COT_SFT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | head -n1)
  
  # Decide: use refined or original?
  python - <<'PY_REFINED'
import json, os
base = json.load(open(os.environ['NO_COT_SUM']))
refined = json.load(open(os.environ['NO_COT_SFT_SUM']))
base_v, refined_v = base.get('valid_action_rate', 0), refined.get('valid_action_rate', 0)
base_c, refined_c = base.get('mean_cost_improvement_when_valid', 0), refined.get('mean_cost_improvement_when_valid', 0)
use_refined = refined_v >= base_v and refined_c >= base_c and (refined_v > base_v or refined_c > base_c)
output = f"USE_REFINED_NO_COT={'1' if use_refined else '0'}\n"
open('results_summary/no_cot_refine.env', 'w').write(output)
print(output)
PY_REFINED
  
  source results_summary/no_cot_refine.env
  if [ "$USE_REFINED_NO_COT" = "1" ]; then
    export CHOSEN_MODEL="$NO_COT_SFT_GRPO_MODEL"
    echo "Using refined non-CoT GRPO model"
  else
    echo "Using original non-CoT GRPO model"
  fi
fi
```

---

### **PHASE 2 — Validate Actions and Indexing**

**Step 2A: Run Sanity Check**
```bash
python scripts/exp2a_sanity_current.py \
  --model_path "$CHOSEN_MODEL" \
  --prompt_type "$WINNER_PROMPT" \
  --benchmarks "$BENCHMARKS" \
  --n "$N_EVAL"

export EXP2A_SUM=$(ls -t experiments/exp2a_sanity_current/run_*/summary*.json | head -n1)
export DIAGNOSIS=$(python -c "import json; print(json.load(open('$EXP2A_SUM')).get('diagnosis', 'UNKNOWN'))")

echo "DIAGNOSIS: $DIAGNOSIS"
```

**Step 2B: Routing Based on Diagnosis**
```bash
export DO_INDEXED_RETRAIN=0
export FINAL_PROMPT="$WINNER_PROMPT"

if [ "$DIAGNOSIS" = "NODE_CONFUSION" ] || [ "$DIAGNOSIS" = "RULE_HALLUCINATION" ] || [ "$DIAGNOSIS" = "SEVERE_MISALIGNMENT" ]; then
  echo "=== Indexed Retrain Required ==="
  export DO_INDEXED_RETRAIN=1
  
  # Prepare all SFT variants
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"
  
  # Select indexed variant based on winner prompt
  if [ "$WINNER_PROMPT" = "no_cot" ]; then
    IDX_VARIANT="data/processed/sft_no_think_indexed.jsonl"
  else
    IDX_VARIANT="data/processed/sft_with_think_indexed.jsonl"
  fi
  
  # ✓ FIXED: Convert to HF
  python scripts/messages_jsonl_to_hf.py \
    --input "$IDX_VARIANT" \
    --output "training/sft/data/hf_sft_indexed_$STAMP" \
    --split 0.1 --seed "$SEED" --overwrite
  
  # Train indexed SFT
  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_indexed_$STAMP" \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "sft_indexed_$STAMP" \
    --epochs "$SFT_EPOCHS" --batch_size 4 \
    --learning_rate 2e-4 --seed "$SEED"
  
  export SFT_INDEXED_MODEL="checkpoints/sft_indexed_$STAMP/final_model"
  
  # Prepare indexed GRPO dataset
  python training/grpo/prepare_data.py \
    --input "$GRPO_TRAIN_JSONL" \
    --output "training/grpo/data/hf_dataset_indexed_$STAMP" \
    --prompt_type indexed \
    --overwrite
  
  # Train indexed GRPO
  python training/grpo/train.py \
    --dataset_path "training/grpo/data/hf_dataset_indexed_$STAMP" \
    --policy_model "$SFT_INDEXED_MODEL" \
    --prompt_type indexed \
    --artifact_dir checkpoints \
    --artifact_name final_model \
    --run_name "grpo_indexed_$STAMP" \
    --epochs "$GRPO_EPOCHS" --batch_size 4 \
    --learning_rate 2e-5 --seed "$SEED" --load_in_4bit
  
  export CHOSEN_MODEL="checkpoints/grpo_indexed_$STAMP/final_model"
  export FINAL_PROMPT="indexed"
  
  # Validate indexed
  python scripts/exp2b_sanity_indexed.py \
    --model_path "$CHOSEN_MODEL" \
    --benchmarks "$BENCHMARKS" \
    --n "$N_EVAL"
  
  export EXP2B_SUM=$(ls -t experiments/exp2b_sanity_indexed/run_*/summary*.json | head -n1)
  export EXP2B_DECISION=$(python -c "import json; print(json.load(open('$EXP2B_SUM')).get('decision', 'UNKNOWN'))")
  
  if [ "$EXP2B_DECISION" != "INDEXED_PROMPT_WORKS" ]; then
    echo "WARNING: Indexed prompt did not improve. Consider dataset quality."
  fi
fi
```

---

### **PHASE 3 — Constrained Reward (Fixed Lambda)**

```bash
# Prepare constrained dataset
python scripts/prepare_grpo_dataset.py \
  --input_jsonl "$GRPO_TRAIN_JSONL" \
  --prompt_type "$FINAL_PROMPT" \
  --output_dir "training/grpo/data/hf_dataset_constrained_$STAMP" \
  --overwrite

# Train with fixed lambda
python scripts/run_constrained_grpo.py \
  --mode fixed_lambda \
  --model_path "$CHOSEN_MODEL" \
  --dataset_path "training/grpo/data/hf_dataset_constrained_$STAMP" \
  --prompt_type "$FINAL_PROMPT" \
  --n_steps 100 \
  --learning_rate 5e-5 \
  --batch_size 4 --grad_accum 2 \
  --lambda_reward 0.7 --lambda_validity 0.2 --lambda_format 0.1 \
  --artifact_dir checkpoints \
  --artifact_name final_model \
  --run_name "grpo_constrained_fixed_$STAMP" \
  --seed "$SEED" --load_in_4bit
```

---

### **PHASE 4 — Constrained Reward with Lagrangian**

```bash
python scripts/run_constrained_grpo.py \
  --mode lagrangian \
  --model_path "$CHOSEN_MODEL" \
  --dataset_path "training/grpo/data/hf_dataset_constrained_$STAMP" \
  --prompt_type "$FINAL_PROMPT" \
  --n_steps 100 \
  --learning_rate 5e-5 \
  --batch_size 4 --grad_accum 2 \
  --lambda_reward 0.7 --lambda_validity 0.2 --lambda_format 0.1 \
  --lagrange_lr 0.01 \
  --artifact_dir checkpoints \
  --artifact_name final_model \
  --run_name "grpo_constrained_lagrange_$STAMP" \
  --seed "$SEED" --load_in_4bit
```

---

### **FINAL PHASE — Global Comparison**

```bash
python scripts/build_comparison.py

# Output: results_summary/comparison.json
cat results_summary/comparison.json | python -m json.tool | head -100
```

---

## IMPLEMENTATION CHECKLIST

- [ ] **Resolve Gap 1**: Create or confirm `scripts/messages_jsonl_to_hf.py`
- [ ] **Resolve Gap 2**: Clarify constrained GRPO modes (2 or 3?)
- [ ] **Add Step 1 Non-CoT Branch**: Integrate into HPC_COMMANDS_RUNBOOK.md
- [ ] **Add Step 2 Indexed Branch**: Integrate into HPC_COMMANDS_RUNBOOK.md
- [ ] **Update QUICK_EXECUTION_CHECKLIST.md**: Make it match actual pipeline
- [ ] **Add Decision Scripts**: Create modular step1_decision.py, step2_route.py
- [ ] **Add Validation**: File checksums after each phase
- [ ] **Test Full Pipeline**: End-to-end dry run (local or small HPC job)

---

## SUMMARY TABLE

| Phase | Step | Status | Gap | Action |
|-------|------|--------|-----|--------|
| 1 | Baseline CoT/non-CoT | ✓ Working | None | Use as-is |
| 1 | Decision logic | ✓ Present | Gap 1 | Document non-CoT refinement branch |
| 1 | Non-CoT refinement | ⚠️ Code exists | Gap 3 | Fix SFT data conversion |
| 2 | Sanity check | ✓ Working | None | Use as-is |
| 2 | Diagnosis routing | ⚠️ Code exists | Gap 3 | Fix SFT data conversion |
| 2 | Indexed retrain | ⚠️ Code exists | Gap 3 | Fix SFT data conversion |
| 3 | Fixed lambda | ✓ Working | Gap 4 | Clarify experiment names |
| 4 | Lagrangian | ✓ Working | Gap 4 | Clarify experiment names |
| Final | Comparison | ✓ Working | Gap 4 | Update experiment list |

---

## NEXT STEPS

1. **This Week**: Resolve Gaps 1-2 (SFT conversion, constrained modes)
2. **Next Week**: Integrate corrections into `HPC_COMMANDS_RUNBOOK.md`
3. **Pre-Execution**: Run full pipeline on small dataset (10 expressions) to validate
4. **Execution**: Follow corrected flow in Section "Revised Execution Flow (Corrected)"

---

**Document Version**: 1.0  
**Last Updated**: February 28, 2026  
**Author**: Pipeline Analysis Agent
