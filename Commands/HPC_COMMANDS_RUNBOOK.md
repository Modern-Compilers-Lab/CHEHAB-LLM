# HPC Commands Runbook (CoT vs non-CoT -> Indexed -> Constrained -> Lagrangian)

This file gives all required commands using **existing scripts** and **existing SLURM jobs** in this repo.

Run from repo root: `a:\chehab` (or your Linux path clone).

## 0) Verified Script/Path Mapping (important)

These paths are verified against the actual producer scripts:

- `training/grpo/prepare_data.py --output ...` writes HF dataset exactly to your `--output` path.
- `training/grpo/train.py --artifact_dir checkpoints --artifact_name final_model --run_name X` exports model to:
  - `checkpoints/X/final_model`
- `training/sft/train.py --artifact_dir checkpoints --artifact_name final_model --run_name Y` exports model to:
  - `checkpoints/Y/final_model`
- `scripts/prepare_sft_data.py` writes:
  - `data/processed/sft_with_think_json.jsonl`
  - `data/processed/sft_no_think_json.jsonl`
  - `data/processed/sft_with_think_indexed.jsonl`
  - `data/processed/sft_no_think_indexed.jsonl`
- `scripts/exp0_test_grpo_baseline.py` writes summaries under:
  - `experiments/exp0_grpo_baseline/run_*/summary*.json`
- `scripts/exp2a_sanity_current.py` writes:
  - `experiments/exp2a_sanity_current/run_*/summary*.json`
- `scripts/exp2b_sanity_indexed.py` writes:
  - `experiments/exp2b_sanity_indexed/run_*/summary*.json`
- `scripts/run_constrained_grpo.py` writes:
  - fixed lambda: `experiments/exp3_constrained_grpo_fixed_lambda/run_*/...`
  - Lagrangian: `experiments/exp3_constrained_grpo_lagrangian/run_*/...`
  - each run contains `final_model/` and `final_metrics.json`

SLURM job roles (verified):
- training: `egraphs_benchmarks_grpo.sbatch`, `run_constrained_grpo.sbatch`, `egraphs_benchmarks_sft.sbatch`
- evaluation/diagnostics: `exp0_test_grpo_baseline.sbatch`, `exp1_cot_vs_no_cot.sbatch`, `exp2a_sanity_current.sbatch`, `exp2b_sanity_indexed.sbatch`

## 1) Session + Environment

```bash
# Interactive GPU shell (optional for manual Python runs)
srun --partition=nvidia --qos=c2 --gres=gpu:a100:4 --cpus-per-task=16 --mem=64G --time=12:00:00 --pty bash

module load cuda/12.2.0
module load miniconda/3-4.11.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate chehabEnv

cd /path/to/chehab
mkdir -p training/grpo/data training/sft/data results_summary
```

## 2) Required Variables

```bash
export REPO_ROOT="/path/to/chehab"   # e.g. /scratch/$USER/chehab

# Canonical dataset path used by existing dataset-generation + SLURM configs
export GRPO_TRAIN_JSONL="$REPO_ROOT/slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl"
export SFT_RAW_JSONL="$REPO_ROOT/slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl"

# Existing CoT-GRPO model from HPC (must point to a directory that contains model files)
export COT_MODEL="$REPO_ROOT/checkpoints/<your_existing_cot_grpo_run>/final_model"

export START_MODEL="auto"                               # or explicit model path
export BASE_MODEL=""                                    # set only for adapter checkpoints
export BENCHMARKS="$REPO_ROOT/RL/fhe_rl/datasets/benchmarks.txt"

export N_EVAL=200
export SEED=42
export GRPO_EPOCHS=1
export SFT_EPOCHS=1
export CONSTRAINED_STEPS=100
export GROUP_SIZE=4
export STAMP=$(date +%Y%m%d_%H%M%S)

test -f "$GRPO_TRAIN_JSONL" || { echo "Missing GRPO/SFT JSONL: $GRPO_TRAIN_JSONL"; exit 1; }
test -f "$BENCHMARKS" || { echo "Missing benchmarks file: $BENCHMARKS"; exit 1; }
test -d "$COT_MODEL" || { echo "Missing CoT model dir: $COT_MODEL"; exit 1; }

export START_MODEL_RESOLVED=$(python scripts/resolve_model_path.py --model_path "$START_MODEL")
echo "START_MODEL_RESOLVED=$START_MODEL_RESOLVED"
```

---

## 3) Manual Python Pipeline (Command-by-Command)

### Step 1: Baseline CoT vs non-CoT GRPO

```bash
# Prepare GRPO datasets
python training/grpo/prepare_data.py --input "$GRPO_TRAIN_JSONL" --prompt_type no_cot --output "training/grpo/data/hf_dataset_no_cot_$STAMP" --overwrite --seed "$SEED"
python training/grpo/prepare_data.py --input "$GRPO_TRAIN_JSONL" --prompt_type cot    --output "training/grpo/data/hf_dataset_cot_$STAMP"    --overwrite --seed "$SEED"
```

```bash
# Train non-CoT GRPO baseline
BASE_ARGS=()
if [ -n "$BASE_MODEL" ]; then BASE_ARGS+=(--base_model "$BASE_MODEL"); fi

python training/grpo/train.py \
  --dataset_path "training/grpo/data/hf_dataset_no_cot_$STAMP" \
  --prompt_type no_cot \
  --policy_model "$START_MODEL_RESOLVED" \
  --artifact_dir checkpoints \
  --artifact_name final_model \
  --output_dir training/grpo/outputs \
  --run_name "grpo_no_cot_baseline_$STAMP" \
  --epochs "$GRPO_EPOCHS" \
  --seed "$SEED" \
  --report_to none \
  --batch_size 4 \
  --num_generations "$GROUP_SIZE" \
  --grad_accum 2 \
  --learning_rate 2e-5 \
  --max_seq_length 32768 \
  --max_prompt_length 24576 \
  --max_new_tokens 512 \
  --load_in_4bit \
  "${BASE_ARGS[@]}"

export NO_COT_MODEL="checkpoints/grpo_no_cot_baseline_$STAMP/final_model"
```

```bash
# Evaluate non-CoT and CoT models (deterministic)
python scripts/exp0_test_grpo_baseline.py --model_path "$NO_COT_MODEL" --prompt_type no_cot --benchmarks "$BENCHMARKS" --n "$N_EVAL" --temperature 0.0 "${BASE_ARGS[@]}"
export NO_COT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | head -n1)

python scripts/exp0_test_grpo_baseline.py --model_path "$COT_MODEL" --prompt_type cot --benchmarks "$BENCHMARKS" --n "$N_EVAL" --temperature 0.0 "${BASE_ARGS[@]}"
export COT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | head -n1)
```

```bash
# Decide winner prompt/model
python - <<'PY'
import json, os
cot = json.load(open(os.environ['COT_SUM']))
noc = json.load(open(os.environ['NO_COT_SUM']))
cot_v, noc_v = cot.get('valid_action_rate',0), noc.get('valid_action_rate',0)
cot_c, noc_c = cot.get('mean_cost_improvement_when_valid',0), noc.get('mean_cost_improvement_when_valid',0)
if abs(noc_v-cot_v)<0.05 and abs(noc_c-cot_c)<0.05:
    decision, winner = 'INCONCLUSIVE_DEFAULT_COT', 'cot'
elif noc_v>=cot_v and noc_c>=cot_c:
    decision, winner = 'DROP_COT', 'no_cot'
else:
    decision, winner = 'KEEP_COT', 'cot'
open('results_summary/step1_choice.env','w').write(f"STEP1_DECISION={decision}\nWINNER_PROMPT={winner}\n")
print('STEP1_DECISION=', decision, 'WINNER_PROMPT=', winner)
PY

source results_summary/step1_choice.env
if [ "$WINNER_PROMPT" = "no_cot" ]; then
  export CHOSEN_MODEL="$NO_COT_MODEL"
else
  export CHOSEN_MODEL="$COT_MODEL"
fi
```

### Optional Step 1 branch: non-CoT SFT refinement

```bash
if [ "$WINNER_PROMPT" = "no_cot" ]; then
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"

  # Convert messages JSONL to HF DatasetDict (existing helper script in repo)
  python scripts/messages_jsonl_to_hf.py \
    --input data/processed/sft_no_think_json.jsonl \
    --output "training/sft/data/hf_sft_no_cot_$STAMP" \
    --split 0.1 --seed "$SEED" --overwrite

  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_no_cot_$STAMP" \
    --artifact_dir checkpoints --artifact_name final_model \
    --output_dir training/sft/outputs --run_name "sft_no_cot_refine_$STAMP" \
    --epochs "$SFT_EPOCHS" --seed "$SEED" --report_to none --batch_size 4 --learning_rate 2e-4

  export SFT_NO_COT_MODEL="checkpoints/sft_no_cot_refine_$STAMP/final_model"

  python training/grpo/train.py \
    --dataset_path "training/grpo/data/hf_dataset_no_cot_$STAMP" \
    --prompt_type no_cot --policy_model "$SFT_NO_COT_MODEL" \
    --artifact_dir checkpoints --artifact_name final_model \
    --output_dir training/grpo/outputs --run_name "grpo_no_cot_from_sft_$STAMP" \
    --epochs "$GRPO_EPOCHS" --seed "$SEED" --report_to none \
    --batch_size 4 --num_generations "$GROUP_SIZE" --grad_accum 2 \
    --learning_rate 2e-5 --max_seq_length 32768 --max_prompt_length 24576 --max_new_tokens 512 \
    --load_in_4bit "${BASE_ARGS[@]}"

  export NO_COT_SFT_GRPO_MODEL="checkpoints/grpo_no_cot_from_sft_$STAMP/final_model"

  python scripts/exp0_test_grpo_baseline.py --model_path "$NO_COT_SFT_GRPO_MODEL" --prompt_type no_cot --benchmarks "$BENCHMARKS" --n "$N_EVAL" --temperature 0.0 "${BASE_ARGS[@]}"
  export NO_COT_SFT_SUM=$(ls -t experiments/exp0_grpo_baseline/run_*/summary*.json | head -n1)

  python - <<'PY'
import json, os
base = json.load(open(os.environ['NO_COT_SUM']))
new  = json.load(open(os.environ['NO_COT_SFT_SUM']))
improved = (new.get('valid_action_rate',0) >= base.get('valid_action_rate',0) and
            new.get('mean_cost_improvement_when_valid',0) >= base.get('mean_cost_improvement_when_valid',0) and
            (new.get('valid_action_rate',0) > base.get('valid_action_rate',0) or
             new.get('mean_cost_improvement_when_valid',0) > base.get('mean_cost_improvement_when_valid',0)))
open('results_summary/no_cot_refine.env','w').write(f"USE_NO_COT_REFINED={'1' if improved else '0'}\n")
print('USE_NO_COT_REFINED=', '1' if improved else '0')
PY

  source results_summary/no_cot_refine.env
  if [ "$USE_NO_COT_REFINED" = "1" ]; then
    export CHOSEN_MODEL="$NO_COT_SFT_GRPO_MODEL"
  fi
fi
```

### Step 2: Action/indexing validation

```bash
python scripts/exp2a_sanity_current.py \
  --model_path "$CHOSEN_MODEL" \
  --prompt_type "$WINNER_PROMPT" \
  --benchmarks "$BENCHMARKS" \
  --n "$N_EVAL" \
  "${BASE_ARGS[@]}"

export EXP2A_SUM=$(ls -t experiments/exp2a_sanity_current/run_*/summary*.json | head -n1)
export DIAGNOSIS=$(python -c "import json; print(json.load(open('$EXP2A_SUM')).get('diagnosis',''))")
echo "DIAGNOSIS=$DIAGNOSIS"
```

```bash
export FINAL_PROMPT="$WINNER_PROMPT"

if [ "$DIAGNOSIS" = "NODE_CONFUSION" ]; then
  python scripts/exp2b_sanity_indexed.py --model_path "$CHOSEN_MODEL" --benchmarks "$BENCHMARKS" --n "$N_EVAL" "${BASE_ARGS[@]}"
  export EXP2B_SUM=$(ls -t experiments/exp2b_sanity_indexed/run_*/summary*.json | head -n1)
  export EXP2B_DECISION=$(python -c "import json; print(json.load(open('$EXP2B_SUM')).get('decision',''))")
  if [ "$EXP2B_DECISION" = "INDEXED_PROMPT_WORKS" ]; then
    export FINAL_PROMPT="indexed"
  else
    export DO_INDEXED_RETRAIN=1
  fi
fi

if [ "$DIAGNOSIS" = "RULE_HALLUCINATION" ] || [ "$DIAGNOSIS" = "SEVERE_MISALIGNMENT" ]; then
  export DO_INDEXED_RETRAIN=1
fi
```

```bash
# Indexed retrain branch (if required)
if [ "${DO_INDEXED_RETRAIN:-0}" = "1" ]; then
  python scripts/prepare_sft_data.py --sft_data_path "$SFT_RAW_JSONL"

  if [ "$WINNER_PROMPT" = "no_cot" ]; then
    IDX_VARIANT="data/processed/sft_no_think_indexed.jsonl"
  else
    IDX_VARIANT="data/processed/sft_with_think_indexed.jsonl"
  fi

  python scripts/messages_jsonl_to_hf.py --input "$IDX_VARIANT" --output "training/sft/data/hf_sft_indexed_$STAMP" --split 0.1 --seed "$SEED" --overwrite

  python training/sft/train.py \
    --dataset_path "training/sft/data/hf_sft_indexed_$STAMP" \
    --artifact_dir checkpoints --artifact_name final_model \
    --output_dir training/sft/outputs --run_name "sft_indexed_refine_$STAMP" \
    --epochs "$SFT_EPOCHS" --seed "$SEED" --report_to none --batch_size 4 --learning_rate 2e-4

  export SFT_INDEXED_MODEL="checkpoints/sft_indexed_refine_$STAMP/final_model"

  python training/grpo/prepare_data.py --input "$GRPO_TRAIN_JSONL" --prompt_type indexed --output "training/grpo/data/hf_dataset_indexed_$STAMP" --overwrite --seed "$SEED"

  python training/grpo/train.py \
    --dataset_path "training/grpo/data/hf_dataset_indexed_$STAMP" \
    --prompt_type indexed --policy_model "$SFT_INDEXED_MODEL" \
    --artifact_dir checkpoints --artifact_name final_model \
    --output_dir training/grpo/outputs --run_name "grpo_indexed_refine_$STAMP" \
    --epochs "$GRPO_EPOCHS" --seed "$SEED" --report_to none \
    --batch_size 4 --num_generations "$GROUP_SIZE" --grad_accum 2 \
    --learning_rate 2e-5 --max_seq_length 32768 --max_prompt_length 24576 --max_new_tokens 512 \
    --load_in_4bit "${BASE_ARGS[@]}"

  export CHOSEN_MODEL="checkpoints/grpo_indexed_refine_$STAMP/final_model"
  export FINAL_PROMPT="indexed"
fi
```

### Step 3 + Step 4: constrained fixed and constrained+Lagrangian

```bash
python scripts/prepare_grpo_dataset.py \
  --input_jsonl "$GRPO_TRAIN_JSONL" \
  --prompt_type "$FINAL_PROMPT" \
  --output_dir "training/grpo/data/hf_dataset_constrained_$STAMP" \
  --overwrite
```

```bash
# Step 3: fixed lambda
python scripts/run_constrained_grpo.py \
  --prompt_type "$FINAL_PROMPT" \
  --model_path "$CHOSEN_MODEL" \
  --dataset_path "training/grpo/data/hf_dataset_constrained_$STAMP" \
  --n_steps "$CONSTRAINED_STEPS" \
  --group_size "$GROUP_SIZE" \
  --seed "$SEED" \
  --load_in_4bit \
  "${BASE_ARGS[@]}"
```

```bash
# Step 4: Lagrangian
python scripts/run_constrained_grpo.py \
  --prompt_type "$FINAL_PROMPT" \
  --model_path "$CHOSEN_MODEL" \
  --dataset_path "training/grpo/data/hf_dataset_constrained_$STAMP" \
  --n_steps "$CONSTRAINED_STEPS" \
  --group_size "$GROUP_SIZE" \
  --seed "$SEED" \
  --use_lagrangian \
  --load_in_4bit \
  "${BASE_ARGS[@]}"
```

```bash
# Final aggregation
python scripts/build_comparison.py
```

---

## 4) SLURM Commands Using Existing Jobs

### 4.1 Common monitoring

```bash
cd /path/to/chehab/slurm_jobs

# submit helper (optional)
./utils/submit_job.sh --list

# monitor
./utils/monitor_jobs.sh
./utils/monitor_jobs.sh --watch
```

### 4.2 Evaluate a model baseline (exp0)

```bash
cd /path/to/chehab
MODEL_PATH="/path/to/model" PROMPT_TYPE="cot" N_EXPRESSIONS=200 BENCHMARKS_PATH="$BENCHMARKS" sbatch slurm_jobs/jobs/exp0_test_grpo_baseline.sbatch
```

### 4.2.1 Step-1 model-vs-model comparison (recommended SLURM path)

For your Step 1 objective (compare **CoT-GRPO model** vs **non-CoT-GRPO model**), run `exp0` twice, then compare summaries.

```bash
cd /path/to/chehab

# Evaluate non-CoT GRPO model
MODEL_PATH="/path/to/non_cot_grpo_model" \
PROMPT_TYPE="no_cot" \
N_EXPRESSIONS=200 \
BENCHMARKS_PATH="$BENCHMARKS" \
sbatch slurm_jobs/jobs/exp0_test_grpo_baseline.sbatch

# Evaluate existing CoT-GRPO model
MODEL_PATH="/path/to/cot_grpo_model" \
PROMPT_TYPE="cot" \
N_EXPRESSIONS=200 \
BENCHMARKS_PATH="$BENCHMARKS" \
sbatch slurm_jobs/jobs/exp0_test_grpo_baseline.sbatch
```

After both jobs finish:

```bash
cd /path/to/chehab
python - <<'PY'
import json, glob, os
files = sorted(glob.glob("experiments/exp0_grpo_baseline/run_*/summary*.json"), key=os.path.getmtime, reverse=True)
if len(files) < 2:
    raise SystemExit("Need at least two exp0 summary files.")
s1, s2 = files[0], files[1]
j1, j2 = json.load(open(s1)), json.load(open(s2))
def key(x): return (x.get("metadata",{}).get("model_path",""), x.get("metadata",{}).get("prompt_type",""))
print("Recent summaries:")
print(" ", s1, key(j1))
print(" ", s2, key(j2))
PY
```

Then apply your decision rule (higher validity first, tie-break by mean cost improvement when valid).

### 4.3 CoT vs no-CoT prompt ablation (exp1, optional)

This is prompt-format ablation on a single model.  
For Step-1 model-vs-model (CoT-GRPO vs non-CoT-GRPO), use two `exp0` runs on each model checkpoint.

```bash
cd /path/to/chehab
MODEL_PATH="/path/to/model" N_EXPRESSIONS=200 BENCHMARKS_PATH="$BENCHMARKS" sbatch slurm_jobs/jobs/exp1_cot_vs_no_cot.sbatch
```

### 4.4 Sanity gates (exp2a, exp2b)

```bash
cd /path/to/chehab
MODEL_PATH="/path/to/model" PROMPT_TYPE="no_cot" N_EXPRESSIONS=200 BENCHMARKS_PATH="$BENCHMARKS" sbatch slurm_jobs/jobs/exp2a_sanity_current.sbatch

MODEL_PATH="/path/to/model" N_EXPRESSIONS=200 BENCHMARKS_PATH="$BENCHMARKS" sbatch slurm_jobs/jobs/exp2b_sanity_indexed.sbatch
```

### 4.5 GRPO training job wrapper (existing egraphs_benchmarks_grpo job)

Use one run per prompt mode. `PROMPT_TYPE` accepts exactly one of:
- `cot`
- `no_cot`
- `indexed`

```bash
cd /path/to/chehab
INPUT_JSONL="$GRPO_TRAIN_JSONL" \
PROMPT_TYPE="no_cot" \
POLICY_MODEL="$START_MODEL_RESOLVED" \
RUN_PREPARE=1 RUN_TRAIN=1 \
USE_VLLM=0 USE_UNSLOTH=0 LOAD_IN_4BIT=1 \
BATCH_SIZE=4 NUM_GENERATIONS=4 GRAD_ACCUM=2 \
MAX_PROMPT_LENGTH=24576 MAX_NEW_TOKENS=512 \
REPORT_TO="none" \
sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
```

#### 4.5.1 Train GRPO `cot`

```bash
cd /path/to/chehab
INPUT_JSONL="$GRPO_TRAIN_JSONL" \
PROMPT_TYPE="cot" \
POLICY_MODEL="/path/to/sft_cot/final_model" \
RUN_PREPARE=1 RUN_TRAIN=1 \
USE_VLLM=0 USE_UNSLOTH=0 LOAD_IN_4BIT=1 \
BATCH_SIZE=4 NUM_GENERATIONS=4 GRAD_ACCUM=2 \
MAX_PROMPT_LENGTH=24576 MAX_NEW_TOKENS=512 \
REPORT_TO="none" \
sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
```

#### 4.5.2 Train GRPO `no_cot`

```bash
cd /path/to/chehab
INPUT_JSONL="$GRPO_TRAIN_JSONL" \
PROMPT_TYPE="no_cot" \
POLICY_MODEL="/path/to/sft_no_cot/final_model" \
RUN_PREPARE=1 RUN_TRAIN=1 \
USE_VLLM=0 USE_UNSLOTH=0 LOAD_IN_4BIT=1 \
BATCH_SIZE=4 NUM_GENERATIONS=4 GRAD_ACCUM=2 \
MAX_PROMPT_LENGTH=24576 MAX_NEW_TOKENS=512 \
REPORT_TO="none" \
sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
```

#### 4.5.3 Train GRPO `indexed` from no-CoT-indexed SFT (your example)

```bash
cd /path/to/chehab
INPUT_JSONL="$GRPO_TRAIN_JSONL" \
PROMPT_TYPE="indexed" \
POLICY_MODEL="/path/to/sft_no_think_indexed/final_model" \
RUN_PREPARE=1 RUN_TRAIN=1 \
USE_VLLM=0 USE_UNSLOTH=0 LOAD_IN_4BIT=1 \
BATCH_SIZE=4 NUM_GENERATIONS=4 GRAD_ACCUM=2 \
MAX_PROMPT_LENGTH=24576 MAX_NEW_TOKENS=512 \
REPORT_TO="none" \
sbatch slurm_jobs/jobs/egraphs_benchmarks_grpo.sbatch
```

`indexed` is output format selection; the no-CoT behavior comes from the SFT checkpoint you use in `POLICY_MODEL`.

### 4.6 Constrained runs (fixed / Lagrangian)

Before submitting, prepare constrained HF dataset once:

```bash
cd /path/to/chehab
python scripts/prepare_grpo_dataset.py --input_jsonl "$GRPO_TRAIN_JSONL" --prompt_type "$FINAL_PROMPT" --output_dir "training/grpo/data/hf_dataset_constrained_$STAMP" --overwrite
```

Then submit fixed lambda:

```bash
cd /path/to/chehab
MODEL_PATH="/path/to/chehab/checkpoints/<chosen_model_run>/final_model" \
DATASET_PATH="/path/to/chehab/training/grpo/data/hf_dataset_constrained_$STAMP" \
PROMPT_TYPE="$FINAL_PROMPT" \
USE_LAGRANGIAN=false \
N_STEPS=100 GROUP_SIZE=4 \
BATCH_SIZE=4 GRAD_ACCUM=2 \
LEARNING_RATE=5e-5 \
sbatch slurm_jobs/jobs/run_constrained_grpo.sbatch
```

Then Lagrangian:

```bash
cd /path/to/chehab
MODEL_PATH="/path/to/chehab/checkpoints/<chosen_model_run>/final_model" \
DATASET_PATH="/path/to/chehab/training/grpo/data/hf_dataset_constrained_$STAMP" \
PROMPT_TYPE="$FINAL_PROMPT" \
USE_LAGRANGIAN=true \
N_STEPS=100 GROUP_SIZE=4 \
BATCH_SIZE=4 GRAD_ACCUM=2 \
LEARNING_RATE=5e-5 \
LAGRANGE_LR=0.01 \
sbatch slurm_jobs/jobs/run_constrained_grpo.sbatch
```

Use absolute paths for `MODEL_PATH` and `DATASET_PATH` in `sbatch` commands.

### 4.7 Build final comparison after jobs finish

```bash
cd /path/to/chehab
python scripts/build_comparison.py
```

---

## 5) One-Command Orchestrator (Optional)

If you prefer automatic branching in one run:

```bash
cd /path/to/chehab
python scripts/orchestrate_modular_pipeline.py \
  --grpo_train_jsonl "$GRPO_TRAIN_JSONL" \
  --sft_train_jsonl "$SFT_RAW_JSONL" \
  --start_model "$START_MODEL" \
  --base_model "$BASE_MODEL" \
  --benchmarks "$BENCHMARKS" \
  --n_eval 200 \
  --grpo_epochs 1 \
  --sft_epochs 1 \
  --constrained_steps 100 \
  --group_size 4
```

> Note: this orchestrator assumes compatible SFT data conversion flow. If your SFT variants are `messages` JSONL, use `scripts/messages_jsonl_to_hf.py` for explicit conversion as shown in Section 3.
>
> Also note: `egraphs_benchmarks_sft.sbatch` expects raw SFT JSONL (`input`/`output`) for `training/sft/prepare_data.py`.  
> It is not a drop-in trainer for `prepare_sft_data.py` outputs unless you convert those `messages` JSONL files first.

---

## 6) Outputs to check

- Baseline evals: `experiments/exp0_grpo_baseline/run_*/summary*.json`
- Step-2 sanity: `experiments/exp2a_sanity_current/run_*/summary*.json`, `experiments/exp2b_sanity_indexed/run_*/summary*.json`
- Constrained fixed: `experiments/exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json`
- Constrained Lagrangian: `experiments/exp3_constrained_grpo_lagrangian/run_*/final_metrics.json`
- Final table: `results_summary/comparison.json`
