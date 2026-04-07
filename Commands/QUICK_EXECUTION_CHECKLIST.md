# CHEHAB GRPO Pipeline: Quick Execution Checklist

**Purpose**: Fast reference during pipeline execution. For detailed explanations, see `SCIENTIFIC_ANALYSIS_AND_PIPELINE.md`.

---

## PHASE 1: CoT vs Non-CoT Ablation (2 hours, GPU)

### STEP 1A: Generate CoT & Non-CoT Data
```bash
# CoT variant
cd a:\chehab
python data_generation/main.py \
  --input egraphs/traces.json \
  --output data/processed/cot_thinking_baseline.jsonl \
  --provider openai --model gpt-4o \
  --reasoning_type cot --max_samples 400 --resume true

# Non-CoT variant
python data_generation/main.py \
  --input egraphs/traces.json \
  --output data/processed/no_cot_baseline.jsonl \
  --provider openai --model gpt-4o \
  --reasoning_type no_cot --max_samples 400 --resume false
```

**✓ Success**: Both files have 380+ examples

---

### STEP 1B: Reformat to SFT Training Format
```bash
cd a:\chehab
python scripts/prepare_sft_data.py \
  --cot_data data/processed/cot_thinking_baseline.jsonl \
  --no_cot_data data/processed/no_cot_baseline.jsonl \
  --format json \
  --output_dir data/processed/sft_datasets
```

**✓ Success**: 4 datasets created in `data/processed/sft_datasets/`

---

### STEP 1C: Train SFT Models (Parallel)

**Terminal 1: CoT model**
```bash
cd a:\chehab
python training/sft/train.py \
  --dataset_path data/processed/sft_datasets/sft_cot_json/hf_dataset \
  --output_dir training/sft/outputs/sft_cot_json \
  --artifact_dir checkpoints --artifact_name sft_cot_json \
  --epochs 1 --batch_size 4 --learning_rate 2e-5 \
  --max_seq_length 4096 --save_steps 100 --eval_steps 50 \
  --warmup_steps 10 --use_wandb true --project_name chehab_grpo_phase1
```

**Terminal 2: Non-CoT model**
```bash
cd a:\chehab
python training/sft/train.py \
  --dataset_path data/processed/sft_datasets/sft_no_cot_json/hf_dataset \
  --output_dir training/sft/outputs/sft_no_cot_json \
  --artifact_dir checkpoints --artifact_name sft_no_cot_json \
  --epochs 1 --batch_size 4 --learning_rate 2e-5 \
  --max_seq_length 4096 --save_steps 100 --eval_steps 50 \
  --warmup_steps 10 --use_wandb true --project_name chehab_grpo_phase1
```

**✓ Success**: Both checkpoints saved, loss decreased >50%

---

### STEP 1D: Test Both Models (50 expressions each)

```bash
# CoT test
cd a:\chehab
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/sft_cot_json \
  --test_expressions_path egraphs/traces.json \
  --n 50 --output_dir experiments/exp0_phase1_cot \
  --prompt_type cot --batch_size 4

# Non-CoT test
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/sft_no_cot_json \
  --test_expressions_path egraphs/traces.json \
  --n 50 --output_dir experiments/exp0_phase1_no_cot \
  --prompt_type no_cot --batch_size 4
```

**✓ Success**: Both produce `per_expression.jsonl` files

---

### STEP 1E: Make Decision

```bash
# Quick metric comparison
python <<EOF
import json
def get_metrics(file):
    valid, total = 0, 0
    costs = []
    with open(file) as f:
        for line in f:
            data = json.loads(line)
            total += 1
            if data.get('valid_action'):
                valid += 1
            costs.append(data.get('cost_delta', 0))
    return {
        'valid_rate': valid/total,
        'avg_cost_delta': sum(costs)/len(costs),
        'cost_std': (sum((x - sum(costs)/len(costs))**2 for x in costs) / len(costs))**0.5
    }

cot = get_metrics('experiments/exp0_phase1_cot/per_expression.jsonl')
no_cot = get_metrics('experiments/exp0_phase1_no_cot/per_expression.jsonl')

print(f"CoT:    {cot['valid_rate']:.1%} valid, {cot['avg_cost_delta']:+.3f} cost")
print(f"No-CoT: {no_cot['valid_rate']:.1%} valid, {no_cot['avg_cost_delta']:+.3f} cost")

delta = cot['valid_rate'] - no_cot['valid_rate']
if delta > 0.05:
    print("✓ KEEP CoT (>5% better)")
    model = "sft_cot_json"
elif delta < -0.05:
    print("✗ DROP CoT (Non-CoT >5% better)")
    model = "sft_no_cot_json"
else:
    print("≈ DEFAULT to CoT")
    model = "sft_cot_json"

with open('PHASE1_DECISION.txt', 'w') as f:
    f.write(f"BEST_SFT={model}\n")
EOF
```

**→ NEXT: Use `BEST_SFT` value for PHASE 2**

---

## PHASE 2: Format Validation & Fine-Tuning (1 hour, GPU)

### STEP 2A: Sanity Check on Indexed Format

```bash
# Get BEST_SFT from previous decision
BEST_SFT=$(grep BEST_SFT PHASE1_DECISION.txt | cut -d= -f2)

cd a:\chehab
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/$BEST_SFT \
  --test_expressions_path egraphs/traces.json \
  --n 50 --output_dir experiments/exp0_phase2_indexed_test \
  --prompt_type indexed --batch_size 4
```

**Check result**:
```bash
python <<EOF
import json
with open('experiments/exp0_phase2_indexed_test/per_expression.jsonl') as f:
    valid = sum(1 for line in f if json.loads(line).get('valid_action'))
    total = sum(1 for _ in open('experiments/exp0_phase2_indexed_test/per_expression.jsonl'))
    rate = valid / total
    print(f"Indexed format valid rate: {rate:.1%}")
    if rate > 0.7:
        print("✓ PASS - no fine-tune needed")
    else:
        print("⚠ BORDERLINE - fine-tune needed")
EOF
```

**Outcomes**:
- ✓ >70%: Skip to STEP 2C
- ⚠ 50-70%: Run STEP 2B
- ✗ <50%: STOP - debug SFT

---

### STEP 2B: Fine-Tune on Indexed Format (if needed)

```bash
BEST_SFT=$(grep BEST_SFT PHASE1_DECISION.txt | cut -d= -f2)

cd a:\chehab
python training/sft/train.py \
  --dataset_path data/processed/sft_datasets/sft_${BEST_SFT}_indexed/hf_dataset \
  --model_name_or_path checkpoints/$BEST_SFT \
  --output_dir training/sft/outputs/${BEST_SFT}_indexed_finetuned \
  --artifact_dir checkpoints --artifact_name ${BEST_SFT}_indexed \
  --epochs 1 --batch_size 4 --learning_rate 1e-5 \
  --max_seq_length 4096 --save_steps 50 --eval_steps 25 --warmup_steps 5
```

**✓ Success**: Checkpoint saved without divergence

---

### STEP 2C: Re-test (if fine-tuned)

```bash
BEST_SFT=$(grep BEST_SFT PHASE1_DECISION.txt | cut -d= -f2)

cd a:\chehab
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/${BEST_SFT}_indexed \
  --test_expressions_path egraphs/traces.json \
  --n 50 --output_dir experiments/exp0_phase2_indexed_retested \
  --prompt_type indexed --batch_size 4
```

**Requirement**: >70% valid rate

---

### STEP 2D: Select Model for Phase 3

```bash
# Determine which model to use
bash <<'EOF'
BEST_SFT=$(grep BEST_SFT PHASE1_DECISION.txt | cut -d= -f2)
if [ -d "checkpoints/${BEST_SFT}_indexed" ]; then
    SELECTED_SFT="${BEST_SFT}_indexed"
    echo "Using fine-tuned: $SELECTED_SFT"
else
    SELECTED_SFT="$BEST_SFT"
    echo "Using original: $SELECTED_SFT"
fi
echo "SELECTED_SFT=$SELECTED_SFT" > PHASE2_DECISION.txt
EOF
```

---

## PHASE 3: GRPO Training - Scalarized (1.5 hours, GPU)

### STEP 3A: Prepare GRPO Data

```bash
SELECTED_SFT=$(grep SELECTED_SFT PHASE2_DECISION.txt | cut -d= -f2)

cd a:\chehab
python scripts/prepare_grpo_data.py \
  --sft_model_path checkpoints/$SELECTED_SFT \
  --expressions_path egraphs/traces.json \
  --output_dir data/processed/grpo_training \
  --n_samples 350 --num_workers 4 --batch_size 8
```

**✓ Success**: 340+ samples in `data/processed/grpo_training/training_data.pkl`

---

### STEP 3B: Train GRPO (50 steps)

```bash
cd a:\chehab
python training/grpo/train.py \
  --dataset_path data/processed/grpo_training/training_data.pkl \
  --output_dir training/grpo/outputs/grpo_scalarized \
  --artifact_dir checkpoints --artifact_name grpo_scalarized \
  --num_train_steps 50 --batch_size 16 --learning_rate 1e-4 \
  --reward_weight 0.6 --validity_weight 0.25 --format_weight 0.15 \
  --use_lagrangian false --num_groups 8 --group_by_strategy complexity \
  --seed 42 --log_every 5 --save_every 10 \
  --use_wandb true --project_name chehab_grpo_phase3
```

**Monitor** (every 10 steps):
```bash
tail -f training/grpo/outputs/grpo_scalarized/train.log | grep -E "(Step|valid|reward_std)"
```

**Key signs**:
- ✓ valid_rate: 50% → 84%
- ✓ reward_std: >0.1
- ✓ cost improving (positive delta)
- ✗ valid_rate stuck <55% → SFT issue, back to PHASE 2
- ✗ reward_std <0.05 → adjust λ weights

---

### STEP 3C: Evaluate GRPO-Scalarized

```bash
cd a:\chehab
python scripts/eval_grpo_model.py \
  --model_path checkpoints/grpo_scalarized \
  --test_expressions_path egraphs/traces.json \
  --n_test 50 --output_dir experiments/eval_grpo_scalarized \
  --batch_size 4 --use_greedy_decoding true
```

**Check gates**:
```bash
python <<EOF
import json, numpy as np
with open('experiments/eval_grpo_scalarized/per_expression.jsonl') as f:
    lines = [json.loads(line) for line in f]
valid_rate = sum(1 for l in lines if l.get('valid_action')) / len(lines)
costs = [l.get('cost_after', 0) - l.get('cost_before', 0) for l in lines]
avg_cost = np.mean(costs)
print(f"Valid: {valid_rate:.1%}, Cost Δ: {avg_cost:+.3f}")
print("✓ PASS" if valid_rate > 0.8 and avg_cost > 0.05 else "✗ FAIL")
EOF
```

**Success criteria**:
- ✓ valid_rate >80%
- ✓ avg_cost_improvement >5%  
- ✓ Proceed to PHASE 4

---

## PHASE 4: GRPO with Lagrangian (2.5 hours, GPU)

### STEP 4A: Train GRPO Lagrangian (200 steps)

```bash
cd a:\chehab
python training/grpo/train.py \
  --dataset_path data/processed/grpo_training/training_data.pkl \
  --output_dir training/grpo/outputs/grpo_lagrangian \
  --artifact_dir checkpoints --artifact_name grpo_lagrangian \
  --num_train_steps 200 --batch_size 16 --learning_rate 1e-4 \
  --use_lagrangian true \
  --initial_lambda_validity 0.2 --initial_lambda_format 0.1 \
  --lambda_update_rule quadratic_decay \
  --num_groups 8 --group_by_strategy complexity \
  --seed 42 --log_every 5 --save_every 20 \
  --use_wandb true --project_name chehab_grpo_phase4
```

**Monitor trajectories** (every 50 steps):
```bash
python <<EOF
import csv
with open('training/grpo/outputs/grpo_lagrangian/losses.csv') as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        if int(row['step']) % 50 == 0:
            print(f"Step {row['step']}: λ_valid={float(row['lambda_validity']):.3f}, "
                  f"valid%={float(row['valid_rate'])*100:.1f}, "
                  f"cost_δ={float(row['avg_cost_delta']):+.3f}")
EOF
```

**Expected pattern**:
```
Step 0:    λ_valid=0.200, valid%=50%, cost_δ=-0.5%
Step 50:   λ_valid=0.191, valid%=65%, cost_δ=+2%
Step 100:  λ_valid=0.156, valid%=80%, cost_δ=+6%
Step 150:  λ_valid=0.081, valid%=87%, cost_δ=+8%
Step 200:  λ_valid=0.005, valid%=88%, cost_δ=+8.6%
```

**Critical checks**:
- ✓ λ_validity decreasing (0.2 → 0.01)
- ✓ valid_rate increasing, then plateaus >85%
- ✓ cost_delta increasing
- ✗ λ_validity stuck at 0.2 → constraints not learned (back to PHASE 2)
- ✗ λ_validity oscillating → reduce update_rate to 0.005

---

### STEP 4B: Final Evaluation (100 expressions)

```bash
cd a:\chehab
python scripts/eval_grpo_model.py \
  --model_path checkpoints/grpo_lagrangian \
  --test_expressions_path egraphs/traces.json \
  --n_test 100 --output_dir experiments/eval_grpo_lagrangian \
  --batch_size 4 --use_greedy_decoding true \
  --compute_statistics true
```

**Collect final metrics**:
```bash
python <<EOF
import json, numpy as np
def analyze(file):
    lines = [json.loads(line) for line in open(file)]
    valid_rate = sum(1 for l in lines if l.get('valid_action')) / len(lines)
    costs = [l.get('cost_after', 0) - l.get('cost_before', 0) for l in lines]
    return {
        'valid_rate': valid_rate,
        'avg_cost_delta': np.mean(costs),
        'std_cost_delta': np.std(costs),
    }

lag = analyze('experiments/eval_grpo_lagrangian/per_expression.jsonl')
print(f"\n{'='*50}")
print(f"  LAGRANGIAN FINAL RESULTS")
print(f"{'='*50}")
print(f"  Valid Action Rate:  {lag['valid_rate']:.1%}")
print(f"  Avg Cost Δ:         {lag['avg_cost_delta']:+.3f} ({lag['avg_cost_delta']*100:+.1f}%)")
print(f"  Cost Std Dev:       {lag['std_cost_delta']:.3f}")
print(f"{'='*50}")
print("✓ SUCCESS" if lag['valid_rate'] > 0.85 and lag['avg_cost_delta'] > 0.08 else "⚠ CHECK")
EOF
```

**Final gates**:
- ✓ valid_rate >85%
- ✓ avg_cost_delta >8%
- ✓ All models saved

---

## PHASE 5: Final Comparison & Analysis (2 hours)

### STEP 5A: Evaluate All Models

```bash
cd a:\chehab
for model in "sft_${SELECTED_SFT}" "grpo_scalarized" "grpo_lagrangian"; do
  echo "Evaluating $model..."
  python scripts/eval_grpo_model.py \
    --model_path checkpoints/$model \
    --test_expressions_path egraphs/traces.json \
    --n_test 100 --output_dir experiments/final_eval_${model} \
    --batch_size 4 --use_greedy_decoding true
done
```

---

### STEP 5B: Generate Comparison Table

```bash
python <<'EOF'
import json, numpy as np

models = ['sft_*', 'grpo_scalarized', 'grpo_lagrangian']
results = {}

for model in models:
    lines = [json.loads(line) for line in open(f'experiments/final_eval_{model}/per_expression.jsonl')]
    valid = sum(1 for l in lines if l.get('valid_action')) / len(lines)
    costs = [l.get('cost_after', 0) - l.get('cost_before', 0) for l in lines]
    results[model] = {
        'valid': f"{valid:.1%}",
        'mean_cost': f"{np.mean(costs):+.3f}",
        'std_cost': f"{np.std(costs):.3f}",
    }

print("\n| Model | Valid Rate | Avg Cost Δ | Std |")
print("|-------|------------|-----------|-----|")
for model, m in results.items():
    print(f"| {model:<20} | {m['valid']:>10} | {m['mean_cost']:>9} | {m['std_cost']:>5} |")
EOF
```

**Save results**:
```bash
echo "Final comparison saved to results_summary/FINAL_RESULTS.md"
```

---

### STEP 5C: Archive Models

```bash
tar -czf checkpoints_final.tar.gz checkpoints/
echo "Models archived: checkpoints_final.tar.gz"
```

---

## QUICK REFERENCES

### If Something Fails

| Error | Likely Cause | Fix |
|-------|-----------|-----|
| GPU out of memory | Model too large | Reduce batch_size (4→2) |
| NaN in loss | Learning rate too high | Reduce to 1e-5 |
| valid_rate stuck <60% | SFT not learning constraints | Back to PHASE 2, retrain |
| λ_validity oscillating | Update too aggressive | Reduce update_rate to 0.005 |
| cost_improvement negative | Reward weights wrong | Increase reward_weight to 0.7 |

### Key Metrics to Watch

```
✓ GOOD:                    ✗ BAD:
valid_rate >85%           valid_rate <70%
reward_std >0.1           reward_std <0.08
cost improving            cost stalled
λ_validity ↓              λ_validity constant
format >90%               format <80%
```

### Time-Based Checkpoints

- After PHASE 1 (2h): Decide CoT strategy
- After PHASE 2 (3h): Format validated, SFT ready for GRPO
- After PHASE 3 (4.5h): Baseline GRPO working
- After PHASE 4 (7h): Final Lagrangian model ready
- After PHASE 5 (9h): All results documented

---

**Status**: Ready to execute. Start with PHASE 1, STEP 1A.

