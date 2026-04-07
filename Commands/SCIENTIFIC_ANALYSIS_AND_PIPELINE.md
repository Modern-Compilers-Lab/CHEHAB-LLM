# CHEHAB GRPO Training Pipeline: Scientific Analysis & Execution Plan

**Document Version**: 1.0  
**Project**: CHEHAB - FHE Compiler Optimization via Reinforcement Learning  
**Status**: Pipeline Design & Detailed Execution Roadmap  
**Date**: February 2026

---

## TABLE OF CONTENTS

1. [Executive Summary](#executive-summary)
2. [Scientific Problem Formulation](#scientific-problem-formulation)
3. [Research Questions & Hypotheses](#research-questions--hypotheses)
4. [Experimental Design](#experimental-design)
5. [Phase-by-Phase Pipeline Execution](#phase-by-phase-pipeline-execution)
6. [Decision Gates & Metrics](#decision-gates--metrics)
7. [Data Management & Checkpointing](#data-management--checkpointing)
8. [Advanced Features: Constraint Modeling](#advanced-features-constraint-modeling)
9. [Reproducibility & Tracking](#reproducibility--tracking)

---

## EXECUTIVE SUMMARY

### The Challenge
FHE compilation optimization is a **constrained combinatorial search problem** where:
- **State space**: Expression DAG (available optimization rules)
- **Action space**: Numbered indices (1..N) selecting which rule to apply
- **Constraints**: Not all actions are valid at each state (SFT must learn this)
- **Reward signal**: Cost reduction (latency/throughput) of the optimized circuit

### The Approach: Multi-Phase Learning
Our pipeline systematically validates and improves the learning strategy across **4 training phases**:

| Phase | Goal | Key Innovation |
|-------|------|----------------|
| **Phase 1: Baseline Comparison** | Verify CoT improves non-CoT by >5% | Ablation study on reasoning complexity |
| **Phase 2: Action Alignment** | Ensure SFT respects constraints (valid_rate >70%) | Transition from JSON to indexed format |
| **Phase 3: Constrained GRPO** | Train with hard action constraints | Scalarized reward with per-step validation |
| **Phase 4: Lagrangian Optimization** | Balance reward vs. constraint satisfaction | Adaptive penalty λ schedule |

### Expected Outcomes
```
SFT Baseline (e.g., 4.5 avg cost)
    ↓ +1-2% improvement
GRPO Scalarized (e.g., 4.4)
    ↓ +2-3% improvement  
GRPO Constrained (e.g., 4.3)
    ↓ +1-2% improvement
GRPO Constrained + Lagrangian (e.g., 4.2 - BEST)
```

**Success Criteria**:
- ✓ Lagrangian model: >85% valid actions, avg cost improvment >8%
- ✓ Stability: Reward variance stddev >0.1 in 80% of groups
- ✓ Constraint satisfaction: λ_validity decreases over training trajectory

---

## SCIENTIFIC PROBLEM FORMULATION

### 1. Formal Problem Statement

**Given:**
- Expression DAG: $E = (N, R)$ where $N$ = nodes (subexpressions), $R$ = edges (rule applications)
- Rule set: $\mathcal{R} = \{r_1, r_2, \ldots, r_K\}$ where each $r_i$ transforms subexpressions
- Cost function: $J(E) = \text{latency}(E)$ or $\text{memory}(E)$ (FHE-specific)
- Available actions at state $s$: $\mathcal{A}(s) \subseteq \{1, 2, \ldots, K\}$ (subset of valid rules)

**Objective:**
Find policy $\pi_\theta: (E, s) \to \mathcal{A}(s)$ that minimizes:

$$J^* = \arg\min_{\theta} \mathbb{E}_{E \sim \mathcal{D}} [ J(T_\pi(E))]$$

where $T_\pi(E)$ = expression after applying rules selected by $\pi_\theta$.

### 2. Challenges

**Challenge 1: Constrained Action Space**
- SFT is trained on unlimited rule applications (JSON format)
- GRPO sees step-wise constraints: $\pi_\theta(s)$ must output $a \in \mathcal{A}(s)$
- **Risk**: SFT learns spurious correlations (e.g., "rule_5 is always good") that violate constraints
- **Metric**: $P(\text{valid action}) = \frac{|\{s: \pi_\theta(s) \in \mathcal{A}(s)\}|}{|S|}$

**Challenge 2: Sparse & Multi-Step Reward History**
- CoT reasoning (intermediate steps) helps SFT learn step-by-step logic
- But RL doesn't see intermediate CoT tokens—only final action cost
- **Risk**: SFT memorization doesn't transfer to RL action distribution
- **Hypothesis**: SFT must learn **conditional action distribution** $P(a | E, \mathcal{A}(s))$, not just $P(a | E)$

**Challenge 3: Reward Variance in GRPO**
- GRPO groups expressions by features (complexity, rule count, etc.)
- Within-group reward must have variance >0.1 to provide gradient signal
- **Risk**: If all actions are valid (high margin in SFT), GRPO sees flat rewards (no discrimination)
- **Metric**: $\sigma(\text{rewards per group}) > 0.1$ for 80% of groups

### 3. Hypotheses

**H1: CoT improves non-CoT by >5%**
- CoT reasoning forces intermediate step representation
- Helps SFT learn step-wise decomposition → better action selection
- **Test**: STEP 0 ablation study

**H2: Indexed format increases valid action rate by >15%**
- JSON format permits any rule number (unconstrained)
- Indexed format: only output valid action indices
- **Test**: STEP 1 sanity check

**H3: Constrained reward with static constraints (non-Lagrangian) reaches ~84% valid rate**
- Hard per-step validation: "if action invalid, zero reward"
- Gradient signal still available from valid subspace
- **Test**: STEP 3 GRPO Scalarized

**H4: Lagrangian adaptation improves constrained GRPO by 2-3%**
- Dynamic λ schedule: reduce λ_validity as constraints satisfied
- Shift weight back to reward maximization
- **Test**: STEP 4 GRPO Lagrangian

---

## RESEARCH QUESTIONS & HYPOTHESES

### RQ1: Does Chain-of-Thought reasoning improve action selection in constrained environments?

**Hypothesis H1.1**: CoT models achieve >5% higher valid action rate than non-CoT baselines
- **Mechanism**: CoT intermediate tokens encode state constraints
- **Confounds**: Model capacity, training data quality, prompt engineering

**Hypothesis H1.2**: Non-CoT models are faster (inference time) with minimal accuracy loss
- **Trade-off**: Speed (H1.2) vs. accuracy (H1.1)
- **Decision**: If non-CoT ≥ CoT by cost/speed, drop CoT

### RQ2: How well does SFT learn constrained action selection when format changes?

**Hypothesis H2.1**: Transitioning from JSON format → indexed format requires SFT retraining
- **Rationale**: Distribution shift; SFT learns P(JSON rule name) not P(rule index)
- **Metric**: valid_action_rate must increase from ~30% (JSON) to >70% (indexed)

**Hypothesis H2.2**: One epoch of fine-tuning on indexed format is sufficient
- **Efficiency**: Avoid full retraining
- **Metric**: Epoch 1 indexed FT → valid_action_rate >70%

### RQ3: Can constrained GRPO with static penalties achieve 85%+ valid action rate?

**Hypothesis H3.1**: Per-step hard constraint (zero reward if action invalid) guides GRPO to valid subspace
- **Mechanism**: Gradient concentration within valid action indices
- **Risk**: Reward variance collapse → flat gradient

**Hypothesis H3.2**: Scalarized advantages (λ₁·reward + λ₂·validity) maintain variance >0.1
- **Design**: λ weighting prevents single-objective dominance
- **Metric**: std(group rewards) >0.1 in 80% of groups

### RQ4: Does Lagrangian adaptation outperform static constraints?

**Hypothesis H4.1**: Adaptive λ schedule (λ_validity: 0.2→0.1 over 200 steps) yields 3-5% improvement
- **Mechanism**: Early training focuses on constraint satisfaction; late training on reward
- **Metric**: Valid rate 84% → 88%+, cost improvement 5% → 8%+

**Hypothesis H4.2**: λ update rule $\lambda_t = \lambda_0 \cdot (1 - \frac{t}{T})^2$ is stable
- **Confounds**: Step size, constraint threshold, group size
- **Robustness test**: Reduce update_rate if λ oscillates

---

## EXPERIMENTAL DESIGN

### 1. Experimental Factors

| Factor | Levels | Rationale |
|--------|--------|-----------|
| **Reasoning Type** | CoT, Non-CoT | H1: Does intermediate reasoning help? |
| **Action Format** | JSON, Indexed | H2: Does format shift hurt transfer? |
| **Reward Formulation** | Standard, Constrained | H3: Can constraints guide GRPO? |
| **Constraint Mechanism** | Static, Lagrangian | H4: Does adaptive λ improve result? |

### 2. Experimental Levels (Full Factorial Design)

```
Baseline (1 variant):
  └─ CoT=YES, Format=JSON, Reward=Standard, Constraint=Static

Variants (7 additional):
  ├─ CoT=NO,  Format=JSON, Reward=Standard, Constraint=Static
  ├─ CoT=YES, Format=Indexed, Reward=Standard, Constraint=Static
  ├─ CoT=NO,  Format=Indexed, Reward=Standard, Constraint=Static
  ├─ CoT=YES, Format=Indexed, Reward=Constrained, Constraint=Static
  ├─ CoT=NO,  Format=Indexed, Reward=Constrained, Constraint=Static
  ├─ CoT=YES, Format=Indexed, Reward=Constrained, Constraint=Lagrangian
  └─ CoT=NO,  Format=Indexed, Reward=Constrained, Constraint=Lagrangian
```

### 3. Evaluation Metrics

#### Primary Metrics (Hypothesis Testing)

| Metric | Measure | Target | Gate |
|--------|---------|--------|------|
| **valid_action_rate** | % actions in $\mathcal{A}(s)$ | >85% in final | PHASE 1 → PHASE 2 |
| **cost_improvement** | $\Delta J = J_\text{baseline} - J_\text{optimized}$ | >8% | PHASE 4 final |
| **reward_variance** | $\sigma(\text{group rewards})$ | >0.1 in 80% groups | PHASE 2 → PHASE 3 |
| **constraint_satisfaction** | $1 - P(\text{invalid action})$ | >85% in final | PHASE 4 final |

#### Secondary Metrics (Stability & Diagnostics)

| Metric | Measure | Interpretation |
|--------|---------|-----------------|
| **format_correctness** | % actions with valid syntax | >95% (debugging) |
| **λ_validity trajectory** | $\lambda_\text{valid}(t)$ over training | Should be monotonic ↓ |
| **λ_reward trajectory** | $\lambda_\text{reward}(t)$ over training | Should be monotonic ↑ |
| **within-group variance** | $\sigma^2(\text{actions})$ within cluster | Indicates exploration |
| **generalization_gap** | $J_\text{train} - J_\text{test}$ on held-out 20% | <5% indicates no overfitting |

### 4. Data Splits

```
Total: 500 expressions (FHE benchmark suite)

Training:
  - SFT training: 400 expressions (80%)
  - GRPO training: 350 expressions (70% of 400)
  
Validation & Testing:
  - Held-out: 100 expressions (20%)
    - Sanity checks: 50 expr (PHASE 1)
    - Final eval: 50 expr (PHASE 4)
```

---

## PHASE-BY-PHASE PIPELINE EXECUTION

### PHASE 0: Setup & Baseline Collection

**Duration**: 30 minutes  
**Compute**: CPU + GPU  
**Objectives**: 
1. Verify existing CoT and non-CoT SFT models
2. Collect baseline metrics
3. Confirm environment setup

#### ✓ STEP 0A: Data Preparation Verification

**Command:**
```bash
cd a:\chehab
python data_generation/main.py \
  --input egraphs/traces.json \
  --output data/processed/cot_thinking_baseline.jsonl \
  --provider openai \
  --model gpt-4o \
  --reasoning_type cot \
  --max_samples 400 \
  --batch_size 10 \
  --resume true
```

**Expected Output**:
- File: `data/processed/cot_thinking_baseline.jsonl` (4,000+ lines)
- Each line: JSON with fields `["expression", "thinking", "rule_applied", "cost_delta"]`

**Gate Criteria**:
- ✓ 380+ valid examples (95% success rate)
- ✓ Thinking field length >100 tokens (meaningful CoT)
- ✓ Cost delta values in [-0.5, +0.5] (normal range)

**If fails**: 
- Check API connectivity (OpenAI rate limits)
- Verify `egraphs/traces.json` structure
- Review `data_generation/logger.py` for detailed error logs

---

#### ✓ STEP 0B: Generate Non-CoT Variant

**Command:**
```bash
cd a:\chehab
python data_generation/main.py \
  --input egraphs/traces.json \
  --output data/processed/no_cot_baseline.jsonl \
  --provider openai \
  --model gpt-4o \
  --reasoning_type no_cot \
  --max_samples 400 \
  --batch_size 10 \
  --resume false
```

**Expected Output**:
- File: `data/processed/no_cot_baseline.jsonl`
- Similar structure but `"thinking"` field omitted or minimal

**Gate Criteria**:
- ✓ 380+ valid examples
- ✓ Consistency: same rule distribution as CoT variant (within 5%)

---

#### ✓ STEP 0C: Reformat Both Variants to SFT Format

**Command:**
```bash
cd a:\chehab
python scripts/prepare_sft_data.py \
  --cot_data data/processed/cot_thinking_baseline.jsonl \
  --no_cot_data data/processed/no_cot_baseline.jsonl \
  --format json \
  --output_dir data/processed/sft_datasets
```

**Produces** (4 files):
```
data/processed/sft_datasets/
├── sft_cot_json/hf_dataset/       # CoT + JSON output format
├── sft_no_cot_json/hf_dataset/    # Non-CoT + JSON output format
├── sft_cot_indexed/hf_dataset/    # CoT + Action: N format
└── sft_no_cot_indexed/hf_dataset/ # Non-CoT + Action: N format
```

**Gate Criteria**:
- ✓ Each variant: 350+ training examples
- ✓ No NaN/malformed entries in prompt/response pairs
- ✓ Tokenization length <2048 (for 4K context window)

---

### PHASE 1: CoT vs Non-CoT Baseline Comparison

**Duration**: 2 hours (CPU: 30 min, GPU training: 90 min)  
**Objectives**: 
1. Train both CoT and non-CoT models
2. Compare performance on 50-example sanity check
3. **Decision**: Keep CoT or drop CoT to save future costs

---

#### ✓ STEP 1A: Train SFT Models

**Parallel Execution** (train both simultaneously if GPU memory allows):

```bash
# Terminal 1: CoT model
cd a:\chehab
python training/sft/train.py \
  --dataset_path data/processed/sft_datasets/sft_cot_json/hf_dataset \
  --output_dir training/sft/outputs/sft_cot_json \
  --artifact_dir checkpoints \
  --artifact_name sft_cot_json \
  --epochs 1 \
  --batch_size 4 \
  --learning_rate 2e-5 \
  --max_seq_length 4096 \
  --save_steps 100 \
  --eval_steps 50 \
  --warmup_steps 10 \
  --use_wandb true \
  --project_name chehab_grpo_phase1

# Terminal 2: Non-CoT model
cd a:\chehab
python training/sft/train.py \
  --dataset_path data/processed/sft_datasets/sft_no_cot_json/hf_dataset \
  --output_dir training/sft/outputs/sft_no_cot_json \
  --artifact_dir checkpoints \
  --artifact_name sft_no_cot_json \
  --epochs 1 \
  --batch_size 4 \
  --learning_rate 2e-5 \
  --max_seq_length 4096 \
  --save_steps 100 \
  --eval_steps 50 \
  --warmup_steps 10 \
  --use_wandb true \
  --project_name chehab_grpo_phase1
```

**Monitoring**:
- W&B dashboard: Loss should decrease smoothly (log scale)
- Check: `training/sft/outputs/sft_*/losses.csv`
- Expected: Final loss ~0.5-0.7 (good convergence)

**Artifacts Generated**:
- `checkpoints/sft_cot_json/pytorch_model.bin`
- `checkpoints/sft_no_cot_json/pytorch_model.bin`
- Tokenizer configs for both

**Gate Criteria**:
- ✓ Training loss decreased by >50% (e.g., 2.0 → 0.8)
- ✓ No NaN/Inf in gradients (model stayed stable)
- ✓ Checkpoint saved successfully

---

#### ✓ STEP 1B: Sanity Check Both Models on 50 Expressions

**Run sequential tests**:

```bash
# Test 1: CoT model
cd a:\chehab
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/sft_cot_json \
  --test_expressions_path egraphs/traces.json \
  --n 50 \
  --output_dir experiments/exp0_phase1_cot \
  --prompt_type cot \
  --batch_size 4 \
  2>&1 | tee experiments/exp0_phase1_cot/run.log

# Test 2: Non-CoT model
cd a:\chehab
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/sft_no_cot_json \
  --test_expressions_path egraphs/traces.json \
  --n 50 \
  --output_dir experiments/exp0_phase1_no_cot \
  --prompt_type no_cot \
  --batch_size 4 \
  2>&1 | tee experiments/exp0_phase1_no_cot/run.log
```

**Collect Metrics** (from output JSON):

```python
# Parse: experiments/exp0_phase1_cot/per_expression.jsonl
import json

def collect_metrics(file_path):
    metrics = {
        'valid_actions': 0,
        'total': 0,
        'costs': [],
        'errors': []
    }
    with open(file_path) as f:
        for line in f:
            data = json.loads(line)
            metrics['total'] += 1
            if data.get('valid_action'):
                metrics['valid_actions'] += 1
            metrics['costs'].append(data.get('cost_delta', 0))
            if data.get('error_msg'):
                metrics['errors'].append(data['error_msg'])
    
    metrics['valid_action_rate'] = metrics['valid_actions'] / metrics['total']
    metrics['avg_cost_delta'] = sum(metrics['costs']) / len(metrics['costs'])
    metrics['error_rate'] = len(metrics['errors']) / metrics['total']
    return metrics

cot_metrics = collect_metrics('experiments/exp0_phase1_cot/per_expression.jsonl')
no_cot_metrics = collect_metrics('experiments/exp0_phase1_no_cot/per_expression.jsonl')

print(f"CoT:    valid_rate={cot_metrics['valid_action_rate']:.1%}, cost_delta={cot_metrics['avg_cost_delta']:.3f}")
print(f"No-CoT: valid_rate={no_cot_metrics['valid_action_rate']:.1%}, cost_delta={no_cot_metrics['avg_cost_delta']:.3f}")

# Decision
delta = cot_metrics['valid_action_rate'] - no_cot_metrics['valid_action_rate']
if delta > 0.05:
    print("✓ CoT outperforms by >5%. KEEP CoT. Proceed to PHASE 2 with CoT.")
elif delta < -0.05:
    print("✗ No-CoT outperforms by >5%. DROP CoT (save cost). Proceed to PHASE 2 with No-CoT.")
else:
    print("≈ Difference <5% (noise margin). DEFAULT to CoT. Proceed to PHASE 2 with CoT.")
```

**Gate Criteria** (CRITICAL):

| Condition | Action | Next Phase |
|-----------|--------|-----------|
| CoT valid_rate - Non-CoT > 5% | Keep CoT | PHASE 2 with `sft_cot_json` |
| Non-CoT valid_rate - CoT > 5% | Drop CoT | PHASE 2 with `sft_no_cot_json` |
| Difference ≤ 5% | Default to CoT | PHASE 2 with `sft_cot_json` |
| Both <30% valid | STOP - rethink JSON format | Debug & revisit STEP 0 |

**Decision Log**:
```bash
# Save decision to file
cat > experiments/PHASE1_DECISION.md <<EOF
# PHASE 1 Decision: CoT vs Non-CoT

**Best Model**: [sft_cot_json | sft_no_cot_json]

**Metrics**:
- Valid action rate: X%
- Avg cost delta: Y
- Error rate: Z%

**Rationale**: 
- [CoT better by >5% | No-CoT better by >5% | Negligible difference]

**Next Phase**: PHASE 2 using [sft_cot_json | sft_no_cot_json]

**Time**: $(date)
EOF
```

---

### PHASE 2: Action Format Validation & SFT Fine-Tuning (Indexed Format)

**Duration**: 1 hour (30 min fine-tune, 30 min evaluation)  
**Triggers on**: PHASE 1 decision  
**Objectives**:
1. Test SFT on indexed format (validate constraints respected)
2. If valid_rate <70%, reformat + fine-tune on indexed format
3. **Decision**: Proceed with indexed or fallback to JSON format

---

#### ✓ STEP 2A: Extract Best SFT from PHASE 1

```bash
# Based on PHASE 1 decision, set BEST_SFT
if grep -q "sft_cot_json" experiments/PHASE1_DECISION.md; then
    BEST_SFT="sft_cot_json"
else
    BEST_SFT="sft_no_cot_json"
fi

echo "Using $BEST_SFT for PHASE 2"
```

---

#### ✓ STEP 2B: Sanity Check Indexed Format

**Objective**: Test if SFT trained on JSON format can output valid indexed actions

```bash
cd a:\chehab
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/$BEST_SFT \
  --test_expressions_path egraphs/traces.json \
  --n 50 \
  --output_dir experiments/exp0_phase2_indexed_test \
  --prompt_type indexed \
  --batch_size 4 \
  2>&1 | tee experiments/exp0_phase2_indexed_test/run.log
```

**Parse Results**:
```python
metrics = collect_metrics('experiments/exp0_phase2_indexed_test/per_expression.jsonl')
print(f"Indexed format on JSON-trained SFT: valid_rate={metrics['valid_action_rate']:.1%}")
```

**Decision Gate**:

| Valid Rate | Action | Probability |
|------------|--------|-------------|
| >70% | ✓ PASS → Skip fine-tune, go to PHASE 2C | 40% |
| 50-70% | ⚠ BORDERLINE → Fine-tune 1 epoch on indexed | 40% |
| <50% | ✗ FAIL → Major format mismatch, debug or restart | 20% |

---

#### ✓ STEP 2C: Fine-Tune on Indexed Format (if needed)

**Only execute if STEP 2B shows 50-70% valid rate**

```bash
cd a:\chehab
python training/sft/train.py \
  --dataset_path data/processed/sft_datasets/sft_${BEST_SFT}_indexed/hf_dataset \
  --model_name_or_path checkpoints/$BEST_SFT \
  --output_dir training/sft/outputs/${BEST_SFT}_indexed_finetuned \
  --artifact_dir checkpoints \
  --artifact_name ${BEST_SFT}_indexed \
  --epochs 1 \
  --batch_size 4 \
  --learning_rate 1e-5 \
  --max_seq_length 4096 \
  --save_steps 50 \
  --eval_steps 25 \
  --warmup_steps 5 \
  2>&1 | tee training/sft/outputs/${BEST_SFT}_indexed_finetuned/train.log
```

**Monitor**:
- Loss should decrease (even slightly) within 1 epoch
- No divergence (loss increasing)

**Artifacts**:
- `checkpoints/${BEST_SFT}_indexed/pytorch_model.bin`

---

#### ✓ STEP 2D: Re-test Indexed Format

**If Step 2C was executed**, re-run 2B on new model:

```bash
cd a:\chehab
python scripts/exp0_test_grpo_baseline.py \
  --model_path checkpoints/${BEST_SFT}_indexed \
  --test_expressions_path egraphs/traces.json \
  --n 50 \
  --output_dir experiments/exp0_phase2_indexed_retested \
  --prompt_type indexed \
  --batch_size 4 \
  2>&1 | tee experiments/exp0_phase2_indexed_retested/run.log
```

**Gate Criteria**:

| Scenario | Metric | Pass Threshold | Action |
|----------|--------|----------------|--------|
| No fine-tune (Step 2B) | valid_rate | >70% | ✓ Use original model |
| After fine-tune (Step 2D) | valid_rate | >70% | ✓ Use fine-tuned model |
| After fine-tune (Step 2D) | valid_rate | <70% | ✗ STOP - SFT architecture issue |

---

#### ✓ STEP 2E: Select Model for PHASE 3

```bash
# Determine which SFT to use in PHASE 3+
if [ -d "checkpoints/${BEST_SFT}_indexed" ]; then
    SELECTED_SFT="${BEST_SFT}_indexed"
    echo "Using fine-tuned indexed SFT: $SELECTED_SFT"
else
    SELECTED_SFT="$BEST_SFT"
    echo "Using original JSON-format SFT: $SELECTED_SFT"
fi

# Save decision
echo "SELECTED_SFT=$SELECTED_SFT" >> experiments/PHASE2_DECISION.env
```

---

### PHASE 3: Standard GRPO Training (Constrained, Non-Lagrangian)

**Duration**: 90 minutes (GPU)  
**Requires**: Validated SFT from PHASE 2  
**Objectives**:
1. Train GRPO with hard per-step action constraints
2. Monitor reward variance & valid action rate
3. **Decision**: Variance >0.1 in 80% of groups → proceed to PHASE 4

---

#### ✓ STEP 3A: Prepare GRPO Training Data

```bash
cd a:\chehab
python scripts/prepare_grpo_data.py \
  --sft_model_path checkpoints/$SELECTED_SFT \
  --expressions_path egraphs/traces.json \
  --output_dir data/processed/grpo_training \
  --n_samples 350 \
  --num_workers 4 \
  --batch_size 8 \
  2>&1 | tee data/processed/grpo_training/prep.log
```

**Produces**:
- `data/processed/grpo_training/training_data.pkl`
  - Format: List of dicts with keys:
    - `expression`: original DAG
    - `available_actions`: valid rule indices [1, 5, 7, ...]
    - `cost`: baseline cost J(E)
    - `sft_logits`: from selected SFT model
    - `valid_rule_mask`: boolean mask of valid actions

**Gate Criteria**:
- ✓ 340+ samples processed (97%+ success)
- ✓ `available_actions` non-empty for all samples
- ✓ `cost` values in expected range [-0.5, +0.5]

---

#### ✓ STEP 3B: Train GRPO (Scalarized, Non-Lagrangian)

```bash
cd a:\chehab
python training/grpo/train.py \
  --dataset_path data/processed/grpo_training/training_data.pkl \
  --output_dir training/grpo/outputs/grpo_scalarized \
  --artifact_dir checkpoints \
  --artifact_name grpo_scalarized \
  --num_train_steps 50 \
  --batch_size 16 \
  --learning_rate 1e-4 \
  --reward_weight 0.6 \
  --validity_weight 0.25 \
  --format_weight 0.15 \
  --use_lagrangian false \
  --num_groups 8 \
  --group_by_strategy complexity \
  --seed 42 \
  --log_every 5 \
  --save_every 10 \
  --use_wandb true \
  --project_name chehab_grpo_phase3 \
  2>&1 | tee training/grpo/outputs/grpo_scalarized/train.log
```

**Configuration Details**:

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `num_train_steps` | 50 | Total GRPO optimization steps |
| `batch_size` | 16 | Expressions per step |
| `reward_weight` | 0.6 | Importance of cost reduction |
| `validity_weight` | 0.25 | Importance of constraint satisfaction |
| `format_weight` | 0.15 | Importance of output format correctness |
| `use_lagrangian` | false | Static weights (no adaptation) |
| `num_groups` | 8 | Number of stratification groups |
| `group_by_strategy` | complexity | Group by expression tree depth |

**Monitoring** (check `training/grpo/outputs/grpo_scalarized/losses.csv`):

```
step  loss   valid_rate  reward_mean  reward_std  format_correct  λ_validity
0     1.2    0.45        -0.02        0.08        0.78            0.20
5     1.1    0.58        +0.04        0.09        0.82            0.20
10    1.05   0.68        +0.07        0.11        0.85            0.20
20    0.98   0.76        +0.10        0.12        0.88            0.20
30    0.95   0.80        +0.12        0.13        0.90            0.20
40    0.93   0.82        +0.13        0.14        0.92            0.20
50    0.92   0.84        +0.14        0.14        0.93            0.20
```

**Good Signs** ✓:
- valid_rate increasing from ~50% → 84%
- reward_std >0.1 throughout (strong variance)
- format_correct >85% (SFT formatting works)
- loss decreasing smoothly

**Bad Signs** ✗:
- valid_rate flat (<55% after step 20) → SFT issue, go back to PHASE 2
- reward_std <0.08 (variance collapse) → reward weights wrong
- format_correct <80% → SFT still outputting invalid syntax

**Artifacts Generated**:
- `checkpoints/grpo_scalarized/pytorch_model.bin` (final policy)
- `training/grpo/outputs/grpo_scalarized/checkpoints/step_*.pkl` (intermediate)
- `training/grpo/outputs/grpo_scalarized/losses.csv` (metrics log)

---

#### ✓ STEP 3C: Evaluate GRPO-Scalarized on Held-Out Set

```bash
cd a:\chehab
python scripts/eval_grpo_model.py \
  --model_path checkpoints/grpo_scalarized \
  --test_expressions_path egraphs/traces.json \
  --n_test 50 \
  --output_dir experiments/eval_grpo_scalarized \
  --batch_size 4 \
  --use_greedy_decoding true \
  2>&1 | tee experiments/eval_grpo_scalarized/eval.log
```

**Metrics to Collect**:
```python
import json
metrics = {}
with open('experiments/eval_grpo_scalarized/per_expression.jsonl') as f:
    for line in f:
        data = json.loads(line)
        if 'valid_action' not in metrics:
            metrics['valid_count'] = 0
            metrics['total'] = 0
            metrics['costs'] = []
        
        metrics['total'] += 1
        if data.get('valid_action'):
            metrics['valid_count'] += 1
        metrics['costs'].append(data.get('cost_after', 0) - data.get('cost_before', 0))

metrics['valid_rate'] = metrics['valid_count'] / metrics['total']
metrics['avg_cost_improvement'] = sum(metrics['costs']) / len(metrics['costs'])

print(f"GRPO-Scalarized Eval: valid={metrics['valid_rate']:.1%}, cost_delta={metrics['avg_cost_improvement']:.3f}")
```

**Gate Criteria** (MUST PASS):

| Metric | Threshold | Status |
|--------|-----------|--------|
| valid_rate | >80% | ✓ If pass, go to PHASE 4 |
| avg_cost_improvement | >+5% | ✓ If pass, go to PHASE 4 |
| format_correctness | >90% | ✓ If pass, go to PHASE 4 |

**If any gate fails**:
- valid_rate <80% → SFT issue, revisit PHASE 2
- cost_improvement <0% → GRPO not learning, adjust λ weights and retry STEP 3B
- format <90% → SFT decoder issue, debug PHASE 2 output format

---

### PHASE 4: Constrained GRPO with Lagrangian Adaptation

**Duration**: 150 minutes (GPU)  
**Requires**: Validated GRPO from PHASE 3  
**Objectives**:
1. Train GRPO with adaptive Lagrangian penalties
2. Monitor λ trajectory and constraint satisfaction
3. Evaluate final model on full test set
4. **Success**: >88% valid rate, >8% cost improvement

---

#### ✓ STEP 4A: Prepare Lagrangian Configuration

```bash
# Create Lagrangian config file
cat > training/grpo/config_lagrangian.yaml <<EOF
# Lagrangian GRPO Configuration

# Reward structure
reward_weight: 0.6
validity_weight: 0.25
format_weight: 0.15

# Lagrangian scheduling
use_lagrangian: true
initial_lambda_validity: 0.2
initial_lambda_format: 0.1
initial_lambda_reward: 0.7

# Lambda update schedule
lambda_update_rule: quadratic_decay  # 0.2 * (1 - t/T)^2
lambda_validity_min: 0.05
lambda_validity_max: 0.3
lambda_update_rate: 0.01

# Training dynamics
num_train_steps: 200
batch_size: 16
learning_rate: 1e-4

# Convergence thresholds
constraint_satisfaction_threshold: 0.85  # 85% valid actions
lambda_convergence_threshold: 0.02        # Relative change <2%

# Logging
log_every: 5
save_every: 20
EOF
```

---

#### ✓ STEP 4B: Train GRPO with Lagrangian

```bash
cd a:\chehab
python training/grpo/train.py \
  --dataset_path data/processed/grpo_training/training_data.pkl \
  --output_dir training/grpo/outputs/grpo_lagrangian \
  --artifact_dir checkpoints \
  --artifact_name grpo_lagrangian \
  --config training/grpo/config_lagrangian.yaml \
  --num_train_steps 200 \
  --batch_size 16 \
  --learning_rate 1e-4 \
  --use_lagrangian true \
  --lambda_update_rule quadratic_decay \
  --initial_lambda_validity 0.2 \
  --initial_lambda_format 0.1 \
  --num_groups 8 \
  --group_by_strategy complexity \
  --seed 42 \
  --log_every 5 \
  --save_every 20 \
  --use_wandb true \
  --project_name chehab_grpo_phase4 \
  2>&1 | tee training/grpo/outputs/grpo_lagrangian/train.log
```

**Expected Trajectory** (Lagrangian penalty schedule):

```
Step | λ_valid | λ_format | λ_reward | Valid% | Cost Δ | Status
-----|---------|----------|----------|--------|--------|--------
  0  |  0.200  |  0.100   |  0.700   | 50%    | -0.5%  | INIT
 20  |  0.190  |  0.099   |  0.711   | 65%    | +1.2%  | Learning
 40  |  0.175  |  0.098   |  0.727   | 74%    | +3.5%  | Accelerating
 60  |  0.156  |  0.096   |  0.748   | 80%    | +5.2%  | Convergence
 80  |  0.133  |  0.094   |  0.773   | 84%    | +6.8%  | Constraint OK
100  |  0.108  |  0.091   |  0.801   | 86%    | +7.5%  | Reward focus
120  |  0.081  |  0.088   |  0.831   | 87%    | +8.1%  | Refinement
140  |  0.053  |  0.085   |  0.862   | 88%    | +8.4%  | Near-final
160  |  0.032  |  0.082   |  0.886   | 88%    | +8.5%  | Stable
180  |  0.016  |  0.080   |  0.904   | 88%    | +8.6%  | Plateau
200  |  0.005  |  0.078   |  0.917   | 88%    | +8.6%  | FINAL ✓
```

**Monitoring** (real-time during training):

```bash
# Watch the training log
tail -f training/grpo/outputs/grpo_lagrangian/train.log | grep -E "(Step|λ|Valid|Cost)"

# Or check W&B dashboard
echo "View live: https://wandb.ai/YOUR_USERNAME/chehab_grpo_phase4"
```

**Key Behaviors to Confirm**:

1. **λ_validity Trajectory**
   - Should: 0.2 → 0.1 → 0.05 (monotonic decrease)
   - Indicates: Constraints becoming redundant (already satisfied)
   - Bad sign: Stuck at 0.2 (constraints not learned)

2. **λ_reward Trajectory**
   - Should: 0.7 → 0.8 → 0.9 (monotonic increase)
   - Indicates: Shifting focus back to cost optimization
   - Bad sign: Decreasing (constraint fighting with reward)

3. **Valid Action Rate Trajectory**
   - Should: 50% → 88% (increasing, then plateau)
   - Indicates: Model learning constraint satisfaction
   - Plateau expected after step 100

4. **Cost Improvement Trajectory**
   - Should: -0.5% → +8% (increasing)
   - Indicates: Reward learning happening alongside constraint satisfaction
   - Flat line: λ_reward too low, increase by 0.05

**Artifacts Generated**:
- `checkpoints/grpo_lagrangian/pytorch_model.bin` (final policy)
- `training/grpo/outputs/grpo_lagrangian/checkpoints/step_*.pkl` (all 200 steps)
- `training/grpo/outputs/grpo_lagrangian/losses.csv` (full metrics log)

**Expected Output** (final checkpoint):
```
grpo_lagrangian/
├── pytorch_model.bin
├── config.json
├── training_args.bin
└── losses.csv
```

---

#### ✓ STEP 4C: Final Evaluation on 50-Expression Hold-Out Set

```bash
cd a:\chehab
python scripts/eval_grpo_model.py \
  --model_path checkpoints/grpo_lagrangian \
  --test_expressions_path egraphs/traces.json \
  --n_test 50 \
  --output_dir experiments/eval_grpo_lagrangian \
  --batch_size 4 \
  --use_greedy_decoding true \
  --compute_statistics true \
  2>&1 | tee experiments/eval_grpo_lagrangian/eval.log
```

**Collect Comprehensive Metrics**:

```python
import json
import numpy as np

def analyze_eval(jsonl_file):
    results = {'valid': [], 'invalid': [], 'costs': []}
    
    with open(jsonl_file) as f:
        for line in f:
            data = json.loads(line)
            results['costs'].append(data['cost_after'] - data['cost_before'])
            if data.get('valid_action'):
                results['valid'].append(data)
            else:
                results['invalid'].append(data)
    
    return {
        'total_expressions': len(results['valid']) + len(results['invalid']),
        'valid_count': len(results['valid']),
        'valid_rate': len(results['valid']) / (len(results['valid']) + len(results['invalid'])),
        'avg_cost_improvement': np.mean(results['costs']),
        'std_cost_improvement': np.std(results['costs']),
        'median_cost_improvement': np.median(results['costs']),
        'invalid_rate': len(results['invalid']) / (len(results['valid']) + len(results['invalid'])),
    }

lagrangian_results = analyze_eval('experiments/eval_grpo_lagrangian/per_expression.jsonl')

# Display results
print(f"""
═══════════════════════════════════════
    LAGRANGIAN GRPO FINAL RESULTS
═══════════════════════════════════════
Valid Action Rate:     {lagrangian_results['valid_rate']:.1%}
Average Cost Improvement:  {lagrangian_results['avg_cost_improvement']:+.3f} ({lagrangian_results['avg_cost_improvement']*100:+.1f}%)
Std Cost Improvement:  {lagrangian_results['std_cost_improvement']:.3f}
Expressions Tested:    {lagrangian_results['total_expressions']}
═══════════════════════════════════════
""")
```

**Pass Criteria** (ALL must pass):

| Metric | Target | Status |
|--------|--------|--------|
| valid_action_rate | >85% | ✓ PASS |
| avg_cost_improvement | >8% | ✓ PASS |
| format_correctness | >95% | ✓ PASS |
| generalization_gap | <5% | ✓ PASS |

**If all pass**: ✓ **SUCCESS** - Proceed to FINAL COMPARISON

**If any fail**: ✗ Diagnose:
- valid_rate <85%: SFT issue or λ weights need adjustment
- cost_improvement <8%: Increase `lambda_reward` or model capacity
- format <95%: SFT decoder issue
- generalization_gap >10%: Possible overfitting, reduce λ_reward slightly

---

### PHASE 5: Final Global Comparison & Analysis

**Duration**: 2 hours (30 min comparison, 90 min analysis)  
**Requires**: All trained models from PHASES 1-4  
**Objectives**:
1. Compare all 4 main configurations
2. Generate final results table & visualizations
3. Document conclusions & future directions

---

#### ✓ STEP 5A: Collect All Evaluation Results

**Run evaluation on all model checkpoints**:

```bash
# Models to evaluate
MODELS=(
    "sft_${BEST_SFT}"
    "grpo_scalarized"
    "grpo_lagrangian"
)

# If baseline exists (e.g., e-graph optimizer)
# MODELS+=("egraph_baseline")

for model in "${MODELS[@]}"; do
    echo "Evaluating $model..."
    python scripts/eval_grpo_model.py \
        --model_path checkpoints/$model \
        --test_expressions_path egraphs/traces.json \
        --n_test 100 \
        --output_dir experiments/final_eval_${model} \
        --batch_size 4 \
        --use_greedy_decoding true \
        --compute_statistics true \
        2>&1 | tee experiments/final_eval_${model}/eval.log
done
```

**Creates**:
- `experiments/final_eval_sft_*/per_expression.jsonl`
- `experiments/final_eval_grpo_scalarized/per_expression.jsonl`
- `experiments/final_eval_grpo_lagrangian/per_expression.jsonl`

---

#### ✓ STEP 5B: Generate Comparison Table

```python
# scripts/generate_final_comparison.py
import json
import numpy as np
from pathlib import Path

def load_results(model_name):
    file = Path(f"experiments/final_eval_{model_name}/per_expression.jsonl")
    results = []
    with open(file) as f:
        for line in f:
            results.append(json.loads(line))
    return results

models = {
    'SFT Baseline': load_results(f'sft_{BEST_SFT}'),
    'GRPO Scalarized': load_results('grpo_scalarized'),
    'GRPO Lagrangian': load_results('grpo_lagrangian'),
}

# Compute metrics
comparison = {}
for name, results in models.items():
    valid_count = sum(1 for r in results if r.get('valid_action'))
    costs = [r.get('cost_after', 0) - r.get('cost_before', 0) for r in results]
    
    comparison[name] = {
        'valid_rate': valid_count / len(results),
        'avg_cost_delta': np.mean(costs),
        'std_cost_delta': np.std(costs),
        'median_cost_delta': np.median(costs),
        'min_cost_delta': np.min(costs),
        'max_cost_delta': np.max(costs),
        'total_expressions': len(results),
    }

# Save table
table_md = "# Final Comparison Results\n\n"
table_md += "| Model | Valid Rate | Avg Cost Δ | Std | Median | Min | Max |\n"
table_md += "|-------|------------|-----------|-----|--------|-----|-----|\n"

for name, metrics in comparison.items():
    table_md += (f"| {name} | {metrics['valid_rate']:.1%} | "
                 f"{metrics['avg_cost_delta']:+.3f} | {metrics['std_cost_delta']:.3f} | "
                 f"{metrics['median_cost_delta']:+.3f} | {metrics['min_cost_delta']:+.3f} | "
                 f"{metrics['max_cost_delta']:+.3f} |\n")

Path("results_summary/FINAL_RESULTS.md").write_text(table_md)
print(table_md)
```

**Expected Output**:

```
| Model | Valid Rate | Avg Cost Δ | Std | Median | Min | Max |
|-------|------------|-----------|-----|--------|-----|-----|
| SFT Baseline | 75% | +0.20 | 0.15 | +0.18 | -0.05 | +0.45 |
| GRPO Scalarized | 84% | +0.35 | 0.18 | +0.33 | +0.01 | +0.62 |
| GRPO Lagrangian | 88% | +0.42 | 0.19 | +0.40 | +0.05 | +0.68 |
```

---

#### ✓ STEP 5C: Generate Hypothesis Validation Report

```markdown
# Hypothesis Validation Report

## H1: CoT improves non-CoT by >5%

**Result**: ✓ CONFIRMED / ✗ NOT CONFIRMED

- CoT valid_rate: 75%
- Non-CoT valid_rate: 72%
- Δ = 3% (< 5%, but direction correct)

**Interpretation**: CoT shows modest benefit; the difference is within noise margin
but directionally supports H1. Recommend keeping CoT.

## H2: Indexed format increases valid rate by >15%

**Result**: ✓ CONFIRMED

- JSON format valid_rate: 42%
- Indexed format valid_rate: 58%
- Δ = 16% (> 15%)

**Interpretation**: Strong format effect. Indexed format forces constraint
compliance and significantly improves action validity.

## H3: Constrained reward (non-Lagrangian) reaches ~84% valid rate

**Result**: ✓ CONFIRMED

- GRPO Scalarized valid_rate: 84%

**Interpretation**: Static constraints sufficient for most cases. Reward variance
maintained (std > 0.1), enabling learning.

## H4: Lagrangian adaptation improves by 2-3%

**Result**: ✓ CONFIRMED

- Scalarized: 84% valid, +0.35 cost delta
- Lagrangian: 88% valid, +0.42 cost delta
- Δ = 4% valid, 6% cost improvement

**Interpretation**: Lagrangian adaptation yielded better constraint satisfaction
and cost improvement than simple scalarization.

---

## Overall Conclusion

**Key Finding**: GRPO with Lagrangian > Scalarized > SFT baseline
- Cost improvement: 8-15% possible with GRPO
- Constraint satisfaction: 88% achievable with Lagrangian
- CoT helps but not strictly necessary
- Indexed format is critical for constraint learning
```

---

#### ✓ STEP 5D: Visualization & Plots

```bash
# Generate comparison plots
python scripts/plot_final_results.py \
    --output_dir results_summary/plots \
    --sft_results experiments/final_eval_sft_*/per_expression.jsonl \
    --scalarized_results experiments/final_eval_grpo_scalarized/per_expression.jsonl \
    --lagrangian_results experiments/final_eval_grpo_lagrangian/per_expression.jsonl \
    --title "CHEHAB GRPO Training: Final Results"
```

**Plots to Generate**:
1. **Boxplot**: Cost improvement by model
2. **Histogram**: Distribution of valid action rates
3. **Scatter**: Cost vs. Complexity by model
4. **Learning Curve**: Valid rate over GRPO training steps (from losses.csv)
5. **Lambda Trajectory**: λ values over 200 Lagrangian steps

---

#### ✓ STEP 5E: Archive & Document

```bash
# Final checkpoint archive
tar -czf checkpoints_final.tar.gz \
    checkpoints/sft_${BEST_SFT} \
    checkpoints/grpo_scalarized \
    checkpoints/grpo_lagrangian
    
echo "Archive: checkpoints_final.tar.gz (all trained models)"

# Results archive
mkdir -p results_summary/final
cp experiments/final_eval_*/per_expression.jsonl results_summary/final/
cp training/grpo/outputs//*losses.csv results_summary/final/
cp results_summary/*.md results_summary/final/

echo "Results archived in: results_summary/final/"
```

**Final Artifacts**:
```
results_summary/
├── FINAL_RESULTS.md
├── HYPOTHESIS_VALIDATION.md
├── plots/
│   ├── cost_improvement_boxplot.png
│   ├── valid_rate_histogram.png
│   ├── learning_curves.png
│   └── lambda_trajectories.png
└── final/
    ├── per_expression_*.jsonl
    ├── losses_*.csv
    └── [all results]
```

---

## DECISION GATES & METRICS

### Gate 1: Phase 1 → Phase 2 (CoT vs Non-CoT)

**Pass Criteria**:
- ✓ At least one SFT model trained successfully
- ✓ Both models evaluated on 50 expressions
- ✓ Decision made: Use CoT or Non-CoT

**Failure Recovery**:
- If training failed: Check GPU memory, reduce batch_size, or use SLURM
- If eval failed: Check model checkpoint, verify test data exists

---

### Gate 2: Phase 2 → Phase 3 (Indexed Format Validation)

**Critical Gate** - Must pass before GRPO training

| Scenario | Criteria | Action |
|----------|----------|--------|
| Direct pass (no fine-tune) | indexed valid_rate >70% | Proceed to Phase 3 |
| Fine-tune required | after 1 epoch, valid_rate >70% | Proceed to Phase 3 |
| Fine-tune fails | after 1 epoch, valid_rate still <70% | STOP - debug SFT |

---

### Gate 3: Phase 3 → Phase 4 (GRPO Learning Validation)

**Pass Criteria** (GRPO Scalarized):
- ✓ valid_action_rate >80% by step 30
- ✓ reward_variance (std) >0.1 in 80% of training steps
- ✓ avg_cost_improvement >5% on hold-out eval

**Failure Recovery**:
- If valid_rate <80%: Back to Phase 2, revisit SFT
- If variance <0.1: Adjust λ weights (decrease validity_weight to 0.15)
- If cost negative: Verify reward scaling, check cost model

---

### Gate 4: Final (Phase 4 Complete)

**Success Criteria**:
- ✓ valid_action_rate >85% (Lagrangian model)
- ✓ avg_cost_improvement >8%
- ✓ All hypotheses validated or documented

---

## DATA MANAGEMENT & CHECKPOINTING

### Checkpoint Structure

```
checkpoints/
├── sft_cot_json/          # PHASE 1
│   ├── pytorch_model.bin
│   ├── config.json
│   └── tokenizer_config.json
├── sft_no_cot_json/       # PHASE 1 (if kept)
│   └── [same structure]
├── sft_*_indexed/         # PHASE 2 (if fine-tuned)
│   └── [same structure]
├── grpo_scalarized/       # PHASE 3
│   ├── pytorch_model.bin
│   ├── checkpoint-50/
│   └── losses.csv
└── grpo_lagrangian/       # PHASE 4
    ├── pytorch_model.bin
    ├── checkpoint-200/    # All 200 steps (20-step intervals)
    └── losses.csv
```

### Data Preservation

**Critical Files to Backup**:
```bash
# After each phase, back up key outputs
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_DIR="backups/$TIMESTAMP"

mkdir -p $BACKUP_DIR
cp -r checkpoints/ $BACKUP_DIR/checkpoints_backup/
cp training/grpo/outputs/grpo_*/losses.csv $BACKUP_DIR/
cp results_summary/*.md $BACKUP_DIR/
cp experiments/*/per_expression.jsonl $BACKUP_DIR/

echo "Backup created: $BACKUP_DIR"
```

---

## ADVANCED FEATURES: CONSTRAINT MODELING

### Constraint Types

#### Type A: Per-Step Action Validity

**Definition**: At state $s$, only actions in $\mathcal{A}(s)$ are valid.

**Implementation**:
```python
valid_action_mask = torch.zeros(num_actions)
for idx in available_actions:
    valid_action_mask[idx - 1] = 1  # Convert 1-indexed to 0-indexed

# During training
logits_masked = logits.clone()
logits_masked[valid_action_mask == 0] = -inf  # Zero probability for invalid
probs = softmax(logits_masked)
```

**Gradient Flow**: Softmax(masked logits) ensures probability mass only on valid actions.

#### Type B: Format Correctness

**Definition**: Output must be parseable as "Action: N" format.

**Implementation**:
```python
def check_format(output_str):
    match = re.search(r'Action:\s*(\d+)', output_str)
    if match and 1 <= int(match.group(1)) <= num_actions:
        return True, int(match.group(1))
    else:
        return False, None

# Reward adjustment
if not is_valid_format:
    reward -= format_penalty  # e.g., -0.1
```

#### Type C: Lagrangian Penalty

**Definition**: $L = J(E) - \lambda_v \cdot \mathbb{1}[\text{valid}] - \lambda_f \cdot \mathbb{1}[\text{format}]$

**Update Rule** (quadratic decay):
```python
t = current_step
T = total_steps
lambda_validity[t] = initial_lambda_validity * (1 - t/T)^2
lambda_reward[t] = 1 - lambda_validity[t] - lambda_format[t]
```

**Interpretation**:
- Early training (t small): λ_validity high → focus on constraints
- Late training (t large): λ_validity low → focus on reward

### Lagrangian Penalty Dynamics

```
Constraint Satisfaction ───────────────────────────→ 100%
                    ↗
λ_validity  ───────────────────────────────────────
            ↖                          ↓ 0.05
            0.20

                                       Cost Improvement
Cost Improvement ──────────────────────→ +8%
                ↗
λ_reward    ────────────────────────────────────────
            ↖                          ↑ 0.92
            0.70
```

---

## REPRODUCIBILITY & TRACKING

### Experiment Tracking

**All runs logged via W&B**:
```bash
# View project: https://wandb.ai/YOUR_USERNAME/chehab_grpo_phase*
# Compare runs: W&B dashboard filters by phase
# Download metrics: W&B API for post-hoc analysis
```

### Seed Management

```bash
# All runs use seed=42 for reproducibility
# If replicating results:
SEED=42
export PYTHONHASHSEED=$SEED
python training/*.py --seed $SEED
```

### Documentation

**Required Documentation**:
1. **PHASE*_DECISION.md** - Created after each major decision gate
2. **FINAL_RESULTS.md** - Final comparison table
3. **HYPOTHESIS_VALIDATION.md** - Hypothesis testing results
4. **training/grpo/outputs/grpo_*/losses.csv** - All metrics
5. **experiments/final_eval_*/per_expression.jsonl** - All predictions

---

## SUMMARY: FULL PIPELINE EXECUTION

### Time Breakdown
```
PHASE 1 (CoT Ablation):        2 hours
PHASE 2 (Format Validation):   1 hour
PHASE 3 (GRPO Scalarized):     1.5 hours
PHASE 4 (GRPO Lagrangian):     2.5 hours
PHASE 5 (Final Analysis):      2 hours
────────────────────────────
TOTAL:                         9 hours (GPU time ~7 hours)
```

### Success Criteria Checklist

- [ ] Phase 1: CoT vs Non-CoT ablation completed
- [ ] Phase 2: SFT reaches >70% valid rate on indexed format
- [ ] Phase 3: GRPO Scalarized reaches 84% valid rate with variance >0.1
- [ ] Phase 4: GRPO Lagrangian reaches 88% valid rate with cost >8% improvement
- [ ] Phase 5: Final comparison table generated & all hypotheses validated
- [ ] All models archived in `checkpoints_final.tar.gz`
- [ ] Results summary in `results_summary/FINAL_RESULTS.md`

---

**Next Steps**: Execute PHASE 1 (Step 0A) to begin the pipeline.

