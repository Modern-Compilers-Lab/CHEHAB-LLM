# QUICK START: Pre-Execution Checklist

**Use this checklist BEFORE starting any phase of the CHEHAB pipeline**

---

## PRE-EXECUTION (Do This First)

### Environment Setup
- [ ] Repository cloned to `/path/to/chehab`
- [ ] Conda environment activated: `conda activate chehabEnv`
- [ ] CUDA/module loading verified: `nvidia-smi` shows GPU
- [ ] Python dependencies installed: `pip list | grep -E "trl|transformers|datasets"`

### Data Verification
- [ ] GRPO training JSONL exists: `test -f slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl`
- [ ] Benchmarks file exists: `test -f RL/fhe_rl/datasets/benchmarks.txt`
- [ ] No pre-existing experiments that would conflict: `ls -la experiments/ 2>/dev/null | wc -l`

### Configuration
- [ ] Set repo root: `export REPO_ROOT="${PWD}"` (verify with `echo $REPO_ROOT`)
- [ ] Set datasets: `export GRPO_TRAIN_JSONL="$REPO_ROOT/slurm_jobs/data/thinking_benchmarks_dataset_openrouter.jsonl"`
- [ ] Set benchmarks: `export BENCHMARKS="$REPO_ROOT/RL/fhe_rl/datasets/benchmarks.txt"`
- [ ] Create directories: `mkdir -p training/{grpo,sft}/data results_summary experiments`

### Critical Fixes (MUST RESOLVE)

#### CR-1: SFT Data Format Conversion
```bash
# Check if utility exists
test -f scripts/messages_jsonl_to_hf.py && echo "✓ EXISTS" || echo "✗ MISSING"

# If MISSING: Status?
# [ ] Not yet created (BLOCKER)
# [ ] In progress (ETA: _______)
# [ ] Complete (test it below)
```

**If complete**, test:
```bash
cd "$REPO_ROOT"
python scripts/prepare_sft_data.py --sft_data_path "$BENCHMARKS"
python scripts/messages_jsonl_to_hf.py \
  --input data/processed/sft_no_think_json.jsonl \
  --output /tmp/test_hf \
  --split 0.1 --seed 42 --overwrite

test -d /tmp/test_hf/train && echo "✓ CR-1 RESOLVED" || echo "✗ CR-1 FAILED"
```

#### CR-2: Constrained GRPO Modes
```bash
# Check available modes
python scripts/run_constrained_grpo.py --help 2>&1 | grep -E "mode|fixed|lagrange"

# Expected output should show: [ ] fixed_lambda [ ] lagrangian [ ] (others?)
# Status?
# [ ] 2 modes confirmed (standard)
# [ ] 3 modes confirmed (with free_text_scalarized)
# [ ] Unknown — need to investigate
```

If unknown, run diagnostic:
```bash
grep -n "exp3_constrained" scripts/run_constrained_grpo.py | head -10
```

**Proceed only if**:
- [ ] CR-1 resolved OR you'll skip Phases 1.6 and 2.2
- [ ] CR-2 resolved OR you've updated build_comparison.py

---

## EXECUTION FLOW DECISION TREE

```
START
  ├─ Have existing CoT-GRPO model from HPC?
  │   ├─ YES → Go to PHASE 1.4 (evaluation)
  │   └─ NO  → Need to obtain it first (BLOCKER)
  │
  ├─ Run PHASE 1: Baseline CoT vs Non-CoT (1 hour)
  │   Output: Non-CoT model if non-CoT wins
  │
  ├─ Decision: Non-CoT won?
  │   ├─ YES + CR-1 ready → Run PHASE 1.6 (SFT refinement, 1 hour)
  │   └─ NO or CR-1 missing → Skip Phase 1.6
  │
  ├─ Run PHASE 2: Action/Indexing Validation (30 minutes)
  │   Output: Diagnosis (NONE, NODE_CONFUSION, RULE_HALLUCINATION, SEVERE_MISALIGNMENT)
  │
  ├─ Decision: Diagnosis=NONE?
  │   ├─ YES → Skip Phase 2.2
  │   ├─ NO + CR-1 ready → Run PHASE 2.2 (Indexed retrain, 1.5 hours)
  │   └─ NO + CR-1 missing → STOP (cannot continue)
  │
  ├─ Run PHASE 3: Constrained Fixed Lambda (1 hour)
  │   Output: Constrained GRPO model (fixed weights)
  │
  ├─ Run PHASE 4: Constrained Lagrangian (1 hour)
  │   Output: Constrained GRPO model (adaptive Lagrange multipliers)
  │
  └─ Run FINAL: Build Comparison (15 minutes)
      Output: results_summary/comparison.json
```

---

## QUICK TEST (5 MINUTES)

**Before running full pipeline, test with 10 expressions:**

```bash
cd "$REPO_ROOT"

# Set small evaluation size
export N_EVAL=10
export GRPO_EPOCHS=1  # Quick test — not for real training
export TIMESTAMP=$(date +%s)

# Phase 1.1: Prepare dataset
python training/grpo/prepare_data.py \
  --input "$GRPO_TRAIN_JSONL" \
  --output "training/grpo/data/hf_dataset_test_${TIMESTAMP}" \
  --prompt_type no_cot \
  --overwrite

if [ $? -ne 0 ]; then
  echo "✗ FAILED: Dataset preparation"
  exit 1
fi

echo "✓ Test dataset created"
echo "✓ Proceed to CORRECTED_EXECUTION_GUIDE.md for full pipeline"
```

---

## PHASE 1: Baseline CoT vs Non-CoT

### Checklist
Duration: ~1 hour (GPU)

**Prerequisites**:
- [ ] CR-1 and CR-2 resolved
- [ ] N_EVAL set (recommend 200 for real, 50 for quick test)
- [ ] Existing CoT-GRPO model available at `$COT_MODEL`

**Steps**:
1. [ ] Prepare GRPO datasets (Step 1.1)
   - Outputs: `training/grpo/data/hf_dataset_no_cot_*`, `hf_dataset_cot_*`

2. [ ] Train non-CoT GRPO (Step 1.2)
   - Outputs: `checkpoints/grpo_no_cot_baseline_*/final_model`

3. [ ] Verify CoT-GRPO model (Step 1.3)
   - Inputs: `$COT_MODEL` (pre-existing checkpoint)

4. [ ] Evaluate non-CoT (Step 1.4A)
   - Outputs: `experiments/exp0_grpo_baseline/run_*/summary*.json` (first entry)

5. [ ] Evaluate CoT (Step 1.4B)
   - Outputs: `experiments/exp0_grpo_baseline/run_*/summary*.json` (second entry)

6. [ ] Apply decision logic (Step 1.5)
   - Inputs: Two summary files from Step 4-5
   - Outputs: `results_summary/step1_choice.env` (WINNER_PROMPT, STEP1_DECISION)

**Decision Point**:
```bash
source results_summary/step1_choice.env
echo "Winner: $WINNER_PROMPT"
# Expected: "cot" or "no_cot"

if [ "$WINNER_PROMPT" = "no_cot" ] && [ -f scripts/messages_jsonl_to_hf.py ]; then
  echo "→ Proceed to Phase 1.6 (SFT refinement)"
else
  echo "→ Skip Phase 1.6"
fi
```

### Troubleshooting Phase 1
- **GPU OOM**: Reduce `--batch_size` to 2, `--grad_accum` to 1
- **Slow**: Check GPU is being used: `nvidia-smi` during training
- **Model not found**: Verify `$COT_MODEL` path exists: `ls -la $COT_MODEL`

---

## PHASE 1.6: Non-CoT SFT Refinement (CONDITIONAL)

### Checklist
Duration: ~1 hour (GPU), ONLY if `WINNER_PROMPT=no_cot`

**Prerequisites**:
- [ ] Phase 1 complete with non-CoT winner
- [ ] CR-1 resolved (`scripts/messages_jsonl_to_hf.py` working)

**Steps**:
1. [ ] Prepare SFT datasets
   - Inputs: `$SFT_RAW_JSONL`
   - Outputs: `data/processed/sft_*.jsonl` (4 variants)

2. [ ] Convert JSONL to HF
   - Inputs: `data/processed/sft_no_think_json.jsonl`
   - Outputs: `training/sft/data/hf_sft_no_cot_*/`

3. [ ] Train SFT
   - Outputs: `checkpoints/sft_no_cot_refine_*/final_model`

4. [ ] Train GRPO from SFT
   - Outputs: `checkpoints/grpo_no_cot_from_sft_*/final_model`

5. [ ] Evaluate refined GRPO
   - Outputs: `experiments/exp0_grpo_baseline/run_*/summary*.json` (third entry)

6. [ ] Compare base vs refined
   - Inputs: Base summary (Phase 1), Refined summary (Phase 1.6)
   - Outputs: `results_summary/no_cot_refine.env` (USE_REFINED_NO_COT=0/1)

**Decision Point**:
```bash
source results_summary/no_cot_refine.env
if [ "$USE_REFINED_NO_COT" = "1" ]; then
  echo "→ Use refined non-CoT GRPO"
else
  echo "→ Use base non-CoT GRPO (refinement didn't help)"
fi
```

---

## PHASE 2: Validate Actions and Indexing

### Checklist
Duration: ~30 minutes (GPU)

**Prerequisites**:
- [ ] Phase 1 (and 1.6 if applicable) complete

**Steps**:
1. [ ] Run sanity check (exp2a)
   - Inputs: `$CHOSEN_MODEL`, `$WINNER_PROMPT` (or `indexed` if refined)
   - Outputs: `experiments/exp2a_sanity_current/run_*/summary*.json`
   - Extract: `DIAGNOSIS` field

**Decision Point**:
```bash
source <(python -c "
import json
d = json.load(open('path/to/summary.json'))
print(f\"DIAGNOSIS={d.get('diagnosis', 'UNKNOWN')}\")
")

if [ "$DIAGNOSIS" = "NONE" ] || [ "$DIAGNOSIS" = "UNKNOWN" ]; then
  echo "✓ No issues detected. Skip Phase 2.2"
elif [ "$DIAGNOSIS" = "NODE_CONFUSION" ] || [ "$DIAGNOSIS" = "RULE_HALLUCINATION" ] || [ "$DIAGNOSIS" = "SEVERE_MISALIGNMENT" ]; then
  echo "⚠ Issues detected. Proceed to Phase 2.2"
fi
```

---

## PHASE 2.2: Indexed Retrain (CONDITIONAL)

### Checklist
Duration: ~1.5 hours (GPU), ONLY if diagnosis shows issues

**Prerequisites**:
- [ ] Phase 2 complete with diagnosis != NONE
- [ ] CR-1 resolved (`scripts/messages_jsonl_to_hf.py` working)

**Steps**:
1. [ ] Prepare SFT datasets
   - Outputs: `data/processed/sft_*_indexed.jsonl`

2. [ ] Convert indexed JSONL to HF
   - Inputs: `data/processed/sft_*_indexed.jsonl` (select based on `$WINNER_PROMPT`)
   - Outputs: `training/sft/data/hf_sft_indexed_*/`

3. [ ] Train indexed SFT
   - Outputs: `checkpoints/sft_indexed_*/final_model`

4. [ ] Train indexed GRPO
   - Outputs: `checkpoints/grpo_indexed_*/final_model`

5. [ ] Validate indexed prompt (exp2b)
   - Outputs: `experiments/exp2b_sanity_indexed/run_*/summary*.json`
   - Extract: `DECISION` field

**Update**:
```bash
export FINAL_PROMPT="indexed"
export CHOSEN_MODEL="checkpoints/grpo_indexed_*/final_model"
```

---

## PHASE 3: Constrained Reward (Fixed Lambda)

### Checklist
Duration: ~1 hour (GPU)

**Prerequisites**:
- [ ] Phase 2 (and 2.2 if applicable) complete

**Steps**:
1. [ ] Prepare constrained dataset
   - Inputs: `$GRPO_TRAIN_JSONL`, `$FINAL_PROMPT`
   - Outputs: `training/grpo/data/hf_dataset_constrained_*/`

2. [ ] Train constrained GRPO (fixed lambda)
   - Inputs: `$CHOSEN_MODEL`, constrained dataset
   - Outputs: `experiments/exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json`

**Validation**:
```bash
test -f experiments/exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json && echo "✓ Phase 3 complete"
```

---

## PHASE 4: Constrained Reward with Lagrangian

### Checklist
Duration: ~1 hour (GPU)

**Prerequisites**:
- [ ] Phase 3 complete

**Steps**:
1. [ ] Train constrained GRPO (Lagrangian)
   - Inputs: `$CHOSEN_MODEL`, constrained dataset (same as Phase 3)
   - Outputs: `experiments/exp3_constrained_grpo_lagrangian/run_*/final_metrics.json`

**Validation**:
```bash
test -f experiments/exp3_constrained_grpo_lagrangian/run_*/final_metrics.json && echo "✓ Phase 4 complete"
```

---

## FINAL PHASE: Global Comparison

### Checklist
Duration: ~15 minutes

**Prerequisites**:
- [ ] All phases complete

**Steps**:
1. [ ] Run build_comparison
   - Inputs: All `experiments/exp*/run_*/summary*.json` or `final_metrics.json`
   - Outputs: `results_summary/comparison.json`

**Validation**:
```bash
python -m json.tool < results_summary/comparison.json | head -50
# Should show aggregated metrics across all experiments
```

---

## OUTPUT VALIDATION

After each phase, verify files exist:

```bash
# Phase 1
ls -la experiments/exp0_grpo_baseline/run_*/summary*.json

# Phase 2
ls -la experiments/exp2a_sanity_current/run_*/summary*.json

# Phase 2.2 (optional)
ls -la experiments/exp2b_sanity_indexed/run_*/summary*.json

# Phase 3
ls -la experiments/exp3_constrained_grpo_fixed_lambda/run_*/final_metrics.json

# Phase 4
ls -la experiments/exp3_constrained_grpo_lagrangian/run_*/final_metrics.json

# Final
cat results_summary/comparison.json | python -m json.tool | head -100
```

---

## COMMON ERRORS & FIXES

| Error | Cause | Fix |
|-------|-------|-----|
| `CUDA out of memory` | Batch size too large | Reduce `--batch_size` to 2 |
| `prepare_data.py: No such file` | Wrong path | Use `"training/grpo/prepare_data.py"` (relative) |
| `messages_jsonl_to_hf.py not found` | CR-1 not resolved | Create the utility or skip Phases 1.6/2.2 |
| `Model checkpoint not found` | Wrong path | Verify `$COT_MODEL` or `$CHOSEN_MODEL` exists |
| `exp0 summary missing metrics` | Evaluation script issue | Check logs in `experiments/exp0_grpo_baseline/` |
| `build_comparison.py crashes` | CR-2 not resolved | Verify constrained modes in `run_constrained_grpo.py` |

---

## EXECUTION TIME ESTIMATES

| Phase | Expected Time | GPU Requirement |
|-------|---|---|
| **Phase 1.1** (prepare) | 5 min | CPUs |
| **Phase 1.2** (train non-CoT) | 15 min | GPU (1x A100 or 2x A40) |
| **Phase 1.3** (verify CoT model) | 1 min | CPUs |
| **Phase 1.4** (evaluate) | 10 min | GPU |
| **Phase 1.5** (decision) | 2 min | CPUs |
| **1.6 Total** (optional SFT refine) | 60 min | GPU |
| **Phase 2.1** (diagnostics) | 15 min | GPU |
| **2.2 Total** (optional indexed) | 90 min | GPU |
| **Phase 3** (constrained fixed) | 60 min | GPU |
| **Phase 4** (constrained Lagrange) | 60 min | GPU |
| **Final** (aggregation) | 5 min | CPUs |
| **TOTAL** (all phases) | 5-8 hours | Mixed GPU/CPU |
| **TOTAL** (skip optional) | 3-4 hours | Mixed GPU/CPU |

---

## RESOURCES NEEDED

| Resource | Amount | Notes |
|----------|--------|-------|
| GPU Memory | 40-64 GB | A100 (40GB) recommended; 2x A40 (24GB each) acceptable |
| Storage | 50-100 GB | Model checkpoints, datasets, logs |
| CPU Cores | 8-16 | For data processing, evaluation |
| Time | 5-8 hours | Can be run over 1-2 weeks (not all at once) |
| Network | Stable | For downloading models, uploading logs |

---

## SUCCESS CRITERIA

**Pipeline executed successfully if**:

1. [ ] All phases produce `.json` output files with expected metrics
2. [ ] No GPU out-of-memory errors (or handled with reduced batch size)
3. [ ] Decision logic produces expected results:
   - Phase 1: One of `cot`, `no_cot`, or `inconclusive_default_cot`
   - Phase 2: One of `NONE`, `NODE_CONFUSION`, `RULE_HALLUCINATION`, `SEVERE_MISALIGNMENT`
   - Phase 2.2: One of `INDEXED_PROMPT_WORKS`, `INDEXED_PROMPT_MARGINAL`, etc.
4. [ ] `results_summary/comparison.json` aggregates all experiments
5. [ ] Metrics show improvement trajectory:
   - Phase 1: CoT or non-CoT wins
   - Phase 3: Constrained fixed shows change in metrics
   - Phase 4: Constrained Lagrangian shows further adaptation

---

## NEXT STEPS

- [ ] **Immediately**: Resolve CR-1 and CR-2
- [ ] **Today**: Run 5-minute quick test
- [ ] **This Week**: Execute full Phase 1
- [ ] **Next Week**: Execute remaining phases

**Questions?** 
- Reference: `CORRECTED_EXECUTION_GUIDE.md` (detailed commands)
- Troubleshooting: `PIPELINE_ANALYSIS_AND_CORRECTIONS.md` (detailed analysis)
- Timeline: `IMPLEMENTATION_CHECKLIST.md` (progress tracking)

---

**Document Version**: 1.0  
**Created**: February 28, 2026  
**Status**: Ready for Use
