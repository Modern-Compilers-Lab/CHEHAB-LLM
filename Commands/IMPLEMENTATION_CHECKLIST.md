# IMPLEMENTATION CHECKLIST: Correcting the CHEHAB Pipeline

**Purpose**: Track required fixes and enhancements to make the pipeline fully functional  
**Owner**: ML Engineering Team  
**Updated**: February 28, 2026

---

## CRITICAL FIXES (MUST DO BEFORE EXECUTION)

### CR-1: Resolve SFT Data Format Gap

**Issue**: `scripts/prepare_sft_data.py` outputs `.jsonl` files, but the pipeline doesn't convert them to HF DatasetDict format expected by `training/sft/train.py`.

**Affected Phases**: Phase 1.6 (non-CoT refinement), Phase 2.2 (indexed retrain)

**Current State**: 
- [ ] Search repo for `scripts/messages_jsonl_to_hf.py` (referenced in HPC_COMMANDS_RUNBOOK.md)
- [ ] Confirm if it exists OR needs to be created

**Action Items**:

**Option A**: Utility EXISTS
```bash
# Verify
[ -f scripts/messages_jsonl_to_hf.py ] && echo "EXISTS" || echo "MISSING"

# If exists:
# [ ] Test it with sample data
# [ ] Document its interface (input/output schemas)
# [ ] Add to pipeline documentation
```

**Option B**: Utility MISSING → CREATE IT
```bash
# [ ] Create scripts/messages_jsonl_to_hf.py
# Spec:
#   Input: JSONL file where each line has:
#     {"messages": [...], "source_line": int, ...}
#   Output: HF DatasetDict (train/eval split) saved to disk
#   Args: --input, --output, --split, --seed, --overwrite
#   Reference: training/sft/prepare_data.py for HF format

# [ ] Test with sample from data/processed/sft_*.jsonl
# [ ] Integrate into Phase 1.6 and Phase 2.2 scripts
# [ ] Document in comments
```

**Verification**: After implementing, test:
```bash
python scripts/messages_jsonl_to_hf.py \
  --input data/processed/sft_no_think_json.jsonl \
  --output /tmp/test_hf_dataset \
  --split 0.1 --seed 42 --overwrite

# Should produce:
# /tmp/test_hf_dataset/train
# /tmp/test_hf_dataset/validation
# Each containing dataset_info.json and state.json
```

**Status**: 
- [ ] INVESTIGATING (check if file exists in repo)
- [ ] NEEDS_CREATION (if confirmed missing)
- [ ] IN_PROGRESS (actively creating)
- [ ] COMPLETE (verified working)

---

### CR-2: Clarify Constrained GRPO Modes

**Issue**: `build_comparison.py` lists 3 constrained modes but `run_constrained_grpo.py` may only support 2.

**Current State in `build_comparison.py` (lines 42-68)**:
```python
{
  "name": "exp3_constrained_grpo_free_text_scalarized",
  "label": "Constrained GRPO (Free-Text Scalarized)",
  # ...
}
```

**Questions to Resolve**:
- [ ] Does `run_constrained_grpo.py` have a `--mode free_text_scalarized`?
- [ ] Is this a real third mode, or a documentation error?
- [ ] If real: Which command produces output to `exp3_constrained_grpo_free_text_scalarized/`?

**Action Items**:
```bash
# Diagnostic command
cd a:\chehab
python scripts/run_constrained_grpo.py --help | grep -A20 "mode\|lagrangian"

# OR inspect source
grep -n "exp3_constrained_grpo" scripts/run_constrained_grpo.py | head -20
grep -n "free_text_scalarized\|fixed_lambda\|lagrangian" scripts/run_constrained_grpo.py
```

**Resolution Path**:

**Path A**: Mode is real (3 modes exist)
- [ ] Verify all 3 modes work
- [ ] Create examples in `HPC_COMMANDS_RUNBOOK.md` Section 4.6
- [ ] Update Phase 3 in execution guide to run all 3

**Path B**: Mode is documentation error (2 modes only)
- [ ] Remove `free_text_scalarized` from `build_comparison.py` line 42-47
- [ ] Add comment: "Only fixed_lambda (Step 3) and lagrangian (Step 4) are implemented"
- [ ] Update `PIPELINE_ANALYSIS_AND_CORRECTIONS.md` Gap 4

**Status**:
- [ ] INVESTIGATING
- [ ] RESOLVED_REAL_3_MODES
- [ ] RESOLVED_2_MODES_ONLY

---

## HIGH PRIORITY ENHANCEMENTS (SHOULD DO)

### HP-1: Create Modular Decision Scripts

**Rationale**: Decision logic is currently mixed into `orchestrate_modular_pipeline.py`. Extract to standalone modules for reusability and testability.

**Create Files**:

**File 1**: `scripts/step1_decision.py`
```python
"""Decide between CoT and non-CoT GRPO based on evaluation results."""

def load_summaries(cot_sum_path, noc_sum_path):
    """Load exp0 summary files."""
    pass

def compute_decision(cot_metrics, noc_metrics):
    """Apply decision logic. Return (decision_str, winner_prompt)."""
    # Logic from CORRECTED_EXECUTION_GUIDE.md Step 1.5
    pass

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--cot_summary", required=True)
    p.add_argument("--no_cot_summary", required=True)
    p.add_argument("--output_env", default="results_summary/step1_choice.env")
    args = p.parse_args()
    
    cot = load_summaries(args.cot_summary, args.no_cot_summary)
    decision, winner = compute_decision(*cot)
    print(f"DECISION={decision} WINNER_PROMPT={winner}")
```

**File 2**: `scripts/step2_route.py`
```python
"""Route Phase 2 based on exp2a diagnosis."""

def load_diagnosis(exp2a_summary_path):
    """Extract diagnosis from exp2a summary."""
    pass

def route_phase2(diagnosis):
    """Return action: KEEP_CURRENT | RETRAIN_INDEXED."""
    pass

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--exp2a_summary", required=True)
    p.add_argument("--output_env", default="results_summary/step2_route.env")
    args = p.parse_args()
    
    diagnosis = load_diagnosis(args.exp2a_summary)
    action = route_phase2(diagnosis)
    print(f"PHASE2_ACTION={action}")
```

**Implementation**:
- [ ] Create `scripts/step1_decision.py`
- [ ] Create `scripts/step2_route.py`
- [ ] Add tests: `scripts/tests/test_step1_decision.py`, etc.
- [ ] Update execution guides to use new scripts
- [ ] Document in `README.md` pipeline section

**Status**:
- [ ] NOT_STARTED
- [ ] IN_PROGRESS
- [ ] COMPLETE

---

### HP-2: Document Step 1 Non-CoT Branch in HPC Runbook

**Current State**: HPC_COMMANDS_RUNBOOK.md Section 3 references non-CoT refinement but ONLY briefly.

**Action**:
- [ ] Expand Section 3 "Manual Python Pipeline" with clear sub-steps:
  - [ ] 1.1 Prepare GRPO datasets
  - [ ] 1.2 Train non-CoT GRPO
  - [ ] 1.3 Load CoT GRPO (from HPC)
  - [ ] 1.4 Evaluate both models
  - [ ] 1.5 Apply decision logic
  - [ ] **1.6 (NEW) Non-CoT SFT Refinement Branch** 
        - Prepare SFT datasets
        - Convert JSONL to HF (using new utility)
        - Train SFT non-CoT
        - Train GRPO from SFT
        - Re-evaluate and decide
- [ ] Cross-reference CORRECTED_EXECUTION_GUIDE.md Phase 1.6 for exact commands

**Status**:
- [ ] NOT_STARTED
- [ ] IN_PROGRESS
- [ ] COMPLETE

---

### HP-3: Document Step 2 Indexed Retrain in HPC Runbook

**Current State**: HPC_COMMANDS_RUNBOOK.md Section 3 has ONLY a comment about indexed branch, no actual commands.

**Action**:
- [ ] Expand Section 3 with Step 2 detailed instructions:
  - [ ] Add decision logic for triggering indexed retrain
  - [ ] Add commands for SFT indexed preparation
  - [ ] Add commands for indexed GRPO training
  - [ ] Add commands for exp2b validation
  - [ ] Show output validation checks
- [ ] Cross-reference CORRECTED_EXECUTION_GUIDE.md Phase 2.2 for exact commands

**Status**:
- [ ] NOT_STARTED
- [ ] IN_PROGRESS
- [ ] COMPLETE

---

### HP-4: Create Validation Manifest System

**Rationale**: After each phase, verify expected files and metrics exist.

**Create File**: `scripts/validate_phase.py`
```python
"""Validate that a phase produced expected outputs."""

def validate_phase_1():
    """Check for exp0 summaries with required metrics."""
    required = ["valid_action_rate", "mean_cost_improvement_when_valid"]
    pass

def validate_phase_2():
    """Check for exp2a summary with diagnosis field."""
    pass

def validate_phase_3():
    """Check for constrained fixed lambda metrics."""
    pass

def validate_phase_4():
    """Check for constrained Lagrangian metrics."""
    pass

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["1", "2", "3", "4"], required=True)
    args = p.parse_args()
    # Run appropriate validator
```

**Implementation**:
- [ ] Create `scripts/validate_phase.py`
- [ ] Add checks for file existence, JSON validity, required fields
- [ ] Call before/after each phase in execution scripts
- [ ] Generate report: `results_summary/validation_report.txt`

**Status**:
- [ ] NOT_STARTED
- [ ] IN_PROGRESS
- [ ] COMPLETE

---

### HP-5: SLURM Job Chaining Examples

**Current State**: No guidance on running SLURM jobs sequentially with dependencies.

**Create File**: `slurm_jobs/examples/CHAINING_EXAMPLES.md`
```markdown
# SLURM Job Chaining Examples

## Pattern 1: Submit Training, Wait, Submit Evaluation

# Get job ID from training job
JOB_ID=$(sbatch --parsable ...)

# Submit evaluation with dependency
sbatch --dependency=afterok:$JOB_ID ...
```

**Implementation**:
- [ ] Document SLURM `--dependency` syntax
- [ ] Create 3-4 realistic chaining examples
- [ ] Add to `CORRECTED_EXECUTION_GUIDE.md` "Mode C"

**Status**:
- [ ] NOT_STARTED
- [ ] IN_PROGRESS
- [ ] COMPLETE

---

## MEDIUM PRIORITY IMPROVEMENTS (NICE TO HAVE)

### MP-1: Add Cost Estimation Utility

**File**: `scripts/estimate_cost.py`
```bash
# Usage:
python scripts/estimate_cost.py \
  --phase all \
  --gpu_type a100 \
  --region us-east \
  --currency usd
```

### MP-2: Tensorboard/Wandb Integration Guide

**File**: `docs/MONITORING_GUIDE.md`

**Content**:
- How to enable W&B in training scripts
- How to view live loss curves
- How to compare runs across phases

### MP-3: Hyperparameter Tuning Guide

**File**: `HYPERPARAMETER_TUNING.md`

**Content**:
- Sensitivity analysis for GRPO learning rate
- Lambda weight selection for constrained GRPO
- Batch size vs. gradient accumulation trade-offs

---

## DOCUMENTATION UPDATES

### DU-1: Update README.md

**Current**: Focuses on compilation; doesn't mention GRPO pipeline

**Add Section**: "## 🚀 GRPO/RL Pipeline"
- 100-word overview
- 3-step quick start
- Link to `CORRECTED_EXECUTION_GUIDE.md`

---

### DU-2: Deprecate QUICK_EXECUTION_CHECKLIST.md

**Action**:
- [ ] Add deprecation notice at top
- [ ] Link to `CORRECTED_EXECUTION_GUIDE.md`
- [ ] Archive to `docs/archived/QUICK_EXECUTION_CHECKLIST_OLD.md`

**Deprecation Notice**:
```markdown
> ⚠️ **DEPRECATED**: This guide is outdated and does not match the current pipeline.
> 
> **USE INSTEAD**: See [CORRECTED_EXECUTION_GUIDE.md](../CORRECTED_EXECUTION_GUIDE.md) for the current pipeline.
>
> **Archived**: A copy of this guide is available for reference at [docs/archived/QUICK_EXECUTION_CHECKLIST_OLD.md](../docs/archived/QUICK_EXECUTION_CHECKLIST_OLD.md).
```

---

### DU-3: Create INDEX.md

**File**: `INDEX.md`
```markdown
# CHEHAB Documentation Index

## For First-Time Users
1. [README.md](README.md) - Project overview
2. [CORRECTED_EXECUTION_GUIDE.md](CORRECTED_EXECUTION_GUIDE.md) - Full pipeline walkthrough

## For Advanced Users
1. [PIPELINE_ANALYSIS_AND_CORRECTIONS.md](PIPELINE_ANALYSIS_AND_CORRECTIONS.md) - Architecture & gaps analysis
2. [HPC_COMMANDS_RUNBOOK.md](Commands/HPC_COMMANDS_RUNBOOK.md) - Command reference
3. [SCIENTIFIC_ANALYSIS_AND_PIPELINE.md](SCIENTIFIC_ANALYSIS_AND_PIPELINE.md) - Theory & motivation

## For Developers
1. [training/grpo/README.md](training/grpo/README.md) - GRPO trainer docs
2. [training/sft/README.md](training/sft/README.md) - SFT trainer docs
3. [scripts/README.md](scripts/README.md) - Experiment runbook docs

## For Administrators
1. [slurm_jobs/README.md](slurm_jobs/README.md) - SLURM job management
2. [docs/MONITORING_GUIDE.md](docs/MONITORING_GUIDE.md) - W&B/TB monitoring
```

---

## TESTING CHECKLIST

### TC-1: Unit Tests

**Files to Create**:
- [ ] `tests/test_step1_decision.py` (decision logic)
- [ ] `tests/test_step2_route.py` (diagnosis routing)
- [ ] `tests/test_validate_phase.py` (validation script)

**Run**:
```bash
cd a:\chehab
python -m pytest tests/ -v
```

---

### TC-2: Integration Tests

**Test Scenarios**:
- [ ] **Scenario A**: Full pipeline with N_EVAL=10
  - Expected time: 30 minutes
  - Command: See CORRECTED_EXECUTION_GUIDE.md with N_EVAL=10
  
- [ ] **Scenario B**: Skip SFT refinement (CoT wins Phase 1)
  - Expected time: 20 minutes
  - Command: Run Phases 2-4 only

- [ ] **Scenario C**: Skip indexed retrain (diagnosis OK)
  - Expected time: 20 minutes
  - Command: Skip Phase 2.2

---

### TC-3: Manual Validation

**Checklist**:
- [ ] Phase 1: Two exp0 summaries created ✓
- [ ] Phase 1: Decision logic outputs correct decision ✓
- [ ] Phase 2: exp2a summary created with diagnosis ✓
- [ ] Phase 2 (if needed): exp2b summary created ✓
- [ ] Phase 3: Constrained fixed metrics saved ✓
- [ ] Phase 4: Constrained Lagrangian metrics saved ✓
- [ ] Final: comparison.json aggregates all phases ✓

---

## IMPLEMENTATION TIMELINE

### Week 1 (Feb 24-28, 2026) — ANALYSIS & PLANNING
- [x] Create PIPELINE_ANALYSIS_AND_CORRECTIONS.md
- [x] Create CORRECTED_EXECUTION_GUIDE.md
- [ ] Create this checklist
- [ ] Review with team (feedback iteration)

### Week 2 (Mar 3-7, 2026) — CRITICAL FIXES
- [ ] **CR-1**: Resolve SFT data format gap
- [ ] **CR-2**: Clarify constrained GRPO modes
- [ ] Test fixes on small dataset (N_EVAL=10)

### Week 3 (Mar 10-14, 2026) — HIGH PRIORITY ENHANCEMENTS
- [ ] **HP-1**: Create modular decision scripts
- [ ] **HP-2**: Update HPC_COMMANDS_RUNBOOK.md (Phase 1 branch)
- [ ] **HP-3**: Update HPC_COMMANDS_RUNBOOK.md (Phase 2 branch)
- [ ] **HP-4**: Create validation system
- [ ] Run Scenario A integration test

### Week 4 (Mar 17-21, 2026) — DOCUMENTATION & POLISH
- [ ] **HP-5**: SLURM chaining examples
- [ ] **DU-1,2,3**: README/INDEX updates
- [ ] Run full pipeline on full dataset (N_EVAL=200)
- [ ] Generate final results

---

## SIGN-OFF

| Role | Name | Status | Date |
|------|------|--------|------|
| Analysis | Copilot Agent | ✓ Complete | Feb 28, 2026 |
| Implementation | ML Engineer | [ ] Assigned | TBD |
| Testing | QA Lead | [ ] Assigned | TBD |
| Review | Project Lead | [ ] Assigned | TBD |

---

## APPENDIX: File Locations Reference

| Purpose | File | Status |
|---------|------|--------|
| Pipeline Overview | PIPELINE_ANALYSIS_AND_CORRECTIONS.md | ✓ Created |
| Execution Guide | CORRECTED_EXECUTION_GUIDE.md | ✓ Created |
| Implementation | This checklist | ✓ Created |
| Commands | Commands/HPC_COMMANDS_RUNBOOK.md | ⚠️ Needs update |
| Timeline | Commands/QUICK_REFERENCE.md | ⚠️ Needs review |
| Utilities | scripts/ | ⚠️ Partially complete |
| SLURM | slurm_jobs/ | ✓ Working |
| Training | training/grpo/, training/sft/ | ✓ Working |

---

**Document Version**: 1.0  
**Last Updated**: February 28, 2026  
**Owner**: ML Engineering Team
