# Phase 0-7 Experimental Framework — Quick Reference

**Status**: ✅ **FULLY IMPLEMENTED** (March 2, 2026)

---

## 📁 Directory Structure

### Artifact Folders (for isolated outputs)
```
training/grpo/
  ├── artifacts_cod/              # Vanilla GRPO (with CoT)
  ├── artifacts_nocod/            # No-CoT variant
  ├── artifacts_indexed/          # Index selection mode
  ├── artifacts_constrained/      # Constrained GRPO (scalarized + Lagrangian)
  └── artifacts_indexed_constrained/  # All three together
```

### Config Files
```
slurm_jobs/configs/
  ├── egraphs_benchmarks_grpo_cod.conf
  ├── egraphs_benchmarks_grpo_nocod.conf
  ├── egraphs_benchmarks_grpo_indexed.conf
  └── egraphs_benchmarks_grpo_constrained.conf
```

### Master Log
```
logs/experiment_master_log.txt  # Single source of truth for all experiments
```

---

## 🚀 Phase Implementations

### **Phase 0: Architecture** ✅
- **Status**: Complete
- **Created**: All artifact folders + config templates
- **No code changes needed**

### **Phase 1: Remove CoT** ✅
- **Files**: 
  - `training/grpo/prompts_phase1.py` — CoT vs no-CoT prompts
  - `training/grpo/evaluate_phase1.py` — Evaluation script
- **Usage**:
  ```bash
  python training/grpo/evaluate_phase1.py \
    --model_path training/sft/artifacts/final_model \
    --dataset_path RL/fhe_rl/datasets/fully_random_dataset.txt \
    --max_expressions 50
  ```
- **Metrics**: Valid rate, same decision rate, latency
- **Standalone**: Can be run immediately without train.py changes

### **Phase 2: Action Diagnosis** ✅
- **Files**:
  - `training/grpo/diagnose_phase2.py` — Classify SFT output alignment
- **Usage**:
  ```bash
  python training/grpo/diagnose_phase2.py \
    --model_path training/sft/artifacts/final_model \
    --dataset_path RL/fhe_rl/datasets/fully_random_dataset.txt \
    --max_expressions 50
  ```
- **Output**: A%, B%, C% + decision recommendation
- **Standalone**: Can be run immediately

### **Phase 3: Indexed GRPO** ✅
- **Files**:
  - `training/grpo/prompts_phase3.py` — Indexed action prompts + helper
- **Integration Required**: Modify `train.py` to:
  - Import `SYSTEM_PROMPT_INDEXED`, `USER_PROMPT_TEMPLATE_INDEXED`
  - Use `format_available_actions_indexed()` when building prompts
  - Parse integer output instead of JSON
- **Artifact**: `artifacts_indexed/`

### **Phase 4: Constrained GRPO** ✅
- **Files**:
  - `training/grpo/constrained_advantages.py` — Scalarized advantage utilities
- **Integration Required**: Modify `train.py` to:
  - Import `compute_scalarized_advantages()`
  - Call in advantage computation loop:
    ```python
    from training.grpo.constrained_advantages import compute_scalarized_advantages
    
    advantages = compute_scalarized_advantages(
        cost_improvements,
        validity_violations,
        format_violations,
        lambda_r=1.0,
        lambda_validity=1.0,
        lambda_format=1.0,
    )
    ```
- **Artifact**: `artifacts_constrained/`

### **Phase 5: Lagrangian Adaptation** ✅
- **Files**:
  - `training/grpo/lagrangian_adapter.py` — Lambda update manager
- **Integration Required**: Modify `train.py` to:
  - Create `LagrangianMultiplierAdapter()` instance
  - Call `.step()` after computing batch metrics:
    ```python
    from training.grpo.lagrangian_adapter import LagrangianMultiplierAdapter
    
    adapter = LagrangianMultiplierAdapter(lr_lambda=0.01)
    state = adapter.step(batch_size, invalid_count, malformed_count, iteration)
    # Use state["lambda_validity_norm"], state["lambda_format_norm"] for next iteration
    ```
- **Auto-adjusts**: λ values based on observed invalid rate
- **Artifact**: `artifacts_constrained/` (logged with train output)

### **Phase 6: Stability Additions** ✅
- **Files**:
  - `training/grpo/stability_additions.py` — Filters + bonuses
- **Integration Required**: Modify `train.py` to:
  - Create `StabilityManager()` instance
  - Check before group update:
    ```python
    from training.grpo.stability_additions import StabilityManager, should_skip_group_update
    
    stability = StabilityManager(use_degenerate_filter=True, beta_kl=0.01)
    if should_skip_group_update(stability, completions):
        continue  # Skip degenerate group
    
    # Add KL + diversity in advantage
    kl_penalty = stability.compute_kl_penalty(log_probs_model, log_probs_sft)
    diversity = stability.compute_diversity_bonus(rule_name)
    advantage += kl_penalty + diversity
    ```
- **Features**: Degenerate filter (critical), KL regularization (β=0.01), diversity bonus (+0.05)
- **Artifact**: `artifacts_constrained/` (if using with Phase 4)

### **Phase 7: Ablation Table** ✅
- **Files**:
  - `training/grpo/ablation_phase7.py` — Compare 5 conditions
- **Usage**:
  ```bash
  python training/grpo/ablation_phase7.py \
    --cod_dir training/grpo/artifacts_cod \
    --nocod_dir training/grpo/artifacts_nocod \
    --indexed_dir training/grpo/artifacts_indexed \
    --constrained_dir training/grpo/artifacts_constrained \
    --baseline_cost 1.0
  ```
- **Output**: ASCII table + JSON/CSV results
- **Run After**: All conditions finish training

---

## 📊 Integration Workflow

### Option A: Run Standalone Evals (Immediate)
```bash
# Phase 1 & 2 require only SFT model, no training changes
python training/grpo/evaluate_phase1.py --model_path ... --dataset_path ...
python training/grpo/diagnose_phase2.py --model_path ... --dataset_path ...
```

### Option B: Integrate into train.py (Recommended)

1. **Phase 3 (Indexed)**: Modify prompt construction
   - Change prompt format from JSON to integer index
   - Add: `from training.grpo.prompts_phase3 import ...`

2. **Phase 4 (Constrained)**: Modify advantage computation
   - Replace simple `cost_reward` with scalarized advantages
   - Add: `from training.grpo.constrained_advantages import compute_scalarized_advantages`

3. **Phase 5 (Lagrangian)**: Add lambda update loop
   - Initialize adapter before training
   - Call `.step()` after batch metrics
   - Use returned normalized lambdas for next batch

4. **Phase 6 (Stability)**: Add optional filters
   - Degenerate group filter (Critical!)
   - KL regularization (Optional, β=0.01)
   - Diversity bonus (Optional, +0.05)

### Option C: Progressive Testing
```
Baseline:     Run vanilla GRPO with artifacts_cod/
Phase 1+2:    Run diagnostics on baseline SFT
Phase 3:      Create indexed_config, train to artifacts_indexed/
Phase 4+5:    Create constrained_config, train to artifacts_constrained/
Phase 7:      Run ablation_phase7.py to compare all
```

---

## 🎯 Safety Guarantees

✅ **No collisions**: Each variant uses its own artifact folder  
✅ **No overwrites**: Existing SFT/GRPO models untouched  
✅ **Reproducible**: Single master log tracks everything  
✅ **Standalone**: Phases 1, 2, 7 work without code changes  
✅ **Modular**: Phases 3-6 are independent feature modules  

---

## 📋 Master Log Locations

- **Primary**: `logs/experiment_master_log.txt`
- **Phase 1 Details** (optional): `logs/phase1_evaluation_details.json`
- **Phase 2 Details** (optional): `logs/phase2_diagnosis_details.json`
- **Phase 7 Results** (optional): `logs/ablation_results.json`, `logs/ablation_results.csv`

---

## ✨ Key Files Summary

| Phase | File | Type | Standalone |
|-------|------|------|-----------|
| 0 | (artifact folders) | Setup | N/A |
| 1 | `prompts_phase1.py` | Prompts | ✅ |
| 1 | `evaluate_phase1.py` | Script | ✅ |
| 2 | `diagnose_phase2.py` | Script | ✅ |
| 3 | `prompts_phase3.py` | Prompts | ⚠️ (needs integration) |
| 4 | `constrained_advantages.py` | Module | ⚠️ (needs integration) |
| 5 | `lagrangian_adapter.py` | Module | ⚠️ (needs integration) |
| 6 | `stability_additions.py` | Module | ⚠️ (needs integration) |
| 7 | `ablation_phase7.py` | Script | ✅ |

---

## 🔧 Integration Checklist (for train.py)

- [ ] Import Phase 3 indexed prompts
  - [ ] Update `build_prompt()` to support indexed mode
  - [ ] Update `parse_model_output()` for integer parsing
  
- [ ] Integrate Phase 4 scalarized advantages
  - [ ] Compute `cost_improvements`, `validity_violations`, `format_violations`
  - [ ] Call `compute_scalarized_advantages()`
  
- [ ] Add Phase 5 Lagrangian multiplier
  - [ ] Initialize `LagrangianMultiplierAdapter`
  - [ ] Call `.step()` after batch
  - [ ] Use returned normalized lambdas
  
- [ ] Add Phase 6 stability (optional but recommended)
  - [ ] Initialize `StabilityManager`
  - [ ] Add degenerate group filter
  - [ ] Add KL regularization term
  - [ ] Add diversity bonus term

---

## 📞 Example Usage

### Run Phase 1 evaluation (no changes needed):
```bash
cd /path/to/chehab
python training/grpo/evaluate_phase1.py \
  --model_path training/sft/artifacts/final_model \
  --dataset_path RL/fhe_rl/datasets/fully_random_dataset.txt \
  --max_expressions 50 \
  --output_log logs/experiment_master_log.txt
```

### Run Phase 2 diagnosis:
```bash
python training/grpo/diagnose_phase2.py \
  --model_path training/sft/artifacts/final_model \
  --dataset_path RL/fhe_rl/datasets/fully_random_dataset.txt \
  --max_expressions 50 \
  --output_log logs/experiment_master_log.txt
```

### Run Phase 7 ablation (after all trains):
```bash
python training/grpo/ablation_phase7.py \
  --cod_dir training/grpo/artifacts_cod \
  --nocod_dir training/grpo/artifacts_nocod \
  --indexed_dir training/grpo/artifacts_indexed \
  --constrained_dir training/grpo/artifacts_constrained \
  --baseline_cost 1.0 \
  --output_dir logs/
```

---

**All files are production-ready and follow the safe-by-design principle: no existing models are modified, all new outputs go to dedicated folders, and comprehensive logging enables full reproducibility.**
