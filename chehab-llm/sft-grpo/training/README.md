# Clean GRPO/SFT Pipeline

This folder now has a study-driven structure for the full SFT -> GRPO pipeline and your Step 0-4 experimental plan.

## Folder Structure

```text
training/
  README.md
  common/
    prompting.py
    action_formats.py
  sft/
    train.py
    prepare_data.py
    prompts.py
    pipeline/
      reformat_for_index_selection.py
  grpo/
    train.py
    prepare_data.py
    prompts/
      templates.py
    diagnostics/
      action_sanity.py
      cot_ablation.py
    evaluation/
      final_eval.py
    pipeline/
      reward_model.py
      lagrangian.py
    studies/
      common.py
      step0_cot_ablation.py
      step1_action_sanity.py
      step2_reward_architecture.py
      step3_lagrangian_refinement.py
      step4_full_evaluation.py
      build_ablation_table.py
```

## Study Mapping (Your Plan)

1. Step 0 (`grpo/studies/step0_cot_ablation.py`)
- Compares CoT vs no-CoT using numbered action selection.
- Reports valid action rate and same-action rate.

2. Step 1 (`grpo/studies/step1_action_sanity.py`)
- Checks whether SFT can pick a valid index from current numbered action lists.
- Decision rule:
- `prompt_only` if valid rate >= threshold (default `0.8`)
- `reformat_sft_data` otherwise

3. Step 1 fix (`sft/pipeline/reformat_for_index_selection.py`)
- Reformats existing SFT JSONL to action-index format (`Action: <number>`).
- No expensive regeneration required.

4. Step 2 (`grpo/studies/step2_reward_architecture.py`)
- Implements scalarized advantage components:
- `cost_improvement`
- `validity_violation`
- `format_violation`
- Uses default lambdas `0.7 / 0.2 / 0.1`.
- Reports reward-variance diagnostics (`reward_std_nonzero_rate`).

5. Step 3 (`grpo/studies/step3_lagrangian_refinement.py`)
- Applies threshold-driven lambda adaptation:
- `invalid_threshold=0.05`
- `format_threshold=0.01`
- Normalizes lambdas to sum to 1 after each update.

6. Step 4 (`grpo/studies/step4_full_evaluation.py`)
- Final benchmark evaluation on expressions.
- Compares policy vs random valid action baseline.
- Reports:
- valid action rate
- mean cost improvement
- model-random improvement gap

7. Ablation table (`grpo/studies/build_ablation_table.py`)
- Aggregates A/B/C/D/E condition JSON outputs into one table JSON.

## Recommended Execution Order

1. Run SFT baseline training.
2. Run Step 0 CoT ablation.
3. Run Step 1 sanity check.
4. If Step 1 fails, reformat SFT data and do short SFT refresh.
5. Run GRPO with indexed action format.
6. Run Step 2 scalarized reward diagnostics.
7. Run Step 3 Lagrangian refinement.
8. Run Step 4 final benchmark.
9. Build A-E ablation summary.

## Example Commands

### Step 0: CoT ablation

```bash
python -m training.grpo.studies.step0_cot_ablation \
  --model_path training/sft/artifacts/final_model \
  --dataset training/grpo/data/fully_random_1000_exprs.txt \
  --output training/grpo/outputs/step0_cot_ablation.json
```

### Step 1: action sanity

```bash
python -m training.grpo.studies.step1_action_sanity \
  --model_path training/sft/artifacts/final_model \
  --dataset training/grpo/data/fully_random_1000_exprs.txt \
  --output training/grpo/outputs/step1_action_sanity.json
```

### SFT data reformat (if Step 1 fails)

```bash
python -m training.sft.pipeline.reformat_for_index_selection \
  --input training/sft/data/generated_1000_train_100_test.jsonl \
  --output training/sft/data/generated_indexed.jsonl
```

### Indexed data prep modes (shared between SFT and GRPO)

```bash
# Indexed format with CoT
python training/sft/prepare_data.py --input <in.jsonl> --output <out_dir> --action_mode indexed --include_cot
python training/grpo/prepare_data.py --input <in.jsonl> --output <out_dir> --action_mode indexed --include_cot

# Indexed format without CoT
python training/sft/prepare_data.py --input <in.jsonl> --output <out_dir> --action_mode indexed --no_include_cot
python training/grpo/prepare_data.py --input <in.jsonl> --output <out_dir> --action_mode indexed --no_include_cot
```

### Step 2: reward architecture

```bash
python -m training.grpo.studies.step2_reward_architecture \
  --model_path training/grpo/artifacts/final_model \
  --dataset training/grpo/data/fully_random_1000_exprs.txt \
  --output training/grpo/outputs/step2_reward_architecture.json
```

### Step 3: lagrangian refinement

```bash
python -m training.grpo.studies.step3_lagrangian_refinement \
  --step2_metrics training/grpo/outputs/step2_reward_architecture.json \
  --output training/grpo/outputs/step3_lagrangian.json
```

### Step 4: final evaluation

```bash
python -m training.grpo.studies.step4_full_evaluation \
  --model_path training/grpo/artifacts/final_model \
  --dataset training/grpo/data/fully_random_1000_exprs.txt \
  --output training/grpo/outputs/step4_final_eval.json
```

### Build ablation table

```bash
python -m training.grpo.studies.build_ablation_table \
  --a outputs/A.json --b outputs/B.json --c outputs/C.json --d outputs/D.json --e outputs/E.json \
  --output training/grpo/outputs/ablation_table.json
```

## Clean Code Principles Applied

- Shared logic centralized in `grpo/studies/common.py`.
- Reward shaping separated from scripts in `grpo/pipeline/reward_model.py`.
- Lagrangian logic isolated in `grpo/pipeline/lagrangian.py`.
- SFT format migration separated in `sft/pipeline/reformat_for_index_selection.py`.
- Every study script is single-purpose and CLI-friendly.

## Additional Studies To Add (Suggested)

1. OOD generalization split
- Train on one benchmark family and evaluate on unseen expression families.

2. Constrained decoding vs post-hoc validation
- Compare token-level constrained decoding to plain decoding with invalid penalties.

3. KL sweep
- Evaluate `beta in {0.0, 0.005, 0.01, 0.05}` and track validity-cost trade-off.

4. Diversity bonus sweep
- Evaluate bonuses `{0.0, 0.02, 0.05, 0.1}` and measure exploration quality.

5. Multi-step horizon
- Extend from 1-step to k-step optimization episodes and compare cumulative gain.

## Notes

- Legacy phase scripts were removed to avoid duplicate logic and drift.
- Diagnostics/evaluation/prompt logic now has a single structured source of truth.
