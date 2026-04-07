# FHE RL Pipeline v3

Date: 2026-03-06

This version updates the pipeline to use separate `prepare` and `train` jobs for each GRPO variant.

## 1. What Changed

- The old combined GRPO flow (`RUN_PREPARE=1` + `RUN_TRAIN=1` in one run) is now split.
- Each GRPO variant now has dedicated files for:
  - `prepare` phase (`.sh`, `.conf`, `.sbatch`)
  - `train` phase (`.sh`, `.conf`, `.sbatch`)
- Prepare jobs run on CPU resources.
- Train jobs remain on GPU resources.

## 2. New File Matrix

### Base

- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_prepare.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_prepare.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_prepare.sbatch`
- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_train.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_train.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_train.sbatch`

### CoT (`cod`)

- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_cod_prepare.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_cod_prepare.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_cod_prepare.sbatch`
- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_cod_train.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_cod_train.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_cod_train.sbatch`

### no-CoT (`nocod`)

- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_nocod_prepare.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_nocod_prepare.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_nocod_prepare.sbatch`
- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_nocod_train.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_nocod_train.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_nocod_train.sbatch`

### Indexed

- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_indexed_prepare.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_indexed_prepare.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_indexed_prepare.sbatch`
- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_indexed_train.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_indexed_train.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_indexed_train.sbatch`

### Constrained

- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_constrained_prepare.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_constrained_prepare.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_constrained_prepare.sbatch`
- `slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo_constrained_train.sh`
- `slurm_jobs/configs/egraphs_benchmarks_grpo_constrained_train.conf`
- `slurm_jobs/jobs/egraphs_benchmarks_grpo_constrained_train.sbatch`

## 3. Resource Profiles

### Prepare Jobs (CPU)

All `*_prepare.sbatch` files now use:

```bash
#SBATCH --partition=compute
#SBATCH --qos=c2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=4-00:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ylm5958@nyu.edu
```

No GPU is requested in prepare jobs.

### Train Jobs (GPU)

All `*_train.sbatch` files keep the GPU setup from the GRPO training profile.

## 4. Execution Commands

Run from repo root:

```bash
cd /mnt/a/chehab
export REPO_ROOT="$PWD"
export SLURM_ROOT="$REPO_ROOT/slurm_jobs"
mkdir -p "$SLURM_ROOT/logs"
```

Submit one variant as `prepare -> train` with dependency:

```bash
submit_pair() {
  local stem="$1"  # e.g., grpo_nocod
  local prep train
  prep=$(sbatch --parsable --chdir "$REPO_ROOT" \
    --output "$SLURM_ROOT/logs/slurm-%j.out" \
    --error "$SLURM_ROOT/logs/slurm-%j.err" \
    "$SLURM_ROOT/jobs/egraphs_benchmarks_${stem}_prepare.sbatch")

  train=$(sbatch --parsable --dependency=afterok:${prep} --chdir "$REPO_ROOT" \
    --output "$SLURM_ROOT/logs/slurm-%j.out" \
    --error "$SLURM_ROOT/logs/slurm-%j.err" \
    "$SLURM_ROOT/jobs/egraphs_benchmarks_${stem}_train.sbatch")

  echo "${stem}: prep=${prep} train=${train}"
}
```

Submit all GRPO variants:

```bash
submit_pair grpo
submit_pair grpo_cod
submit_pair grpo_nocod
submit_pair grpo_indexed
submit_pair grpo_constrained
```

Submit constrained training with KL beta override:

```bash
prep=$(sbatch --parsable --chdir "$REPO_ROOT" \
  --output "$SLURM_ROOT/logs/slurm-%j.out" \
  --error "$SLURM_ROOT/logs/slurm-%j.err" \
  "$SLURM_ROOT/jobs/egraphs_benchmarks_grpo_constrained_prepare.sbatch")

sbatch --parsable --dependency=afterok:${prep} --chdir "$REPO_ROOT" \
  --output "$SLURM_ROOT/logs/slurm-%j.out" \
  --error "$SLURM_ROOT/logs/slurm-%j.err" \
  --export=ALL,BETA=0.01 \
  "$SLURM_ROOT/jobs/egraphs_benchmarks_grpo_constrained_train.sbatch"
```

## 5. Phase Flow (Current)

### Step 0: CoT Ablation

- Run CoT (`cod`) and no-CoT (`nocod`) using split jobs.
- Compare artifacts via `training/grpo/ablation_phase7.py`.

### Step 1: Available-Rules Sanity Check

- Run the numbered-action sanity check (50 expressions, greedy decoding, temperature 0).
- If validity is high, proceed to indexed/constrained GRPO.
- If validity is low, reformat SFT data and do 1-epoch SFT before GRPO.

### Step 2: P3/P4 and Scalarized Reward Direction

- Run indexed and constrained variants with split jobs.
- Track validity and optimization behavior from logs/artifacts.

### Step 3: Lagrangian Adaptation (Refinement)

- Keep `BETA=0.01`.
- Use constrained runs to monitor invalid/malformed behavior over time.
- Note: `lagrangian_adapter.py` and `constrained_advantages.py` currently exist as utilities and are not fully wired into `train.py`.

## 6. Monitoring

```bash
squeue -u "$USER"
tail -f "$SLURM_ROOT/logs/slurm-"*.out
```

## 7. Git Branch + Commit Commands

```bash
cd /mnt/a/chehab
git checkout -b feat/grpo-split-prepare-train-v3
git add \
  slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo*_prepare.sh \
  slurm_jobs/scripts/job_specific/egraphs_benchmarks_grpo*_train.sh \
  slurm_jobs/configs/egraphs_benchmarks_grpo*_prepare.conf \
  slurm_jobs/configs/egraphs_benchmarks_grpo*_train.conf \
  slurm_jobs/jobs/egraphs_benchmarks_grpo*_prepare.sbatch \
  slurm_jobs/jobs/egraphs_benchmarks_grpo*_train.sbatch

# Commands/ is gitignored in this repo, so force-add docs:
git add -f Commands/FHE_RL_Pipeline_v3.md Commands/FHE_RL_Pipeline_v3.pdf

git commit -m "Split GRPO into dedicated prepare/train pipelines for all variants (v3 docs + CPU prepare jobs)"
git push -u origin feat/grpo-split-prepare-train-v3
```
