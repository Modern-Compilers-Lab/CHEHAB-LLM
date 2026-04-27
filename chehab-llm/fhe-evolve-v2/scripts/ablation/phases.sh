#!/usr/bin/env bash
# Phase orchestration — convenience wrappers around run_ablation.sh
# matching the ablation plan (Phases 1–4).
#
# Usage (WSL):
#     export OPENROUTER_API_KEY=...
#     export BENCHMARKS_FILE=/mnt/d/chehab/RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt
#     export EVALUATOR=/mnt/d/chehab/chehab-llm/fhe-evolve-v2/evaluate_veclang.py
#     export CHEHAB_ROOT=/mnt/d/chehab          # optional, auto-detected if omitted
#     bash scripts/ablation/phases.sh smoke
#     bash scripts/ablation/phases.sh phase1
#     bash scripts/ablation/phases.sh phase2
#     bash scripts/ablation/phases.sh phase3
#     bash scripts/ablation/phases.sh phase4
#
# How benchmark names work
# ------------------------
# Benchmark expressions are stored one-per-line in BENCHMARKS_FILE as:
#   <veclang-expression>:<benchmark_name>
# The runner looks up each name, writes a per-cell reference.vec, and sets
# the REFERENCE_EXPRESSION_PATH / VECLANG_INPUT_SLOT_COUNT env vars before
# invoking python -m fhe_evolve.cli.
#
# Per-phase timeout override env vars (optional):
#   SMOKE_TIMEOUT    default 3h
#   PHASE1_TIMEOUT   default 3h
#   PHASE2_TIMEOUT   default 3h
#   PHASE3_TIMEOUT   default 3h
#   PHASE4_TIMEOUT   default 3h
#
# All phases write under results/phaseN/ so re-runs are idempotent.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER="$REPO_ROOT/scripts/ablation/run_ablation.sh"

[[ -n "${BENCHMARKS_FILE:-}" ]] || { echo "set BENCHMARKS_FILE"; exit 2; }
[[ -n "${EVALUATOR:-}"       ]] || { echo "set EVALUATOR"; exit 2; }

# CHEHAB_ROOT: default to two directories above the repo root
# (repo lives at chehab/chehab-llm/fhe-evolve-v2, so two levels up = chehab)
CHEHAB_ROOT="${CHEHAB_ROOT:-$(cd "$REPO_ROOT/../.." && pwd)}"

PHASE="${1:-}"
case "$PHASE" in

smoke)
    SMOKE_BENCH="${SMOKE_BENCH:-box_blur_3}"
    SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-3h}"
    bash "$RUNNER" \
        --configs c2 \
        --benchmarks "$SMOKE_BENCH" \
        --benchmarks-file "$BENCHMARKS_FILE" \
        --evaluator       "$EVALUATOR" \
        --chehab-root     "$CHEHAB_ROOT" \
        --timeout "$SMOKE_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/smoke"
    ;;

phase1)
    EASY=(box_blur_3 lin_reg_3 gx_kernel_3 dot_product_3)
    MEDIUM=(poly_reg_5 l2_distance_8 roberts_cross_5 hamming_dist_5)
    HARD=(max_5 sort_4 gy_kernel_5 box_blur_8)
    CORE=("${EASY[@]}" "${MEDIUM[@]}" "${HARD[@]}")
    PHASE1_TIMEOUT="${PHASE1_TIMEOUT:-3h}"

    bash "$RUNNER" \
        --configs c2 c3 c4 c5 c6 c7 \
        --benchmarks "${CORE[@]}" \
        --benchmarks-file "$BENCHMARKS_FILE" \
        --evaluator       "$EVALUATOR" \
        --chehab-root     "$CHEHAB_ROOT" \
        --timeout "$PHASE1_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase1"
    ;;

phase2)
    PHASE2_TIMEOUT="${PHASE2_TIMEOUT:-3h}"

    bash "$RUNNER" \
        --configs c4 \
        --benchmarks hamming_dist_8 hamming_dist_16 \
                     l2_distance_16 l2_distance_32 \
                     dot_product_16 dot_product_32 \
                     poly_reg_16    gx_kernel_16 \
        --benchmarks-file "$BENCHMARKS_FILE" \
        --evaluator       "$EVALUATOR" \
        --chehab-root     "$CHEHAB_ROOT" \
        --timeout "$PHASE2_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase2"

    bash "$RUNNER" \
        --configs c5 \
        --benchmarks box_blur_16 box_blur_32 \
                     lin_reg_16  lin_reg_32 \
                     roberts_cross_16 roberts_cross_32 \
                     gy_kernel_16 matrix_mul_16 \
        --benchmarks-file "$BENCHMARKS_FILE" \
        --evaluator       "$EVALUATOR" \
        --chehab-root     "$CHEHAB_ROOT" \
        --timeout "$PHASE2_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase2"
    ;;

phase3)
    PHASE3_TIMEOUT="${PHASE3_TIMEOUT:-3h}"
    SIZES=(3 4 5 8 16)
    for fam in box_blur lin_reg dot_product; do
        SKILLS_DIR="$REPO_ROOT/results/phase3/$fam/skills"
        mkdir -p "$SKILLS_DIR"
        BENCHES=()
        for s in "${SIZES[@]}"; do BENCHES+=("${fam}_${s}"); done

        bash "$RUNNER" \
            --configs c6 \
            --benchmarks "${BENCHES[@]}" \
            --benchmarks-file "$BENCHMARKS_FILE" \
            --evaluator       "$EVALUATOR" \
            --chehab-root     "$CHEHAB_ROOT" \
            --timeout "$PHASE3_TIMEOUT" \
            --results-dir "$REPO_ROOT/results/phase3/$fam" \
            --skills-dir "$SKILLS_DIR"
    done
    ;;

phase4)
    PHASE4_TIMEOUT="${PHASE4_TIMEOUT:-3h}"
    BENCHES=(
        max_3 max_4 max_5
        sort_3 sort_4
        box_blur_3 box_blur_4 box_blur_5 box_blur_8 box_blur_16 box_blur_32
        lin_reg_3 lin_reg_4 lin_reg_5 lin_reg_8 lin_reg_16 lin_reg_32
        hamming_dist_3 hamming_dist_4 hamming_dist_5 hamming_dist_8 hamming_dist_16 hamming_dist_32
        poly_reg_3 poly_reg_4 poly_reg_5 poly_reg_8 poly_reg_16 poly_reg_32
        l2_distance_3 l2_distance_4 l2_distance_5 l2_distance_8 l2_distance_16 l2_distance_32
        dot_product_3 dot_product_4 dot_product_5 dot_product_8 dot_product_16 dot_product_32
        gx_kernel_3 gx_kernel_4 gx_kernel_5 gx_kernel_8 gx_kernel_16 gx_kernel_32
        gy_kernel_3 gy_kernel_4 gy_kernel_5 gy_kernel_8 gy_kernel_16 gy_kernel_32
        roberts_cross_3 roberts_cross_4 roberts_cross_5 roberts_cross_8 roberts_cross_16 roberts_cross_32
        matrix_mul_3 matrix_mul_4 matrix_mul_5 matrix_mul_8 matrix_mul_16
    )

    bash "$RUNNER" \
        --configs c3 c7 \
        --benchmarks "${BENCHES[@]}" \
        --benchmarks-file "$BENCHMARKS_FILE" \
        --evaluator       "$EVALUATOR" \
        --chehab-root     "$CHEHAB_ROOT" \
        --timeout "$PHASE4_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase4"
    ;;

*)
    echo "Usage: $0 {smoke|phase1|phase2|phase3|phase4}" >&2
    exit 2
    ;;
esac
