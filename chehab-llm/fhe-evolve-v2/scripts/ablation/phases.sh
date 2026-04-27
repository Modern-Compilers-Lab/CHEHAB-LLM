#!/usr/bin/env bash
# Phase orchestration — convenience wrappers around run_ablation.sh
# matching the ablation plan (Phases 1–4).
#
# Usage (WSL):
#     export OPENROUTER_API_KEY=...
#     export BENCHMARKS_DIR=/path/to/CHEHAB/benchmarks/veclang
#     export EVALUATOR=evaluate_veclang.py
#     bash scripts/ablation/phases.sh phase1     # ~$170, days 2–4
#     bash scripts/ablation/phases.sh phase2     # ~$32,  day 5
#     bash scripts/ablation/phases.sh phase3     # ~$40,  day 5–6
#     bash scripts/ablation/phases.sh phase4     # ~$220, days 7–8
#     bash scripts/ablation/phases.sh smoke      # 1 benchmark, c2 only
#
# Iteration count
# ---------------
# v1 convention: ``max_iterations`` lives in the config (default
# ``configs/default_config.yaml`` ships ``200``). Phases below pass a
# wall-clock ``--timeout`` instead, so the per-run cap is "complete
# 200 iterations OR hit the timeout, whichever comes first" — exactly
# how v1 was usually invoked.
#
# Per-phase override env vars (optional):
#   SMOKE_BENCH      default box_blur_3
#   SMOKE_TIMEOUT    default 3h
#   PHASE1_TIMEOUT   default 30m
#   PHASE2_TIMEOUT   default 30m
#   PHASE3_TIMEOUT   default 30m
#   PHASE4_TIMEOUT   default 60m
#
# All phases write under ``results/phaseN/`` so re-runs are idempotent.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNNER="$REPO_ROOT/scripts/ablation/run_ablation.sh"

[[ -n "${BENCHMARKS_DIR:-}" ]] || { echo "set BENCHMARKS_DIR"; exit 2; }
[[ -n "${EVALUATOR:-}"      ]] || { echo "set EVALUATOR"; exit 2; }

PHASE="${1:-}"
case "$PHASE" in

smoke)
    # Single (config, benchmark) pair to confirm the wiring works.
    # Iteration count comes from the config (default 200); timeout
    # caps wall-clock at 10 minutes by default — override via
    # SMOKE_TIMEOUT / SMOKE_BENCH.
    SMOKE_BENCH="${SMOKE_BENCH:-box_blur_3}"
    SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-3h}"
    bash "$RUNNER" \
        --configs c2 \
        --benchmarks "$SMOKE_BENCH" \
        --benchmarks-dir "$BENCHMARKS_DIR" \
        --evaluator       "$EVALUATOR" \
        --timeout "$SMOKE_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/smoke"
    ;;

phase1)
    # Common-core ablation: 12 benchmarks × 6 configs.
    # Easy / medium / hard mix; every config sees the same input set.
    # 30-minute wall-clock cap per cell (the per-run time observed in
    # v1 at max_iterations=200 was usually <20m; 30m leaves headroom).
    EASY=(box_blur_3 lin_reg_3 gx_kernel_3 dot_product_3)
    MEDIUM=(poly_reg_5 l2_distance_8 roberts_cross_5 hamming_dist_5)
    HARD=(max_5 sort_4 gy_kernel_5 box_blur_8)
    CORE=("${EASY[@]}" "${MEDIUM[@]}" "${HARD[@]}")
    PHASE1_TIMEOUT="${PHASE1_TIMEOUT:-3h}"

    bash "$RUNNER" \
        --configs c2 c3 c4 c5 c6 c7 \
        --benchmarks "${CORE[@]}" \
        --benchmarks-dir "$BENCHMARKS_DIR" \
        --evaluator       "$EVALUATOR" \
        --timeout "$PHASE1_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase1"
    ;;

phase2)
    # Stateless rotation: c4 and c5 each get their own extra
    # benchmarks. Stateless components don't carry state across runs,
    # so different benchmarks per config still produce a usable signal.
    PHASE2_TIMEOUT="${PHASE2_TIMEOUT:-3h}"

    bash "$RUNNER" \
        --configs c4 \
        --benchmarks hamming_dist_8 hamming_dist_16 \
                     l2_distance_16 l2_distance_32 \
                     dot_product_16 dot_product_32 \
                     poly_reg_16    gx_kernel_16 \
        --benchmarks-dir "$BENCHMARKS_DIR" \
        --evaluator       "$EVALUATOR" \
        --timeout "$PHASE2_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase2"

    bash "$RUNNER" \
        --configs c5 \
        --benchmarks box_blur_16 box_blur_32 \
                     lin_reg_16  lin_reg_32 \
                     roberts_cross_16 roberts_cross_32 \
                     gy_kernel_16 matrix_mul_16 \
        --benchmarks-dir "$BENCHMARKS_DIR" \
        --evaluator       "$EVALUATOR" \
        --timeout "$PHASE2_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase2"
    ;;

phase3)
    # Stateful skill_memory transfer: 3 families × 5 sizes,
    # SEQUENTIALLY with a SHARED skills_dir per family so curator
    # writes from earlier sizes accumulate and inform later sizes.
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
            --benchmarks-dir "$BENCHMARKS_DIR" \
            --evaluator       "$EVALUATOR" \
            --timeout "$PHASE3_TIMEOUT" \
            --results-dir "$REPO_ROOT/results/phase3/$fam" \
            --skills-dir "$SKILLS_DIR"
    done
    ;;

phase4)
    # Headline run: full benchmark suite under c3 (algorithmic
    # baseline) and c7 (full system). 70 benchmarks × 2 configs.
    # Longer wall-clock cap because the bigger benchmarks (sort_4,
    # box_blur_32) need more time to converge; the config's
    # max_iterations still caps total work.
    PHASE4_TIMEOUT="${PHASE4_TIMEOUT:-3h}"
    BENCHES=(
        # max / sort
        max_3 max_4 max_5
        sort_3 sort_4
        # box_blur (6 sizes)
        box_blur_3 box_blur_4 box_blur_5 box_blur_8 box_blur_16 box_blur_32
        # lin_reg (6)
        lin_reg_3 lin_reg_4 lin_reg_5 lin_reg_8 lin_reg_16 lin_reg_32
        # hamming_dist (6)
        hamming_dist_3 hamming_dist_4 hamming_dist_5 hamming_dist_8 hamming_dist_16 hamming_dist_32
        # poly_reg (6)
        poly_reg_3 poly_reg_4 poly_reg_5 poly_reg_8 poly_reg_16 poly_reg_32
        # l2_distance (6)
        l2_distance_3 l2_distance_4 l2_distance_5 l2_distance_8 l2_distance_16 l2_distance_32
        # dot_product (6)
        dot_product_3 dot_product_4 dot_product_5 dot_product_8 dot_product_16 dot_product_32
        # gx_kernel (6)
        gx_kernel_3 gx_kernel_4 gx_kernel_5 gx_kernel_8 gx_kernel_16 gx_kernel_32
        # gy_kernel (6)
        gy_kernel_3 gy_kernel_4 gy_kernel_5 gy_kernel_8 gy_kernel_16 gy_kernel_32
        # roberts_cross (6)
        roberts_cross_3 roberts_cross_4 roberts_cross_5 roberts_cross_8 roberts_cross_16 roberts_cross_32
        # matrix_mul (varies; adjust to your benchmark tree)
        matrix_mul_3 matrix_mul_4 matrix_mul_5 matrix_mul_8 matrix_mul_16
    )

    bash "$RUNNER" \
        --configs c3 c7 \
        --benchmarks "${BENCHES[@]}" \
        --benchmarks-dir "$BENCHMARKS_DIR" \
        --evaluator       "$EVALUATOR" \
        --timeout "$PHASE4_TIMEOUT" \
        --results-dir "$REPO_ROOT/results/phase4"
    ;;

*)
    echo "Usage: $0 {smoke|phase1|phase2|phase3|phase4}" >&2
    exit 2
    ;;
esac
