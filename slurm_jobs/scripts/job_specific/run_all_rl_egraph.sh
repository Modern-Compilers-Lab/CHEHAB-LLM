#!/bin/bash
#
# Job-specific script for run_all_rl_egraph.
# Runs scripts/run_all_vs_egraph_rl_benchmarks.py with stable-measurement
# defaults (extra HE warmup + more measured runs, more outer compile iters)
# across all variants: egraph, rl, agentic_real_execution,
# agentic_without_execution, fhe_evolve_raw, fhe_evolve_raw_long_timeout.
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_JOBS_ROOT/.." && pwd)}"

source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

JOB_NAME="run_all_rl_egraph"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

# --- Defaults (overridable via configs/run_all_rl_egraph.conf) -----------------
: ${ITERATIONS:=3}
: ${HE_WARMUP:=3}
: ${HE_MEASUREMENTS:=7}
: ${COMPILE_TIMEOUT_SECONDS:=72000}
: ${VARIANTS:="egraph rl agentic_real_execution agentic_without_execution fhe_evolve_raw fhe_evolve_raw_long_timeout"}
: ${OUTPUT_CSV:="$REPO_ROOT/results/all_vs_egraph_rl_benchmarks.csv"}
: ${BENCHMARK_FILTERS:=""}
: ${MAX_BENCHMARKS:=""}
: ${DRY_RUN:=0}
: ${SKIP_BUILD:=0}
: ${STOP_ON_ERROR:=0}
: ${GIT_LFS_PULL:=0}
: ${AGENTIC_REAL_EXECUTION_JSON:=""}
: ${AGENTIC_WITHOUT_EXECUTION_JSON:=""}
: ${FHE_EVOLVE_RAW_JSON:=""}
: ${FHE_EVOLVE_RAW_LONG_TIMEOUT_JSON:=""}

setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"
setup_cleanup_trap

main() {
    log_info "Environment:"
    log_info "  REPO_ROOT=$REPO_ROOT"
    log_info "  ITERATIONS=$ITERATIONS"
    log_info "  HE_WARMUP=$HE_WARMUP"
    log_info "  HE_MEASUREMENTS=$HE_MEASUREMENTS"
    log_info "  VARIANTS=$VARIANTS"
    log_info "  OUTPUT_CSV=$OUTPUT_CSV"

    # CHEHAB uses SEAL + C++ toolchain; match the other jobs and load gcc/9.2.0.
    log_info "Loading required modules..."
    load_modules gcc/9.2.0 || log_warn "module load gcc/9.2.0 failed — continuing"

    # Python env: prefer .venv_rl (used by run_all_vs_egraph_rl_benchmarks.py's
    # make_env) if present, otherwise fall back to the system python.
    if [[ -d "$REPO_ROOT/.venv_rl" ]]; then
        setup_python_env "$REPO_ROOT/.venv_rl" || log_warn "venv activation failed — continuing with system python"
    else
        log_warn ".venv_rl not found at $REPO_ROOT/.venv_rl — using system python"
    fi

    # Pull Git LFS objects (agentic JSONs) if requested.
    if [[ "$GIT_LFS_PULL" == "1" ]]; then
        if command -v git-lfs &>/dev/null || git lfs version &>/dev/null; then
            log_info "Running: git lfs pull (results/*.json)"
            (cd "$REPO_ROOT" && git lfs pull --include="results/**/*.json") \
                || log_warn "git lfs pull failed — continuing with whatever is on disk"
        else
            log_warn "git-lfs not available but GIT_LFS_PULL=1 requested"
        fi
    fi

    verify_directory "$REPO_ROOT" "Repo root" || return 1
    verify_file "$REPO_ROOT/scripts/run_all_vs_egraph_rl_benchmarks.py" "run_all script" || return 1

    # Build Python CLI args.
    local py_cmd=(python3 "$REPO_ROOT/scripts/run_all_vs_egraph_rl_benchmarks.py"
        --iterations "$ITERATIONS"
        --he-warmup "$HE_WARMUP"
        --he-measurements "$HE_MEASUREMENTS"
        --compile-timeout-seconds "$COMPILE_TIMEOUT_SECONDS"
        --output-csv "$OUTPUT_CSV")

    # Variants (space-separated string -> argv).
    # shellcheck disable=SC2206
    local variants_arr=($VARIANTS)
    py_cmd+=(--variants "${variants_arr[@]}")

    # Optional JSON path overrides.
    [[ -n "$AGENTIC_REAL_EXECUTION_JSON"     ]] && py_cmd+=(--agentic-real-execution-json "$AGENTIC_REAL_EXECUTION_JSON")
    [[ -n "$AGENTIC_WITHOUT_EXECUTION_JSON"  ]] && py_cmd+=(--agentic-without-execution-json "$AGENTIC_WITHOUT_EXECUTION_JSON")
    [[ -n "$FHE_EVOLVE_RAW_JSON"             ]] && py_cmd+=(--fhe-evolve-raw-json "$FHE_EVOLVE_RAW_JSON")
    [[ -n "$FHE_EVOLVE_RAW_LONG_TIMEOUT_JSON" ]] && py_cmd+=(--fhe-evolve-raw-long-timeout-json "$FHE_EVOLVE_RAW_LONG_TIMEOUT_JSON")

    # Optional benchmark filters (space-separated, each passed as its own --benchmark).
    if [[ -n "$BENCHMARK_FILTERS" ]]; then
        # shellcheck disable=SC2206
        local filters_arr=($BENCHMARK_FILTERS)
        for b in "${filters_arr[@]}"; do
            py_cmd+=(--benchmark "$b")
        done
    fi

    [[ -n "$MAX_BENCHMARKS"    ]] && py_cmd+=(--max-benchmarks "$MAX_BENCHMARKS")
    [[ "$DRY_RUN"        == "1" ]] && py_cmd+=(--dry-run)
    [[ "$SKIP_BUILD"     == "1" ]] && py_cmd+=(--skip-build)
    [[ "$STOP_ON_ERROR"  == "1" ]] && py_cmd+=(--stop-on-error)

    log_separator "="
    log_info "Launching benchmark runner:"
    log_info "  ${py_cmd[*]}"
    log_separator "="

    if log_duration "run_all_vs_egraph_rl_benchmarks" "${py_cmd[@]}"; then
        log_info "Runner completed successfully"
        if [[ -f "$OUTPUT_CSV" ]]; then
            local csv_size
            csv_size=$(du -h "$OUTPUT_CSV" 2>/dev/null | cut -f1)
            local csv_rows
            csv_rows=$(wc -l < "$OUTPUT_CSV")
            log_info "CSV: $OUTPUT_CSV (size=${csv_size:-?}, rows=${csv_rows:-?})"
        else
            log_warn "Expected CSV not found: $OUTPUT_CSV"
        fi
    else
        log_error "Runner failed"
        return 1
    fi

    return 0
}

if main; then
    exit_code=0
    log_job_footer $exit_code
    exit $exit_code
else
    exit_code=$?
    log_job_footer $exit_code
    exit $exit_code
fi
