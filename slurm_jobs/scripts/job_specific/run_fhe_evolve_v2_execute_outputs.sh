#!/bin/bash
#
# Job-specific script for run_fhe_evolve_v2_execute_outputs.
#
# Two phases:
#   1. Walk an fhe-evolve-v2 results dir and emit lite-1.0 JSONs (one
#      primary, one seed_b sparse).
#   2. Invoke run_all_vs_egraph_rl_benchmarks.py against the registered
#      v2 variant ($V2_VARIANT) so CSV rows carry source=$V2_VARIANT.
#
# CSV rows produced by this job slot directly into all_vs_egraph_rl
# without any post-processing — same columns, same measurement contract.
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_JOBS_ROOT/.." && pwd)}"

source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

JOB_NAME="run_fhe_evolve_v2_execute_outputs"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

# --- Defaults (overridable via configs/run_fhe_evolve_v2_execute_outputs.conf)
: ${V2_RESULTS_DIR:="$REPO_ROOT/chehab-llm/fhe-evolve-v2/results/mutation_crossover_reflection"}
: ${V2_VARIANT:="fhe_evolve_v2_mcr"}
: ${V2_CONVERTED_PRIMARY_JSON:="$REPO_ROOT/chehab-llm/fhe-evolve-v2/mcr_expressions.json"}
: ${V2_CONVERTED_SEEDB_JSON:="$REPO_ROOT/chehab-llm/fhe-evolve-v2/mcr_seedb_expressions.json"}
: ${SKIP_CONVERT:=0}
: ${VARIANTS:="$V2_VARIANT"}
: ${ITERATIONS:=3}
: ${HE_WARMUP:=3}
: ${HE_MEASUREMENTS:=7}
: ${COMPILE_TIMEOUT_SECONDS:=72000}
: ${OUTPUT_CSV:="$REPO_ROOT/results/${V2_VARIANT}_vs_egraph.csv"}
: ${BENCHMARK_FILTERS:=""}
: ${MAX_BENCHMARKS:=""}
: ${DRY_RUN:=0}
: ${SKIP_BUILD:=0}
: ${STOP_ON_ERROR:=0}
: ${RL_CONDA_ENV:=""}
: ${SEAL_DIR:=""}
: ${SEAL_CMAKE_PREFIX_PATH:=""}
: ${CONDA_ENV_FOR_SEAL:=""}

setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"
setup_cleanup_trap

main() {
    log_info "REPO_ROOT=$REPO_ROOT"
    log_info "V2_RESULTS_DIR=$V2_RESULTS_DIR"
    log_info "V2_VARIANT=$V2_VARIANT"
    log_info "V2_CONVERTED_PRIMARY_JSON=$V2_CONVERTED_PRIMARY_JSON"
    log_info "V2_CONVERTED_SEEDB_JSON=$V2_CONVERTED_SEEDB_JSON"
    log_info "OUTPUT_CSV=$OUTPUT_CSV"

    # --- Phase 0: load required HPC modules ---------------------------------
    if command -v module &>/dev/null; then
        log_info "Loading HPC modules (cmake, gcc)..."
        module load ${CMAKE_MODULE:-cmake} 2>/dev/null \
            && log_info "  cmake: $(which cmake) $(cmake --version | head -1)" \
            || log_warn "  cmake module load failed — relying on PATH"
        module load ${GCC_MODULE:-gcc/9.2.0} 2>/dev/null \
            && log_info "  gcc:   $(which gcc) $(gcc --version | head -1)" \
            || log_warn "  gcc module load failed — relying on PATH"
    fi

    # --- Phase 1: activate Python env (same as run_all_rl_egraph) ----------
    if [[ -n "$RL_CONDA_ENV" ]]; then
        log_info "Activating conda env: $RL_CONDA_ENV"
        setup_conda_env "$RL_CONDA_ENV" || {
            log_error "Failed to activate conda env $RL_CONDA_ENV"
            return 1
        }
    fi

    # SEAL discovery — propagate env vars cmake needs to find SEAL.
    if [[ -n "$SEAL_DIR" ]]; then
        export SEAL_DIR
        log_info "SEAL_DIR=$SEAL_DIR"
    fi
    if [[ -n "$SEAL_CMAKE_PREFIX_PATH" ]]; then
        export CMAKE_PREFIX_PATH="$SEAL_CMAKE_PREFIX_PATH:${CMAKE_PREFIX_PATH:-}"
        log_info "CMAKE_PREFIX_PATH updated from SEAL_CMAKE_PREFIX_PATH"
    fi

    # --- Phase 2: convert v2 cells to lite-1.0 JSONs -----------------------
    if [[ "${SKIP_CONVERT}" == "1" ]]; then
        log_info "SKIP_CONVERT=1 — using pre-built JSONs"
        if [[ ! -f "$V2_CONVERTED_PRIMARY_JSON" ]]; then
            log_error "Pre-built primary JSON not found: $V2_CONVERTED_PRIMARY_JSON"
            return 1
        fi
        log_info "  primary: $V2_CONVERTED_PRIMARY_JSON (pre-built)"
        [[ -f "$V2_CONVERTED_SEEDB_JSON" ]] && log_info "  seed_b:  $V2_CONVERTED_SEEDB_JSON (pre-built)"
    else
        local converter="$REPO_ROOT/scripts/convert_fhe_evolve_v2_to_lite.py"
        verify_file "$converter" "Converter script" || return 1
        if [[ ! -d "$V2_RESULTS_DIR" ]]; then
            log_error "V2_RESULTS_DIR not found: $V2_RESULTS_DIR"
            return 1
        fi

        log_separator "="
        log_info "Converting v2 cells to lite-1.0 schema..."
        log_info "  input dir: $V2_RESULTS_DIR"
        log_info "  primary:   $V2_CONVERTED_PRIMARY_JSON"
        log_info "  seed_b:    $V2_CONVERTED_SEEDB_JSON"
        log_separator "="

        local convert_cmd=(python3 "$converter"
            --results-dir "$V2_RESULTS_DIR"
            --out-primary "$V2_CONVERTED_PRIMARY_JSON"
            --out-seedb   "$V2_CONVERTED_SEEDB_JSON")

        if log_duration "convert_fhe_evolve_v2_to_lite" "${convert_cmd[@]}"; then
            log_info "Converter succeeded"
        else
            log_error "Converter failed"
            return 1
        fi
    fi

    # --- Phase 3: run the shared evaluation pipeline -----------------------
    local runner="$REPO_ROOT/scripts/run_all_vs_egraph_rl_benchmarks.py"
    verify_file "$runner" "run_all_vs_egraph_rl_benchmarks.py" || return 1

    # Map $V2_VARIANT -> CLI flag expected by run_all_vs_egraph_rl_benchmarks.
    local json_flag=""
    local converted_json=""
    case "$V2_VARIANT" in
        fhe_evolve_v2_mcr)
            json_flag="--fhe-evolve-v2-mcr-json"
            converted_json="$V2_CONVERTED_PRIMARY_JSON"
            ;;
        fhe_evolve_v2_mcr_seedb)
            json_flag="--fhe-evolve-v2-mcr-seedb-json"
            converted_json="$V2_CONVERTED_SEEDB_JSON"
            ;;
        *)
            log_error "Unknown V2_VARIANT='$V2_VARIANT' (expected fhe_evolve_v2_mcr or fhe_evolve_v2_mcr_seedb)"
            return 1
            ;;
    esac

    if ! grep -qw "$V2_VARIANT" <<< "$VARIANTS"; then
        log_warn "V2_VARIANT='$V2_VARIANT' is not in VARIANTS='$VARIANTS' — the converted JSON will not be used."
    fi

    # shellcheck disable=SC2206
    local variants_arr=($VARIANTS)
    local py_cmd=(python3 "$runner"
        --iterations "$ITERATIONS"
        --he-warmup "$HE_WARMUP"
        --he-measurements "$HE_MEASUREMENTS"
        --compile-timeout-seconds "$COMPILE_TIMEOUT_SECONDS"
        --output-csv "$OUTPUT_CSV"
        --variants "${variants_arr[@]}"
        "$json_flag" "$converted_json")

    if [[ -n "$BENCHMARK_FILTERS" ]]; then
        # shellcheck disable=SC2206
        local filters_arr=($BENCHMARK_FILTERS)
        for b in "${filters_arr[@]}"; do
            py_cmd+=(--benchmark "$b")
        done
    fi

    [[ -n "$MAX_BENCHMARKS"   ]] && py_cmd+=(--max-benchmarks "$MAX_BENCHMARKS")
    [[ "$DRY_RUN"       == "1" ]] && py_cmd+=(--dry-run)
    [[ "$SKIP_BUILD"    == "1" ]] && py_cmd+=(--skip-build)
    [[ "$STOP_ON_ERROR" == "1" ]] && py_cmd+=(--stop-on-error)

    log_separator "="
    log_info "Launching run_all against fhe-evolve-v2 expressions:"
    log_info "  ${py_cmd[*]}"
    log_separator "="

    if log_duration "run_all_vs_egraph_rl_benchmarks_${V2_VARIANT}" "${py_cmd[@]}"; then
        log_info "Runner completed successfully"
        if [[ -f "$OUTPUT_CSV" ]]; then
            local csv_size csv_rows
            csv_size=$(du -h "$OUTPUT_CSV" 2>/dev/null | cut -f1)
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
