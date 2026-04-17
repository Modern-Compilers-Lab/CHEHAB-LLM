#!/bin/bash
#
# Job-specific script for run_grpo_execute_outputs.
#
# Two phases:
#   1. Convert the GRPO opt_loop_multi_*.json into lite-1.0 schema.
#   2. Invoke run_all_vs_egraph_rl_benchmarks.py in single-variant mode
#      against the registered GRPO variant (grpo_nocod_constrained by
#      default; switch to grpo_cod_constrained via GRPO_VARIANT=... in
#      the config).
#
# CSV rows produced by this job will have source=<GRPO_VARIANT>, so they
# can be concatenated with the shared all_vs_egraph_rl_benchmarks.csv
# without any post-processing.
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_JOBS_ROOT/.." && pwd)}"

source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

JOB_NAME="run_grpo_execute_outputs"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

# --- Defaults (overridable via configs/run_grpo_execute_outputs.conf) -------
# Which registered GRPO variant to evaluate. Must match one of the entries in
# EXPRESSION_VARIANTS in run_all_vs_egraph_rl_benchmarks.py.
: ${GRPO_VARIANT:="grpo_nocod_constrained"}
: ${GRPO_OPT_LOOP_JSON:="$REPO_ROOT/chehab-llm/sft-grpo/training/grpo/outputs_constrained_nocod_restrective_context_new_reward/opt_loop_multi_1.json"}
: ${GRPO_CONVERTED_JSON:="$REPO_ROOT/results/grpo/${GRPO_VARIANT}_expressions.json"}
# Which variants to include in the run. Must contain $GRPO_VARIANT (the
# converter runs regardless). Add "egraph" / "rl" to benchmark GRPO
# side-by-side with the CHEHAB baselines in the same CSV.
#   Example: VARIANTS="egraph $GRPO_VARIANT"
: ${VARIANTS:="$GRPO_VARIANT"}
: ${ITERATIONS:=3}
: ${HE_WARMUP:=3}
: ${HE_MEASUREMENTS:=7}
: ${COMPILE_TIMEOUT_SECONDS:=72000}
: ${OUTPUT_CSV:="$REPO_ROOT/results/grpo_nocod_constrained_vs_egraph.csv"}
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
    log_info "GRPO_OPT_LOOP_JSON=$GRPO_OPT_LOOP_JSON"
    log_info "GRPO_CONVERTED_JSON=$GRPO_CONVERTED_JSON"
    log_info "OUTPUT_CSV=$OUTPUT_CSV"

    # --- Phase 0: load required HPC modules ---------------------------------
    # cmake is needed for the root CHEHAB build and the per-iteration HE
    # binary build. gcc provides the C++ toolchain. If either is unavailable
    # as a module, fall back silently — the conda env or system PATH may
    # have them.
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

    # --- Phase 2: convert GRPO JSON to lite-1.0 schema ---------------------
    local converter="$REPO_ROOT/scripts/convert_grpo_opt_loop_to_lite.py"
    verify_file "$converter" "Converter script" || return 1
    verify_file "$GRPO_OPT_LOOP_JSON" "GRPO opt_loop JSON" || return 1

    log_separator "="
    log_info "Converting GRPO opt_loop JSON to lite-1.0 schema..."
    log_info "  input:  $GRPO_OPT_LOOP_JSON"
    log_info "  output: $GRPO_CONVERTED_JSON"
    log_separator "="

    local convert_cmd=(python3 "$converter"
        --in  "$GRPO_OPT_LOOP_JSON"
        --out "$GRPO_CONVERTED_JSON")

    if log_duration "convert_grpo_opt_loop_to_lite" "${convert_cmd[@]}"; then
        log_info "Converter succeeded"
    else
        log_error "Converter failed"
        return 1
    fi

    # --- Phase 3: run the shared evaluation pipeline -----------------------
    local runner="$REPO_ROOT/scripts/run_all_vs_egraph_rl_benchmarks.py"
    verify_file "$runner" "run_all_vs_egraph_rl_benchmarks.py" || return 1

    # Map $GRPO_VARIANT -> the corresponding --*-json CLI flag expected by
    # run_all_vs_egraph_rl_benchmarks.py. Using the registered variant name
    # means CSV rows carry source=$GRPO_VARIANT (not a hijacked slot).
    local json_flag=""
    case "$GRPO_VARIANT" in
        grpo_nocod_constrained) json_flag="--grpo-nocod-constrained-json" ;;
        grpo_cod_constrained)   json_flag="--grpo-cod-constrained-json"   ;;
        *)
            log_error "Unknown GRPO_VARIANT='$GRPO_VARIANT' (expected grpo_nocod_constrained or grpo_cod_constrained)"
            return 1
            ;;
    esac

    # Sanity-check: $GRPO_VARIANT must be in $VARIANTS so the converter's
    # output JSON has a consumer. If the user put e.g. "egraph rl" without
    # a GRPO variant, warn rather than silently waste the convert step.
    if ! grep -qw "$GRPO_VARIANT" <<< "$VARIANTS"; then
        log_warn "GRPO_VARIANT='$GRPO_VARIANT' is not in VARIANTS='$VARIANTS' — the converted JSON will not be used."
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
        "$json_flag" "$GRPO_CONVERTED_JSON")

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
    log_info "Launching run_all against GRPO expressions:"
    log_info "  ${py_cmd[*]}"
    log_separator "="

    if log_duration "run_all_vs_egraph_rl_benchmarks_grpo" "${py_cmd[@]}"; then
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
