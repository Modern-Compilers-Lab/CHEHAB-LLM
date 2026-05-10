#!/bin/bash
#
# Job-specific script for run_all_rl_egraph.
# Runs scripts/run_all_vs_egraph_rl_benchmarks.py across the full variant set:
#   egraph, rl,
#   agentic_{real,without}_execution (claude-sonnet),
#   agentic_codex_{real,without}_execution,
#   agentic_haiku_without_execution,
#   agentic_opencode_real_execution,
#   fhe_evolve_v1, fhe_evolve_v2_c{3,4,45,5,6,7},
#   grpo_v1_nocod, grpo_v1_cod_stable, grpo_v2_cod_structural.
# All expression-variant inputs default to
#   $REPO_ROOT/results/comparaisons_v2/2026-05-10/raw_inputs/by_variant/<slug>/agent.json
# (set in the Python script). Override paths via env vars in the conf.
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
: ${VARIANTS:="egraph rl agentic_real_execution agentic_without_execution agentic_codex_real_execution agentic_codex_without_execution agentic_haiku_without_execution agentic_opencode_real_execution fhe_evolve_v1 fhe_evolve_v2_c3 fhe_evolve_v2_c4 fhe_evolve_v2_c45 fhe_evolve_v2_c5 fhe_evolve_v2_c6 fhe_evolve_v2_c7 grpo_v1_nocod grpo_v1_cod_stable grpo_v2_cod_structural"}
# OUTPUT_CSV: leave empty to let the Python script pick
# results/full_comparison_<today>.csv (its own default).
: ${OUTPUT_CSV:=""}
: ${BENCHMARK_FILTERS:=""}
: ${MAX_BENCHMARKS:=""}
: ${DRY_RUN:=0}
: ${SKIP_BUILD:=0}
: ${STOP_ON_ERROR:=0}
: ${GIT_LFS_PULL:=0}
: ${RL_CONDA_ENV:=""}
# Optional per-variant JSON overrides. Empty = use Python script's default
# (by_variant/<slug>/agent.json under comparaisons_v2/2026-05-10).
: ${AGENTIC_REAL_EXECUTION_JSON:=""}
: ${AGENTIC_WITHOUT_EXECUTION_JSON:=""}
: ${AGENTIC_CODEX_REAL_EXECUTION_JSON:=""}
: ${AGENTIC_CODEX_WITHOUT_EXECUTION_JSON:=""}
: ${AGENTIC_HAIKU_WITHOUT_EXECUTION_JSON:=""}
: ${AGENTIC_OPENCODE_REAL_EXECUTION_JSON:=""}
: ${FHE_EVOLVE_V1_JSON:=""}
: ${FHE_EVOLVE_V2_C3_JSON:=""}
: ${FHE_EVOLVE_V2_C4_JSON:=""}
: ${FHE_EVOLVE_V2_C45_JSON:=""}
: ${FHE_EVOLVE_V2_C5_JSON:=""}
: ${FHE_EVOLVE_V2_C6_JSON:=""}
: ${FHE_EVOLVE_V2_C7_JSON:=""}
: ${GRPO_V1_NOCOD_JSON:=""}
: ${GRPO_V1_COD_STABLE_JSON:=""}
: ${GRPO_V2_COD_STRUCTURAL_JSON:=""}

# SEAL discovery: the per-iteration HE binary is built by an inner
#   cmake -S . -B build
# that calls find_package(SEAL 4.1 REQUIRED). Set ONE of:
#   SEAL_DIR              -> dir containing SEALConfig.cmake (e.g. <prefix>/lib/cmake/SEAL-4.1)
#   SEAL_CMAKE_PREFIX_PATH-> install prefix of SEAL (added to CMAKE_PREFIX_PATH)
#   CONDA_ENV_FOR_SEAL    -> conda env name to activate (SEAL is usually installed into $CONDA_PREFIX)
# If none are set, falls back to $CONDA_PREFIX (if active) before failing pre-flight.
: ${SEAL_DIR:=""}
: ${SEAL_CMAKE_PREFIX_PATH:=""}
: ${CONDA_ENV_FOR_SEAL:=""}

setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"
setup_cleanup_trap

# Run a tiny throwaway cmake project that only does find_package(SEAL 4.1).
# Returns 0 if SEAL is findable in the current env, non-zero otherwise.
# Inherits SEAL_DIR / CMAKE_PREFIX_PATH from the calling shell.
_seal_findable_check() {
    if ! command -v cmake &>/dev/null; then
        log_warn "cmake not on PATH — skipping SEAL pre-flight"
        return 0
    fi
    local probe_dir
    probe_dir="$(mktemp -d -t seal_probe.XXXXXX 2>/dev/null || echo "/tmp/seal_probe.$$")"
    mkdir -p "$probe_dir"
    cat > "$probe_dir/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.13)
project(seal_probe LANGUAGES CXX)
find_package(SEAL 4.1 REQUIRED)
EOF
    local probe_log="$probe_dir/cmake.log"
    if cmake -S "$probe_dir" -B "$probe_dir/build" >"$probe_log" 2>&1; then
        rm -rf "$probe_dir"
        return 0
    fi
    log_warn "SEAL pre-flight cmake output:"
    sed 's/^/    /' "$probe_log" | head -n 40 | while IFS= read -r line; do log_warn "$line"; done
    rm -rf "$probe_dir"
    return 1
}

main() {
    log_info "Environment:"
    log_info "  REPO_ROOT=$REPO_ROOT"
    log_info "  ITERATIONS=$ITERATIONS"
    log_info "  HE_WARMUP=$HE_WARMUP"
    log_info "  HE_MEASUREMENTS=$HE_MEASUREMENTS"
    log_info "  VARIANTS=$VARIANTS"
    log_info "  OUTPUT_CSV=$OUTPUT_CSV"

    # CHEHAB uses SEAL + C++ toolchain. Load each independently so a missing
    # module name (e.g. cluster-specific cmake/x.y suffix) doesn't skip the rest.
    log_info "Loading required modules..."
    for mod in gcc/9.2.0 cmake ninja python/3.10; do
        load_modules "$mod" || log_warn "module load $mod failed — continuing"
    done

    # Python env: prefer an explicit conda env ($RL_CONDA_ENV, e.g. a Python
    # 3.10+ env needed by RL/pytrs which uses PEP 604 `X | None` annotations).
    # Otherwise fall back to .venv_rl, then system python. Whichever wins,
    # export RL_VENV_BIN so run_all_vs_egraph_rl_benchmarks.py's make_env
    # prepends the matching bin/ to PATH for its subprocesses.
    if [[ -n "$RL_CONDA_ENV" ]]; then
        if setup_conda_env "$RL_CONDA_ENV"; then
            if [[ -n "$CONDA_PREFIX" && -d "$CONDA_PREFIX/bin" ]]; then
                export RL_VENV_BIN="$CONDA_PREFIX/bin"
                log_info "RL_VENV_BIN=$RL_VENV_BIN (from RL_CONDA_ENV=$RL_CONDA_ENV)"
            fi
        else
            log_warn "RL_CONDA_ENV='$RL_CONDA_ENV' activation failed — falling back"
        fi
    fi
    if [[ -z "$RL_VENV_BIN" ]]; then
        if [[ -d "$REPO_ROOT/.venv_rl" ]]; then
            setup_python_env "$REPO_ROOT/.venv_rl" || log_warn "venv activation failed — continuing with system python"
            export RL_VENV_BIN="$REPO_ROOT/.venv_rl/bin"
        else
            log_warn ".venv_rl not found at $REPO_ROOT/.venv_rl — using system python"
        fi
    fi

    # Optionally activate a conda env that has SEAL installed. This is layered
    # on top of the venv activation above; conda activation only changes
    # CONDA_PREFIX/CMAKE-relevant env vars used by the inner cmake build.
    if [[ -n "$CONDA_ENV_FOR_SEAL" ]]; then
        setup_conda_env "$CONDA_ENV_FOR_SEAL" || log_warn "conda env '$CONDA_ENV_FOR_SEAL' activation failed — continuing"
    fi

    # Propagate SEAL discovery hints to subprocess cmake invocations.
    if [[ -n "$SEAL_DIR" ]]; then
        export SEAL_DIR
        log_info "SEAL_DIR=$SEAL_DIR"
    fi
    if [[ -n "$SEAL_CMAKE_PREFIX_PATH" ]]; then
        export CMAKE_PREFIX_PATH="${SEAL_CMAKE_PREFIX_PATH}${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
        log_info "CMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH (from SEAL_CMAKE_PREFIX_PATH)"
    elif [[ -z "$SEAL_DIR" && -n "$CONDA_PREFIX" ]]; then
        # README recipe installs SEAL via -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX,
        # so $CONDA_PREFIX is the conventional fallback.
        export CMAKE_PREFIX_PATH="${CONDA_PREFIX}${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
        log_info "CMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH (auto from CONDA_PREFIX)"
    fi

    # Pre-flight: fail fast if SEAL is unfindable, instead of letting every
    # variant × iteration silently record he_build_failed.
    if ! _seal_findable_check; then
        log_error "SEAL 4.1 not findable by cmake. The inner HE build will fail for every iteration."
        log_error "Set one of SEAL_DIR / SEAL_CMAKE_PREFIX_PATH / CONDA_ENV_FOR_SEAL in"
        log_error "  $SLURM_JOBS_ROOT/configs/run_all_rl_egraph.conf"
        log_error "or activate a conda env that has SEAL installed (see chehab README)."
        return 1
    fi
    log_info "SEAL pre-flight OK."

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
        --compile-timeout-seconds "$COMPILE_TIMEOUT_SECONDS")

    # Only pass --output-csv if explicitly set; otherwise let the Python
    # script pick results/full_comparison_<today>.csv on its own.
    [[ -n "$OUTPUT_CSV" ]] && py_cmd+=(--output-csv "$OUTPUT_CSV")

    # Variants (space-separated string -> argv).
    # shellcheck disable=SC2206
    local variants_arr=($VARIANTS)
    py_cmd+=(--variants "${variants_arr[@]}")

    # Optional JSON path overrides (empty = Python script default).
    [[ -n "$AGENTIC_REAL_EXECUTION_JSON"          ]] && py_cmd+=(--agentic-real-execution-json "$AGENTIC_REAL_EXECUTION_JSON")
    [[ -n "$AGENTIC_WITHOUT_EXECUTION_JSON"       ]] && py_cmd+=(--agentic-without-execution-json "$AGENTIC_WITHOUT_EXECUTION_JSON")
    [[ -n "$AGENTIC_CODEX_REAL_EXECUTION_JSON"    ]] && py_cmd+=(--agentic-codex-real-execution-json "$AGENTIC_CODEX_REAL_EXECUTION_JSON")
    [[ -n "$AGENTIC_CODEX_WITHOUT_EXECUTION_JSON" ]] && py_cmd+=(--agentic-codex-without-execution-json "$AGENTIC_CODEX_WITHOUT_EXECUTION_JSON")
    [[ -n "$AGENTIC_HAIKU_WITHOUT_EXECUTION_JSON" ]] && py_cmd+=(--agentic-haiku-without-execution-json "$AGENTIC_HAIKU_WITHOUT_EXECUTION_JSON")
    [[ -n "$AGENTIC_OPENCODE_REAL_EXECUTION_JSON" ]] && py_cmd+=(--agentic-opencode-real-execution-json "$AGENTIC_OPENCODE_REAL_EXECUTION_JSON")
    [[ -n "$FHE_EVOLVE_V1_JSON"                   ]] && py_cmd+=(--fhe-evolve-v1-json "$FHE_EVOLVE_V1_JSON")
    [[ -n "$FHE_EVOLVE_V2_C3_JSON"                ]] && py_cmd+=(--fhe-evolve-v2-c3-json "$FHE_EVOLVE_V2_C3_JSON")
    [[ -n "$FHE_EVOLVE_V2_C4_JSON"                ]] && py_cmd+=(--fhe-evolve-v2-c4-json "$FHE_EVOLVE_V2_C4_JSON")
    [[ -n "$FHE_EVOLVE_V2_C45_JSON"               ]] && py_cmd+=(--fhe-evolve-v2-c45-json "$FHE_EVOLVE_V2_C45_JSON")
    [[ -n "$FHE_EVOLVE_V2_C5_JSON"                ]] && py_cmd+=(--fhe-evolve-v2-c5-json "$FHE_EVOLVE_V2_C5_JSON")
    [[ -n "$FHE_EVOLVE_V2_C6_JSON"                ]] && py_cmd+=(--fhe-evolve-v2-c6-json "$FHE_EVOLVE_V2_C6_JSON")
    [[ -n "$FHE_EVOLVE_V2_C7_JSON"                ]] && py_cmd+=(--fhe-evolve-v2-c7-json "$FHE_EVOLVE_V2_C7_JSON")
    [[ -n "$GRPO_V1_NOCOD_JSON"                   ]] && py_cmd+=(--grpo-v1-nocod-json "$GRPO_V1_NOCOD_JSON")
    [[ -n "$GRPO_V1_COD_STABLE_JSON"              ]] && py_cmd+=(--grpo-v1-cod-stable-json "$GRPO_V1_COD_STABLE_JSON")
    [[ -n "$GRPO_V2_COD_STRUCTURAL_JSON"          ]] && py_cmd+=(--grpo-v2-cod-structural-json "$GRPO_V2_COD_STRUCTURAL_JSON")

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
        # If OUTPUT_CSV wasn't explicitly set, the Python script wrote to
        # results/full_comparison_<today>.csv. Resolve that for logging.
        local effective_csv="$OUTPUT_CSV"
        if [[ -z "$effective_csv" ]]; then
            effective_csv="$REPO_ROOT/results/full_comparison_$(date +%F).csv"
        fi
        if [[ -f "$effective_csv" ]]; then
            local csv_size
            csv_size=$(du -h "$effective_csv" 2>/dev/null | cut -f1)
            local csv_rows
            csv_rows=$(wc -l < "$effective_csv")
            log_info "CSV: $effective_csv (size=${csv_size:-?}, rows=${csv_rows:-?})"
        else
            log_warn "Expected CSV not found: $effective_csv"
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
