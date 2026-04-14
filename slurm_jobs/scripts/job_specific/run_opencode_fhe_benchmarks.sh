#!/bin/bash
#
# Job-specific script for run_opencode_fhe_benchmarks.
# Runs scripts/run_opencode_fhe_benchmarks.py, driving the `opencode` CLI
# over the full VecLang benchmark list and writing lite-1.0 JSON results.
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../common" && pwd)"
SLURM_JOBS_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SLURM_JOBS_ROOT/.." && pwd)}"

source "$SCRIPT_DIR/logging.sh"
source "$SCRIPT_DIR/env_setup.sh"
source "$SCRIPT_DIR/cleanup.sh"

JOB_NAME="run_opencode_fhe_benchmarks"
LOG_BASE_DIR="${LOG_BASE_DIR:-$SLURM_JOBS_ROOT/logs}"

# --- Defaults (overridable via configs/run_opencode_fhe_benchmarks.conf) -----
: ${OPENCODE_BIN:="opencode"}
: ${MODEL:=""}
: ${AGENT:=""}
: ${BENCHMARKS_FILE:="$REPO_ROOT/RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt"}
: ${PROMPT_TEMPLATE:="$REPO_ROOT/scripts/opencode_fhe_optimizer_tools_only_prompt.txt"}
# Slug-ify MODEL ("openrouter/qwen/qwen3-coder:free" -> "openrouter_qwen_qwen3-coder_free")
# so runs with different models don't clobber each other.
_model_slug=""
if [[ -n "$MODEL" ]]; then
    _model_slug=$(echo "$MODEL" | sed -e 's#[/:]\+#_#g' -e 's#[^A-Za-z0-9._-]#_#g')
fi
_output_suffix=""
[[ -n "$_model_slug" ]] && _output_suffix="__${_model_slug}"
: ${OUTPUT_JSON:="$REPO_ROOT/results/opencode_fhe_optimizer_tools_only_results${_output_suffix}.json"}
: ${RAW_DIR:="$REPO_ROOT/results/opencode_fhe_optimizer_tools_only_raw${_output_suffix}"}
: ${WORKDIR:="$REPO_ROOT"}
: ${TIMEOUT_SECONDS:=1800}
: ${RETRIES:=2}
: ${RETRY_BACKOFF_SECONDS:=3}
: ${SLEEP_SECONDS:=0}
: ${SKIP_EXISTING:=1}
: ${STOP_ON_ERROR:=0}
: ${DRY_RUN:=0}
: ${START_LINE:=""}
: ${MAX_BENCHMARKS:=""}
: ${ONLY_BENCHMARK:=""}
: ${NAME_REGEX:=""}
: ${ALLOW_DUPLICATE_BENCHMARKS:=0}
: ${SCHEMA_VERSION:="lite-1.0"}
: ${REPARSE_ONLY:=0}
: ${EXTRA_ARGS:=""}
: ${PYTHON_VENV:=""}
: ${THINK_CHAR_CAP:=""}  # optional override for {think_char_cap} placeholder

# SEAL discovery: opencode's tools-only agent may invoke cmake to build the
# generated HE binary as part of the optimization loop. find_package(SEAL 4.1)
# needs SEAL_DIR or CMAKE_PREFIX_PATH. Set ONE of:
#   SEAL_DIR              -> dir containing SEALConfig.cmake
#   SEAL_CMAKE_PREFIX_PATH-> install prefix of SEAL (added to CMAKE_PREFIX_PATH)
#   CONDA_ENV_FOR_SEAL    -> conda env name to activate
# Falls back to $CONDA_PREFIX (if active) when none are set.
: ${SEAL_DIR:=""}
: ${SEAL_CMAKE_PREFIX_PATH:=""}
: ${CONDA_ENV_FOR_SEAL:=""}

setup_job_logging "$JOB_NAME" "$LOG_BASE_DIR"
log_job_header "$JOB_NAME"
setup_cleanup_trap

# Probe whether cmake can resolve find_package(SEAL 4.1). Soft check for
# opencode (the agent may not always build), so this only warns.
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
    if cmake -S "$probe_dir" -B "$probe_dir/build" >"$probe_dir/cmake.log" 2>&1; then
        rm -rf "$probe_dir"
        return 0
    fi
    rm -rf "$probe_dir"
    return 1
}

main() {
    log_info "Environment:"
    log_info "  REPO_ROOT=$REPO_ROOT"
    log_info "  OPENCODE_BIN=$OPENCODE_BIN"
    log_info "  MODEL=${MODEL:-<default>}"
    log_info "  AGENT=${AGENT:-<default>}"
    log_info "  OUTPUT_JSON=$OUTPUT_JSON"
    log_info "  RAW_DIR=$RAW_DIR"
    log_info "  WORKDIR=$WORKDIR"

    # Toolchain modules. Load each independently so a missing module name
    # (cluster-specific suffix) doesn't skip the rest.
    log_info "Loading required modules..."
    for mod in gcc/9.2.0 cmake ninja python/3.10; do
        load_modules "$mod" || log_warn "module load $mod failed — continuing"
    done

    # Python env.
    if [[ -n "$PYTHON_VENV" && -d "$PYTHON_VENV" ]]; then
        setup_python_env "$PYTHON_VENV" || log_warn "venv activation failed — continuing"
    elif [[ -d "$REPO_ROOT/.venv_rl" ]]; then
        setup_python_env "$REPO_ROOT/.venv_rl" || log_warn "default venv activation failed — continuing"
    fi

    # Optional conda env for SEAL.
    if [[ -n "$CONDA_ENV_FOR_SEAL" ]]; then
        setup_conda_env "$CONDA_ENV_FOR_SEAL" || log_warn "conda env '$CONDA_ENV_FOR_SEAL' activation failed — continuing"
    fi

    # Point the tools-only skill's veclang_runner at the built CHEHAB tree.
    # Defaults to the same $REPO_ROOT (which contains benchmarks/veclang_runtime
    # and build/) unless the operator overrode it via the conf.
    : ${CHEHAB_WORKSPACE_ROOT:="$REPO_ROOT"}
    export CHEHAB_WORKSPACE_ROOT
    log_info "CHEHAB_WORKSPACE_ROOT=$CHEHAB_WORKSPACE_ROOT"

    # Propagate SEAL discovery hints to subprocesses (opencode shells these out to cmake).
    if [[ -n "$SEAL_DIR" ]]; then
        export SEAL_DIR
        log_info "SEAL_DIR=$SEAL_DIR"
    fi
    if [[ -n "$SEAL_CMAKE_PREFIX_PATH" ]]; then
        export CMAKE_PREFIX_PATH="${SEAL_CMAKE_PREFIX_PATH}${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
        log_info "CMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH (from SEAL_CMAKE_PREFIX_PATH)"
    elif [[ -z "$SEAL_DIR" && -n "$CONDA_PREFIX" ]]; then
        export CMAKE_PREFIX_PATH="${CONDA_PREFIX}${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
        log_info "CMAKE_PREFIX_PATH=$CMAKE_PREFIX_PATH (auto from CONDA_PREFIX)"
    fi

    # Hard pre-flight: real execution requires veclang_runner → cmake → SEAL.
    # If SEAL can't be resolved, every run will die at he_configure and emit
    # empty JSON. Fail fast instead of burning hours on 71 broken runs.
    if _seal_findable_check; then
        log_info "SEAL pre-flight OK."
    else
        log_error "SEAL 4.1 not findable by cmake — veclang_runner builds will fail."
        log_error "Set ONE of these in $CONFIG_FILE (or your environment):"
        log_error "  SEAL_DIR=/path/to/lib/cmake/SEAL-4.1"
        log_error "  SEAL_CMAKE_PREFIX_PATH=/path/to/install/prefix"
        log_error "  CONDA_ENV_FOR_SEAL=egraphs_benchmarks   # or your SEAL conda env"
        return 1
    fi

    # Verify opencode CLI is reachable (skip if reparse-only).
    if [[ "$REPARSE_ONLY" != "1" ]]; then
        if ! command -v "$OPENCODE_BIN" &>/dev/null; then
            log_error "OpenCode CLI not found on PATH: $OPENCODE_BIN"
            log_error "Install it first (e.g. npm i -g opencode-ai) or set OPENCODE_BIN."
            return 1
        fi
        log_info "OpenCode CLI: $(command -v "$OPENCODE_BIN")"
        log_info "OpenCode version: $("$OPENCODE_BIN" --version 2>&1 | head -1 || echo '<unknown>')"

        # Strict auth check — fail fast rather than burning through 71 empty runs.
        # The selected model slug drives which key is required.
        local _need_key=""
        case "$MODEL" in
            openrouter/*)  _need_key="OPENROUTER_API_KEY" ;;
            anthropic/*)   _need_key="ANTHROPIC_API_KEY"  ;;
            openai/*)      _need_key="OPENAI_API_KEY"     ;;
            "")            _need_key="OPENROUTER_API_KEY" ;;  # default in opencode.json is openrouter
            *)             _need_key=""                   ;;  # unknown provider — let opencode decide
        esac
        if [[ -n "$_need_key" ]]; then
            if [[ -z "${!_need_key:-}" ]]; then
                log_error "Required env var $_need_key is NOT set in the job environment."
                log_error "Export it in your login shell (so sbatch --export=ALL can pick it up)"
                log_error "or add it to ~/.bashrc on the cluster."
                log_error "Abort rather than submit 71 failing API calls."
                return 1
            fi
            # Indirect expansion: ${!_need_key} reads the VALUE of the var named in _need_key.
            local _key_value="${!_need_key}"
            log_info "$_need_key: <set, ${#_key_value} chars>"
            # Real OpenRouter keys start with "sk-or-v1-" and are ~70+ chars.
            # Anything under 40 is almost certainly truncated.
            if [[ "$_need_key" == "OPENROUTER_API_KEY" && ${#_key_value} -lt 40 ]]; then
                log_error "$_need_key looks truncated (${#_key_value} chars; OpenRouter keys are ~70+)."
                log_error "Check your export didn't paste just a prefix."
                return 1
            fi
        fi

        # Verify opencode.json exists at the workdir (required for --agent resolution).
        if [[ -n "$AGENT" ]]; then
            if [[ ! -f "$WORKDIR/opencode.json" ]]; then
                log_error "AGENT=$AGENT requested but no opencode.json at $WORKDIR"
                log_error "opencode --dir resolves agents relative to this directory."
                return 1
            fi
            log_info "opencode.json: $WORKDIR/opencode.json"
        fi
    fi

    verify_file "$REPO_ROOT/scripts/run_opencode_fhe_benchmarks.py" "opencode runner" || return 1
    verify_file "$BENCHMARKS_FILE" "benchmarks file" || return 1
    verify_file "$PROMPT_TEMPLATE" "prompt template" || return 1

    mkdir -p "$(dirname "$OUTPUT_JSON")" "$RAW_DIR"

    # Build Python CLI args.
    local py_cmd=(python3 "$REPO_ROOT/scripts/run_opencode_fhe_benchmarks.py"
        --benchmarks-file "$BENCHMARKS_FILE"
        --prompt-template "$PROMPT_TEMPLATE"
        --output-json "$OUTPUT_JSON"
        --raw-dir "$RAW_DIR"
        --workdir "$WORKDIR"
        --opencode-bin "$OPENCODE_BIN"
        --timeout-seconds "$TIMEOUT_SECONDS"
        --retries "$RETRIES"
        --retry-backoff-seconds "$RETRY_BACKOFF_SECONDS"
        --sleep-seconds "$SLEEP_SECONDS"
        --schema-version "$SCHEMA_VERSION")

    [[ -n "$MODEL"         ]] && py_cmd+=(--model "$MODEL")
    [[ -n "$AGENT"         ]] && py_cmd+=(--agent "$AGENT")
    [[ -n "$START_LINE"    ]] && py_cmd+=(--start-line "$START_LINE")
    [[ -n "$MAX_BENCHMARKS" ]] && py_cmd+=(--max-benchmarks "$MAX_BENCHMARKS")
    [[ -n "$NAME_REGEX"    ]] && py_cmd+=(--name-regex "$NAME_REGEX")
    [[ -n "$THINK_CHAR_CAP" ]] && py_cmd+=(--think-char-cap "$THINK_CHAR_CAP")

    if [[ -n "$ONLY_BENCHMARK" ]]; then
        # shellcheck disable=SC2206
        local only_arr=($ONLY_BENCHMARK)
        for b in "${only_arr[@]}"; do
            py_cmd+=(--only-benchmark "$b")
        done
    fi

    if [[ -n "$EXTRA_ARGS" ]]; then
        # shellcheck disable=SC2206
        local extra_arr=($EXTRA_ARGS)
        for a in "${extra_arr[@]}"; do
            py_cmd+=(--extra-arg "$a")
        done
    fi

    [[ "$SKIP_EXISTING"              == "1" ]] && py_cmd+=(--skip-existing)
    [[ "$STOP_ON_ERROR"              == "1" ]] && py_cmd+=(--stop-on-error)
    [[ "$DRY_RUN"                    == "1" ]] && py_cmd+=(--dry-run)
    [[ "$ALLOW_DUPLICATE_BENCHMARKS" == "1" ]] && py_cmd+=(--allow-duplicate-benchmarks)
    [[ "$REPARSE_ONLY"               == "1" ]] && py_cmd+=(--reparse-only)

    log_separator "="
    log_info "Launching opencode runner:"
    log_info "  ${py_cmd[*]}"
    log_separator "="

    if log_duration "run_opencode_fhe_benchmarks" "${py_cmd[@]}"; then
        log_info "Runner completed successfully"
        if [[ -f "$OUTPUT_JSON" ]]; then
            local json_size
            json_size=$(du -h "$OUTPUT_JSON" 2>/dev/null | cut -f1)
            log_info "Output JSON: $OUTPUT_JSON (size=${json_size:-?})"
        else
            log_warn "Expected output JSON not found: $OUTPUT_JSON"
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
