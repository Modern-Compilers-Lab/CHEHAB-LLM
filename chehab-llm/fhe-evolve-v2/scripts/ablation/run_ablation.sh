#!/usr/bin/env bash
# Ablation runner — invokes fhe-evolve once per (config, benchmark) pair,
# skipping pairs whose results already exist on disk.
#
# Usage (WSL):
#     export OPENROUTER_API_KEY=...
#     bash scripts/ablation/run_ablation.sh \
#         --configs c2 c3 c4 \
#         --benchmarks box_blur_3 lin_reg_3 max_5 \
#         --benchmarks-file /mnt/d/chehab/RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt \
#         --evaluator /mnt/d/chehab/chehab-llm/fhe-evolve-v2/evaluate_veclang.py \
#         --chehab-root /mnt/d/chehab \
#         --results-dir results/phase1
#
# How benchmarks work
# -------------------
# Benchmark expressions live in a single text file (--benchmarks-file).
# Each line is:  <veclang-expression>:<benchmark_name>
#
# For each (cN, benchmark) pair the runner:
#   1. Looks up the expression for <benchmark_name> in that file.
#   2. Writes it to a per-cell .vec file (doubles as the initial program).
#   3. Merges default_config.yaml + configs/ablations/<cN>_*.yaml.
#   4. Skips if $results_dir/<cN>/<benchmark>/metrics.json already exists.
#   5. Invokes python -m fhe_evolve.cli with the required env vars:
#        REFERENCE_EXPRESSION_PATH   = the per-cell .vec file
#        CHEHAB_WORKSPACE_ROOT       = --chehab-root (default: two dirs above repo)
#        CHEHAB_BUILD_DIR            = $CHEHAB_WORKSPACE_ROOT/build
#        VECLANG_INPUT_SLOT_COUNT    = trailing number from benchmark name
#   6. Appends a summary line to $results_dir/_runlog.tsv.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEFAULT_CONFIG="$REPO_ROOT/configs/default_config.yaml"
ABLATIONS_DIR="$REPO_ROOT/configs/ablations"
MERGE_SCRIPT="$REPO_ROOT/scripts/ablation/merge_config.py"

# ---------- arg parsing ------------------------------------------------------

CONFIGS=()
BENCHMARKS=()
BENCHMARKS_FILE=""
EVALUATOR=""
TIMEOUT=""
RESULTS_DIR="$REPO_ROOT/results/ablation"
SKILLS_DIR_OVERRIDE=""
# Root of the CHEHAB repo (needed by the veclang compiler runner).
CHEHAB_ROOT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --configs)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                CONFIGS+=("$1"); shift
            done
            ;;
        --benchmarks)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                BENCHMARKS+=("$1"); shift
            done
            ;;
        --benchmarks-file)   BENCHMARKS_FILE="$2"; shift 2 ;;
        --evaluator)         EVALUATOR="$2"; shift 2 ;;
        --timeout)           TIMEOUT="$2"; shift 2 ;;
        --results-dir)       RESULTS_DIR="$2"; shift 2 ;;
        --skills-dir)        SKILLS_DIR_OVERRIDE="$2"; shift 2 ;;
        --chehab-root)       CHEHAB_ROOT="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,40p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *)
            echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

# ---------- preflight --------------------------------------------------------

if [[ -z "${OPENROUTER_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
    echo "ERROR: set OPENROUTER_API_KEY (or OPENAI_API_KEY) before invoking." >&2
    exit 2
fi
export OPENAI_API_KEY="${OPENAI_API_KEY:-$OPENROUTER_API_KEY}"

[[ ${#CONFIGS[@]}    -gt 0 ]] || { echo "--configs required"; exit 2; }
[[ ${#BENCHMARKS[@]} -gt 0 ]] || { echo "--benchmarks required"; exit 2; }
[[ -n "$BENCHMARKS_FILE"    ]] || { echo "--benchmarks-file required"; exit 2; }
[[ -f "$BENCHMARKS_FILE"    ]] || { echo "benchmarks file not found: $BENCHMARKS_FILE"; exit 2; }
[[ -n "$EVALUATOR"          ]] || { echo "--evaluator required"; exit 2; }
[[ -f "$DEFAULT_CONFIG"     ]] || { echo "default config missing: $DEFAULT_CONFIG"; exit 2; }

# Default CHEHAB_ROOT: three dirs above the repo (repo lives in chehab-llm/fhe-evolve-v2)
if [[ -z "$CHEHAB_ROOT" ]]; then
    CHEHAB_ROOT="$(cd "$REPO_ROOT/../.." && pwd)"
fi
CHEHAB_BUILD_DIR="$CHEHAB_ROOT/build"

# Resolve RESULTS_DIR to absolute now, before any worker subshell cd's.
# A relative path here breaks the per-cell ``> "$out_dir/run.log"`` redirect:
# after the subshell ``cd "$out_dir"`` the same relative string resolves
# to a doubly-nested path that doesn't exist.
mkdir -p "$RESULTS_DIR"
RESULTS_DIR="$(cd "$RESULTS_DIR" && pwd)"
RUNLOG="$RESULTS_DIR/_runlog.tsv"
[[ -f "$RUNLOG" ]] || printf "timestamp\tconfig\tbenchmark\texit_code\twall_seconds\n" > "$RUNLOG"

# ---------- helpers ----------------------------------------------------------

resolve_overlay() {
    local short="$1"
    local match
    match=$(ls "$ABLATIONS_DIR/${short}_"*.yaml 2>/dev/null | head -n1 || true)
    if [[ -z "$match" ]]; then
        echo "ERROR: no overlay matching '${short}_*' in $ABLATIONS_DIR" >&2
        return 1
    fi
    echo "$match"
}

lookup_expression() {
    # Extract the expression for a named benchmark from the .txt file.
    # Lines are:  <expression>:<benchmark_name>
    # Strip \r so the function works with CRLF files (Windows-edited txt).
    local name="$1"
    local expr
    expr=$(tr -d '\r' < "$BENCHMARKS_FILE" | grep -E ":${name}$" | head -n1 | sed 's/:[^:]*$//')
    if [[ -z "$expr" ]]; then
        echo "ERROR: benchmark '$name' not found in $BENCHMARKS_FILE" >&2
        return 1
    fi
    echo "$expr"
}

infer_slot_count() {
    # Return the trailing number from box_blur_3 -> 3; default 1.
    local name="$1"
    if [[ "$name" =~ _([0-9]+)$ ]]; then
        echo "${BASH_REMATCH[1]}"
    else
        echo "1"
    fi
}

# ---------- main loop --------------------------------------------------------

run_one() {
    local cfg_short="$1" bench="$2"
    local overlay_path
    overlay_path=$(resolve_overlay "$cfg_short") || return 1

    local out_dir="$RESULTS_DIR/$cfg_short/$bench"
    mkdir -p "$out_dir"

    # Skip if a previous run completed.
    if [[ -f "$out_dir/metrics.json" ]]; then
        echo "[skip] $cfg_short / $bench (metrics.json exists)"
        return 0
    fi

    # Look up and materialise the reference expression.
    local expr
    expr=$(lookup_expression "$bench") || return 1
    local vec_file="$out_dir/reference.vec"
    printf '%s\n' "$expr" > "$vec_file"

    # Build the resolved config for this run.
    local resolved_yaml="$out_dir/resolved_config.yaml"
    python "$MERGE_SCRIPT" \
        --base "$DEFAULT_CONFIG" \
        --overlay "$overlay_path" \
        --output "$resolved_yaml" >/dev/null

    # Optional skill_memory.skills_dir override for cross-run accumulation.
    if [[ -n "$SKILLS_DIR_OVERRIDE" ]]; then
        python - <<PY
import yaml
p = "$resolved_yaml"
with open(p) as f: d = yaml.safe_load(f)
d.setdefault("skill_memory", {})["skills_dir"] = "$SKILLS_DIR_OVERRIDE"
with open(p, "w") as f: yaml.safe_dump(d, f, sort_keys=False, default_flow_style=False)
PY
    fi

    local slot_count
    slot_count=$(infer_slot_count "$bench")

    local cmd_prefix=()
    [[ -n "$TIMEOUT" ]] && cmd_prefix+=(timeout --kill-after=10s "$TIMEOUT")
    local timeout_label="-" ; [[ -n "$TIMEOUT" ]] && timeout_label="$TIMEOUT"

    echo "[run]  $cfg_short / $bench  (slot_count=$slot_count  timeout=$timeout_label  cfg=$overlay_path)"

    local t0; t0=$(date +%s)
    local rc=0
    (
        export REFERENCE_EXPRESSION_PATH="$vec_file"
        export CHEHAB_WORKSPACE_ROOT="$CHEHAB_ROOT"
        export CHEHAB_BUILD_DIR="$CHEHAB_BUILD_DIR"
        export VECLANG_INPUT_SLOT_COUNT="$slot_count"
        cd "$out_dir"
        "${cmd_prefix[@]}" python -m fhe_evolve.cli \
            "$vec_file" "$EVALUATOR" \
            --config "$resolved_yaml" \
            --output "$out_dir" \
            > "$out_dir/run.log" 2>&1
    ) || rc=$?
    local t1; t1=$(date +%s)
    local elapsed=$((t1 - t0))

    printf "%s\t%s\t%s\t%d\t%d\n" \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "$cfg_short" "$bench" "$rc" "$elapsed" \
        >> "$RUNLOG"

    if [[ "$rc" -ne 0 ]]; then
        echo "[FAIL] $cfg_short / $bench  rc=$rc  see $out_dir/run.log"
    else
        echo "[done] $cfg_short / $bench  ${elapsed}s"
    fi
}

for cfg in "${CONFIGS[@]}"; do
    for bench in "${BENCHMARKS[@]}"; do
        run_one "$cfg" "$bench"
    done
done

echo
echo "Run log: $RUNLOG"
echo "Failures: $(awk -F'\t' 'NR>1 && $4!=0' "$RUNLOG" | wc -l)"
