#!/usr/bin/env bash
# Ablation runner — invokes fhe-evolve once per (config, benchmark)
# pair, skipping pairs whose results already exist on disk.
#
# Usage (WSL):
#     export OPENROUTER_API_KEY=...
#     bash scripts/ablation/run_ablation.sh \
#         --configs c2 c3 c4 \
#         --benchmarks box_blur_3 lin_reg_3 max_5 \
#         --benchmarks-dir /path/to/CHEHAB/benchmarks/veclang \
#         --evaluator evaluate_veclang.py \
#         --iterations 200 \
#         --results-dir results/phase1
#
# What this does
# --------------
# For each (cN, benchmark) pair:
#   1. Merge default_config.yaml + configs/ablations/<cN>_*.yaml into
#      a temporary resolved YAML inside ``$results_dir/<cN>/<benchmark>/``.
#   2. Skip if ``$results_dir/<cN>/<benchmark>/metrics.json`` exists
#      (idempotent re-runs).
#   3. Invoke ``python -m fhe_evolve.cli`` with the resolved config,
#      writing logs / trace / checkpoints into the per-cell output dir.
#   4. Append a summary line (config, benchmark, exit_code, wall_time)
#      to ``$results_dir/_runlog.tsv`` so failed cells are easy to find.
#
# Skill-memory cross-run accumulation
# -----------------------------------
# c6 and c7 read ``skill_memory.skills_dir`` from the resolved config.
# To accumulate skills *across* benchmarks in a family, point all runs
# in that family at the same ``skills_dir`` by setting it explicitly
# in the overlay (or via --skills-dir-override flag below).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEFAULT_CONFIG="$REPO_ROOT/configs/default_config.yaml"
ABLATIONS_DIR="$REPO_ROOT/configs/ablations"
MERGE_SCRIPT="$REPO_ROOT/scripts/ablation/merge_config.py"

# ---------- arg parsing ------------------------------------------------------

CONFIGS=()
BENCHMARKS=()
BENCHMARKS_DIR=""
EVALUATOR=""
# Iteration count is normally driven by the resolved config's
# ``max_iterations`` (default 200). Pass ``--iterations N`` to override
# at the CLI; leave unset to use the config value (the v1 pattern).
ITERATIONS=""
# Wall-clock cap applied by wrapping the python invocation in GNU
# ``timeout`` (e.g. ``--timeout 30m``). Empty disables the wrapper.
TIMEOUT=""
RESULTS_DIR="$REPO_ROOT/results/ablation"
SKILLS_DIR_OVERRIDE=""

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
        --benchmarks-dir)  BENCHMARKS_DIR="$2"; shift 2 ;;
        --evaluator)       EVALUATOR="$2"; shift 2 ;;
        --iterations)      ITERATIONS="$2"; shift 2 ;;
        --timeout)         TIMEOUT="$2"; shift 2 ;;
        --results-dir)     RESULTS_DIR="$2"; shift 2 ;;
        --skills-dir)      SKILLS_DIR_OVERRIDE="$2"; shift 2 ;;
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
# fhe-evolve reads OPENAI_API_KEY by default; export from OpenRouter key
# if the user only set the OpenRouter one.
export OPENAI_API_KEY="${OPENAI_API_KEY:-$OPENROUTER_API_KEY}"

[[ ${#CONFIGS[@]}    -gt 0 ]] || { echo "--configs required"; exit 2; }
[[ ${#BENCHMARKS[@]} -gt 0 ]] || { echo "--benchmarks required"; exit 2; }
[[ -n "$BENCHMARKS_DIR"     ]] || { echo "--benchmarks-dir required"; exit 2; }
[[ -n "$EVALUATOR"          ]] || { echo "--evaluator required"; exit 2; }
[[ -f "$DEFAULT_CONFIG"     ]] || { echo "default config missing: $DEFAULT_CONFIG"; exit 2; }

mkdir -p "$RESULTS_DIR"
RUNLOG="$RESULTS_DIR/_runlog.tsv"
[[ -f "$RUNLOG" ]] || echo -e "timestamp\tconfig\tbenchmark\texit_code\twall_seconds" > "$RUNLOG"

# ---------- main loop --------------------------------------------------------

resolve_overlay() {
    # Map "c3" -> "c3_bare_reflection.yaml" by glob.
    local short="$1"
    local match
    match=$(ls "$ABLATIONS_DIR/${short}_"*.yaml 2>/dev/null | head -n1 || true)
    if [[ -z "$match" ]]; then
        echo "ERROR: no overlay matching '${short}_*' in $ABLATIONS_DIR" >&2
        return 1
    fi
    echo "$match"
}

resolve_benchmark() {
    # Find the .vec file for a benchmark name. Tolerates either a flat
    # ``<dir>/<name>.vec`` or a per-benchmark subdir
    # ``<dir>/<name>/<name>.vec``.
    local name="$1"
    if [[ -f "$BENCHMARKS_DIR/${name}.vec" ]]; then
        echo "$BENCHMARKS_DIR/${name}.vec"
    elif [[ -f "$BENCHMARKS_DIR/${name}/${name}.vec" ]]; then
        echo "$BENCHMARKS_DIR/${name}/${name}.vec"
    else
        echo "ERROR: benchmark .vec not found for '$name' under $BENCHMARKS_DIR" >&2
        return 1
    fi
}

run_one() {
    local cfg_short="$1" bench="$2"
    local overlay_path bench_path
    overlay_path=$(resolve_overlay "$cfg_short") || return 1
    bench_path=$(resolve_benchmark "$bench")     || return 1

    local out_dir="$RESULTS_DIR/$cfg_short/$bench"
    mkdir -p "$out_dir"

    # Skip if a previous run completed.
    if [[ -f "$out_dir/metrics.json" ]]; then
        echo "[skip] $cfg_short / $bench (metrics.json exists)"
        return 0
    fi

    # Build the resolved config for this run.
    local resolved_yaml="$out_dir/resolved_config.yaml"
    python "$MERGE_SCRIPT" \
        --base "$DEFAULT_CONFIG" \
        --overlay "$overlay_path" \
        --output "$resolved_yaml" >/dev/null

    # Optional skill_memory.skills_dir override (e.g. for cross-run
    # accumulation in Phase 3). Patches the resolved YAML in place.
    if [[ -n "$SKILLS_DIR_OVERRIDE" ]]; then
        python - <<PY
import yaml, sys
p = "$resolved_yaml"
with open(p) as f: d = yaml.safe_load(f)
d.setdefault("skill_memory", {})["skills_dir"] = "$SKILLS_DIR_OVERRIDE"
with open(p, "w") as f: yaml.safe_dump(d, f, sort_keys=False, default_flow_style=False)
PY
    fi

    # Iteration count: prefer the config's ``max_iterations`` unless the
    # caller passed ``--iterations`` explicitly. Wall-clock cap: wrap
    # the python call in GNU ``timeout`` when ``--timeout`` was passed
    # (the v1 pattern — config drives iterations, shell drives wall
    # time).
    local cli_iter_args=()
    [[ -n "$ITERATIONS" ]] && cli_iter_args+=(--iterations "$ITERATIONS")
    local cmd_prefix=()
    [[ -n "$TIMEOUT" ]] && cmd_prefix+=(timeout --kill-after=10s "$TIMEOUT")

    local iter_label="config" ; [[ -n "$ITERATIONS" ]] && iter_label="$ITERATIONS"
    local timeout_label="-"   ; [[ -n "$TIMEOUT"    ]] && timeout_label="$TIMEOUT"
    echo "[run]  $cfg_short / $bench  (iters=$iter_label  timeout=$timeout_label  cfg=$overlay_path)"

    local t0; t0=$(date +%s)
    local rc=0
    (
        cd "$out_dir"
        "${cmd_prefix[@]}" python -m fhe_evolve.cli \
            "$bench_path" "$EVALUATOR" \
            --config "$resolved_yaml" \
            --output "$out_dir" \
            "${cli_iter_args[@]}" \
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
