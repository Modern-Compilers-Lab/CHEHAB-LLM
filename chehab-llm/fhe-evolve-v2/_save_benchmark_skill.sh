#!/usr/bin/env bash
# Workaround for the describer's "reference" naming bug.
#
# The describer writes benchmarks/reference/SKILL.md instead of
# benchmarks/<benchmark_name>/SKILL.md because it derives the name
# from Path(initial_program_path).stem and the runner writes to a
# generic ``reference.vec`` file inside each cell dir.
#
# Run this AFTER each c6 (or c7) cell completes to preserve the
# benchmark description under its proper name. Idempotent — re-running
# on the same benchmark just refreshes the named copy from the
# (newly overwritten) reference one.
#
# Usage:
#     ./_save_benchmark_skill.sh <benchmark_name>
#
# Example:
#     ./_save_benchmark_skill.sh matrix_mul_16

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 <benchmark_name>" >&2
    exit 2
fi

BENCH="$1"
SKILLS="/mnt/d/chehab/chehab-llm/fhe-evolve-v2/fhe_memory/skills/benchmarks"
SRC="$SKILLS/reference"
DST="$SKILLS/$BENCH"

if [[ ! -d "$SRC" ]]; then
    echo "ERROR: $SRC does not exist; describer never ran or was moved." >&2
    exit 1
fi

if [[ -d "$DST" ]]; then
    echo "Refreshing existing $DST"
    rm -rf "$DST"
fi

# Copy the whole directory so the SKILL.md and any sidecar files come along.
cp -r "$SRC" "$DST"

# Patch the YAML frontmatter's ``name:`` field so the loader's index uses the
# benchmark-specific name instead of "reference". Also patch the ``benchmarks:``
# tag list — the describer originally writes ``benchmarks: [reference]`` which
# breaks the new family-match filter (a "reference" tag never matches any
# real benchmark family, so the skill would be silently dropped at lookup).
SKILL_FILE="$DST/SKILL.md"
if [[ -f "$SKILL_FILE" ]]; then
    sed -i "s/^name: reference$/name: $BENCH/" "$SKILL_FILE"
    # Use ``|`` as delimiter because $SKILL_FILE contains slashes.
    sed -i "s|^path: .*$|path: $SKILL_FILE|" "$SKILL_FILE"
    # Replace ``- reference`` under the benchmarks: list with the real name.
    sed -i "s/^- reference$/- $BENCH/" "$SKILL_FILE"
    echo "Patched $SKILL_FILE: name=$BENCH benchmarks=[$BENCH]"
fi

# Remove the generic "reference" copy so the next c6 run starts clean.
rm -rf "$SRC"
echo "Removed $SRC (so the next c6 run produces a fresh one)"

echo "Done. Saved benchmark skill at: $DST"
