#!/bin/bash
#
# Dedicated prepare wrapper for egraphs_benchmarks_sft_nocod.
#

set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SCRIPT="$SCRIPT_DIR/egraphs_benchmarks_sft.sh"

if [[ ! -f "$BASE_SCRIPT" ]]; then
    echo "ERROR: Base SFT script not found: $BASE_SCRIPT"
    exit 1
fi

export RUN_PREPARE=1
export RUN_TRAIN=0

exec bash "$BASE_SCRIPT"
