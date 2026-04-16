#!/usr/bin/env bash
# Copy fhe_io_example.txt files into the Linux build tree since the
# CMakeLists hardcodes build/ as the copy destination.
set -euo pipefail
root=/mnt/d/chehab
copied=0
for src in "$root"/benchmarks/*/fhe_io_example.txt; do
  [ -f "$src" ] || continue
  name=$(basename "$(dirname "$src")")
  dest_dir="$root/build-linux/benchmarks/$name"
  if [ -d "$dest_dir" ]; then
    cp "$src" "$dest_dir/"
    copied=$((copied + 1))
    echo "  $name"
  fi
done
echo "copied $copied files"
