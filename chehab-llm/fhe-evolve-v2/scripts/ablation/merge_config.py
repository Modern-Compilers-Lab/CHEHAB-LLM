#!/usr/bin/env python3
"""Merge an ablation overlay into ``default_config.yaml``.

Usage
-----
    python scripts/ablation/merge_config.py \\
        --base configs/default_config.yaml \\
        --overlay configs/ablations/c3_bare_reflection.yaml \\
        --output /tmp/c3_resolved.yaml

The output is a flat YAML the CLI consumes directly. Designed for use
inside the runner script (``scripts/ablation/run_ablation.sh``) which
materialises one resolved config per ablation cell, then invokes
``fhe-evolve --config <resolved>``.

Merge semantics
---------------
* Recursive deep-merge: nested mappings are walked; non-mapping leaves
  are replaced by the overlay value.
* Lists are **replaced wholesale** (not appended). This matches the
  ablation use case: an overlay that wants to swap the mutation
  ensemble specifies the full new ``models:`` list.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, MutableMapping

import yaml


def deep_merge(base: MutableMapping[str, Any], overlay: Mapping[str, Any]) -> None:
    """In-place deep merge ``overlay`` onto ``base``.

    Mapping values recurse; everything else replaces.
    """
    for key, ov in overlay.items():
        if (
            key in base
            and isinstance(base[key], MutableMapping)
            and isinstance(ov, Mapping)
        ):
            deep_merge(base[key], ov)
        else:
            base[key] = ov


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--overlay", required=True, type=Path)
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Write merged YAML here. Created if missing.",
    )
    args = parser.parse_args()

    if not args.base.exists():
        print(f"base config missing: {args.base}", file=sys.stderr)
        return 1
    if not args.overlay.exists():
        print(f"overlay config missing: {args.overlay}", file=sys.stderr)
        return 1

    with args.base.open("r", encoding="utf-8") as f:
        merged = yaml.safe_load(f) or {}
    with args.overlay.open("r", encoding="utf-8") as f:
        overlay = yaml.safe_load(f) or {}

    deep_merge(merged, overlay)

    # Resolve prompt.template_dir to an absolute path relative to the base
    # config so the resolved YAML is portable (the output lands in a results
    # subdir far from the repo root, breaking any relative path).
    try:
        td = merged.get("prompt", {}).get("template_dir")
        if td and not Path(td).is_absolute():
            merged["prompt"]["template_dir"] = str(
                (args.base.parent / td).resolve()
            )
    except Exception:
        pass

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(merged, f, sort_keys=False, default_flow_style=False)

    print(str(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
