#!/usr/bin/env python3
"""Generate RL/fhe_rl/datasets/new_benchmarks_agentic.txt in expression:name format.

Each output line is:
    <veclang_expression>:<benchmark_name>

This is the format consumed by scripts/run_agentic_fhe_benchmarks.py.

Expressions are generated from the five new benchmark families defined in
chehab-llm/agent/new_benchmarks_gen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow importing from chehab-llm/agent/ without installing as a package.
_AGENT_DIR = Path(__file__).resolve().parent.parent / "chehab-llm" / "agent"
sys.path.insert(0, str(_AGENT_DIR))

from new_benchmarks_gen import (  # noqa: E402
    covariance_expr,
    conv_expr,
    variance_expr,
    fc_relu_expr,
    harris_expr,
)

OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "RL" / "fhe_rl" / "datasets" / "new_benchmarks_agentic.txt"
)


def main() -> None:
    lines: list[str] = []

    # Benchmark 1: covariance_numerator
    for n in (4, 8, 16, 32, 64):
        expr = covariance_expr(n)
        name = f"covariance_numerator_n{n}"
        lines.append(f"{expr}:{name}")

    # Benchmark 2: single_conv_layer
    for side in (4, 8, 16):
        expr = conv_expr(side, c_in=2)
        name = f"single_conv_layer_{side}x{side}"
        lines.append(f"{expr}:{name}")

    # Benchmark 3: variance_numerator
    for n in (4, 8, 16, 32, 64):
        expr = variance_expr(n)
        name = f"variance_numerator_n{n}"
        lines.append(f"{expr}:{name}")

    # Benchmark 4: fc_layer_with_poly_relu
    for d in (4, 8, 16, 32):
        expr = fc_relu_expr(d, M=d)
        name = f"fc_poly_relu_d{d}"
        lines.append(f"{expr}:{name}")

    # Benchmark 5: harris_response_map
    for side in (4, 8):
        expr = harris_expr(side)
        name = f"harris_response_{side}x{side}"
        lines.append(f"{expr}:{name}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} benchmarks to {OUTPUT}")
    for line in lines:
        name = line.rsplit(":", 1)[-1]
        expr_len = len(line) - len(name) - 1
        print(f"  {name}  ({expr_len} chars)")


if __name__ == "__main__":
    main()
