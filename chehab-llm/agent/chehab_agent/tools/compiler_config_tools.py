"""Proposers for the full benchmark-level compiler config space.

Covers all seven knobs exposed by ``./<benchmark> <vectorize_code> <slot_count>
<optimization_method> <window> <call_quantifier> <cse> <const_folding>``.
Strategies:
  - ``stage_a``: coarse 2x2 over (optimization_method, vectorize_code).
  - ``stage_b``: around a seed winner, toggle ``cse``/``const_folding``/
    ``call_quantifier`` and sweep ``window``.
  - ``ofat``: one-factor-at-a-time from a baseline; cheap but misses interactions.
  - ``full``: Cartesian product — use only for small search spaces.
"""

from __future__ import annotations

from itertools import product
from typing import Iterable, Literal

from chehab_agent.models import CompilerConfig

Strategy = Literal["stage_a", "stage_b", "ofat", "full"]

_DEFAULT_WINDOWS: tuple[int, ...] = (0, 4, 8)


def _dedupe(configs: Iterable[CompilerConfig]) -> list[CompilerConfig]:
    seen: set[tuple] = set()
    ordered: list[CompilerConfig] = []
    for cfg in configs:
        key = tuple(cfg.model_dump().items())
        if key in seen:
            continue
        seen.add(key)
        ordered.append(cfg)
    return ordered


def propose_stage_a_compiler(slot_count: int) -> list[CompilerConfig]:
    """Coarse starting grid: (optimization_method, vectorize_code)."""
    configs: list[CompilerConfig] = []
    for method, vectorize in product((0, 1), (True, False)):
        configs.append(
            CompilerConfig(
                slot_count=slot_count,
                optimization_method=method,
                vectorize_code=vectorize,
            )
        )
    return configs


def propose_stage_b_compiler(
    seed: CompilerConfig,
    *,
    windows: tuple[int, ...] = _DEFAULT_WINDOWS,
    toggle_cse: bool = True,
    toggle_const_folding: bool = True,
    toggle_call_quantifier: bool = True,
) -> list[CompilerConfig]:
    """Neighborhood sweep around one seed config."""
    configs: list[CompilerConfig] = []
    for w, cse, cf, cq in product(
        windows,
        (True, False) if toggle_cse else (seed.cse,),
        (True, False) if toggle_const_folding else (seed.const_folding,),
        (True, False) if toggle_call_quantifier else (seed.call_quantifier,),
    ):
        configs.append(
            seed.model_copy(
                update={"window": w, "cse": cse, "const_folding": cf, "call_quantifier": cq}
            )
        )
    return _dedupe(configs)


def propose_ofat(baseline: CompilerConfig) -> list[CompilerConfig]:
    """Baseline + one-toggle variants. Minimal runs, no interaction coverage."""
    variants: list[CompilerConfig] = [baseline]
    for method in (0, 1):
        if method != baseline.optimization_method:
            variants.append(baseline.model_copy(update={"optimization_method": method}))
    variants.append(baseline.model_copy(update={"vectorize_code": not baseline.vectorize_code}))
    variants.append(baseline.model_copy(update={"cse": not baseline.cse}))
    variants.append(baseline.model_copy(update={"const_folding": not baseline.const_folding}))
    variants.append(baseline.model_copy(update={"call_quantifier": not baseline.call_quantifier}))
    for w in _DEFAULT_WINDOWS:
        if w != baseline.window:
            variants.append(baseline.model_copy(update={"window": w}))
    return _dedupe(variants)


def propose_full_grid(
    slot_count: int,
    *,
    windows: tuple[int, ...] = _DEFAULT_WINDOWS,
) -> list[CompilerConfig]:
    """Cartesian product. Use with care — 2×2×|windows|×2×2×2 configs."""
    configs: list[CompilerConfig] = []
    for vc, method, w, cq, cse, cf in product(
        (True, False),
        (0, 1),
        windows,
        (True, False),
        (True, False),
        (True, False),
    ):
        configs.append(
            CompilerConfig(
                vectorize_code=vc,
                slot_count=slot_count,
                optimization_method=method,
                window=w,
                call_quantifier=cq,
                cse=cse,
                const_folding=cf,
            )
        )
    return _dedupe(configs)


def propose_configs_for(
    *,
    strategy: Strategy,
    slot_count: int,
    baseline: CompilerConfig | None = None,
    stage_a_winner: CompilerConfig | None = None,
    windows: tuple[int, ...] = _DEFAULT_WINDOWS,
) -> list[CompilerConfig]:
    """Dispatch on strategy; ``baseline``/``stage_a_winner`` required for some."""
    if strategy == "stage_a":
        return propose_stage_a_compiler(slot_count)
    if strategy == "stage_b":
        if stage_a_winner is None:
            raise ValueError("stage_b strategy requires stage_a_winner")
        return propose_stage_b_compiler(stage_a_winner, windows=windows)
    if strategy == "ofat":
        base = baseline or CompilerConfig(slot_count=slot_count)
        return propose_ofat(base)
    if strategy == "full":
        return propose_full_grid(slot_count, windows=windows)
    raise ValueError(f"Unknown strategy: {strategy}")
