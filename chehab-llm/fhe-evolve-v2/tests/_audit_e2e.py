"""End-to-end verification with every phase gate turned ON.

Standalone script (not a test module). Run with ``python tests/_audit_e2e.py``.
Exits non-zero on any assertion failure.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def main() -> int:
    # Pre-import everything BEFORE changing dir, so package discovery uses cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    tmp = Path(tempfile.mkdtemp(prefix="phase_audit_"))
    os.chdir(tmp)

    print("== 1. YAML config round-trip (all phases enabled) ==")
    cfg_yaml = tmp / "config.yaml"
    cfg_yaml.write_text(
        """
llm:
  primary_model: "test/model"
  api_base: "https://api.test"
  api_key: "test"
database:
  inspiration_selection_mode: "structural"
  num_islands: 3
adaptive:
  enabled: true
  stagnation_diagnosis_enabled: true
  stagnation_threshold: 25
  break_basin_window: 15
  stagnation_diagnosis_cooldown: 30
""",
        encoding="utf-8",
    )

    from fhe_evolve.config import Config

    cfg = Config.from_yaml(cfg_yaml)
    assert cfg.database.inspiration_selection_mode == "structural"
    assert cfg.adaptive.stagnation_diagnosis_enabled is True
    assert cfg.adaptive.stagnation_threshold == 25
    assert cfg.adaptive.break_basin_window == 15
    print("  OK config fields")

    print("== 2. Engine instantiation (all gates ON) ==")
    from fhe_evolve.adaptive import AdaptiveConfig, AdaptiveController

    ac_cfg = AdaptiveConfig(
        stagnation_diagnosis_enabled=True,
        stagnation_threshold=25,
        break_basin_window=15,
        stagnation_diagnosis_cooldown=30,
    )
    ac = AdaptiveController(ac_cfg, num_islands=3)
    print("  OK AdaptiveController")

    from fhe_evolve.reflection_stagnation import (
        StagnationDiagnosisConfig,
        StagnationDiagnosisEngine,
    )

    class _DiagLLM:
        async def generate_with_context(self, **kw):
            return (
                "DIAGNOSIS: stuck on partial-vec\n"
                "TARGET_OP_SHIFT: +: -100, VecAdd: +3\n"
                "FORBIDDEN_PATTERNS: long + chains\n"
                "SUGGESTED_STRUCTURE: VecAddRot reduction\n"
            )

    sde = StagnationDiagnosisEngine(
        _DiagLLM(), StagnationDiagnosisConfig(enabled=True, timeout=5)
    )
    print("  OK StagnationDiagnosisEngine")

    print("== 3. Phase 2 end-to-end: diagnose_sync with mocked LLM ==")
    diag = sde.diagnose_sync(
        best_metrics={
            "combined_score": 58,
            "raw_weighted_cost": 400,
            "raw_mul_depth": 3,
            "operation_counts": {"+": 356, "Vec": 2, "VecAdd": 1},
        },
        archive_metrics=[
            {"operation_counts": {"+": 350, "Vec": 2}},
            {"operation_counts": {"+": 360, "Vec": 2}},
        ],
        recent_mutations=[
            {
                "iteration": 1,
                "parent_ops": {"+": 350, "Vec": 2},
                "child_ops": {"+": 360, "Vec": 2},
                "moqd_delta": 0.0,
            }
        ],
        score_trajectory=[55, 56, 57.9, 57.94, 57.94],
    )
    assert diag is not None
    assert diag.diagnosis == "stuck on partial-vec"
    assert diag.target_op_shift == {"+": -100, "VecAdd": 3}
    assert "long + chains" in diag.forbidden_patterns
    print(f"  diagnosis = {diag.diagnosis!r}")
    print(f"  target_op_shift = {diag.target_op_shift}")

    ac.begin_break_basin(0, diag.to_dict())
    assert ac.in_break_basin(0)

    import fhe_evolve

    repo_root = Path(fhe_evolve.__file__).parent.parent
    tmpl_dir = str(repo_root / "fhe_evolve" / "prompts" / "veclang")
    from fhe_evolve.config import PromptConfig
    from fhe_evolve.prompt.sampler import PromptSampler

    sampler = PromptSampler(PromptConfig(template_dir=tmpl_dir))
    prompt = sampler.build_break_basin_prompt(
        donor_code="(VecAddRot (Vec A) (Vec B) 1)",
        donor_metrics={"combined_score": 72.0},
        diagnosis=diag.to_dict(),
        stagnation_threshold=25,
    )
    assert "BREAK-BASIN" in prompt["user"]
    assert "hide the current parent" in prompt["user"].lower()
    assert "VecAddRot" in prompt["user"]
    assert "stuck on partial-vec" in prompt["user"]
    assert "+: -100" in prompt["user"]
    print("  OK break_basin prompt carries diagnosis + donor + anti-anchoring")

    print("== 6. Phase 1 invariant: max-min reaches far cluster ==")
    from fhe_evolve.utils.code_utils import max_min_structural_selection

    anchor = {"operation_counts": {"+": 356, "Vec": 2, "VecAdd": 1}}
    cands = [
        ("cousin_A", {"operation_counts": {"+": 360, "Vec": 2, "VecAdd": 1}}),
        ("cousin_B", {"operation_counts": {"+": 350, "Vec": 2, "VecAdd": 1}}),
        ("far", {"operation_counts": {"Vec": 9, "VecAdd": 8}}),
    ]
    picked = max_min_structural_selection(cands, n=2, anchors=[anchor])
    assert picked[0] == "far", f"expected 'far' first, got {picked}"
    print(f"  max-min top-2 = {picked}  (far must be first)")

    print("== 7. Adaptive state roundtrip with Phase 2 fields ==")
    ac.update_state(1, moqd_before=0.0, moqd_after=0.5)
    ac.begin_break_basin(1, {"diagnosis": "bar"})
    # Consume the full window so island 1 transitions into cool-down.
    for _ in range(ac_cfg.break_basin_window):
        ac.consume_break_basin_slot(1)
    state = ac.to_dict()
    ac2 = AdaptiveController(ac_cfg, num_islands=3)
    ac2.load_dict(state)
    # Island 0: window still open (we never consumed it).
    assert ac2.islands[0].active_diagnosis is not None
    assert ac2.islands[0].break_basin_remaining == ac_cfg.break_basin_window
    # Island 1: window fully consumed -> cool-down active, diagnosis cleared.
    assert ac2.islands[1].active_diagnosis is None
    assert ac2.islands[1].break_basin_remaining == 0
    assert ac2.islands[1].diagnosis_cooldown == ac_cfg.stagnation_diagnosis_cooldown
    print("  OK AdaptiveController.to_dict / load_dict preserves Phase 2 fields")

    print()
    print("=" * 58)
    print(" END-TO-END VERIFICATION: PASSED")
    print("=" * 58)
    return 0


if __name__ == "__main__":
    sys.exit(main())
