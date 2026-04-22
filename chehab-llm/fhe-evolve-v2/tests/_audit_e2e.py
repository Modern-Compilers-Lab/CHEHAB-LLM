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
memory:
  enabled: true
  extraction_enabled: true
  kb_path: "kb"
  match_top_k: 2
  match_threshold: 0.4
  extraction_min_score: 80.0
fitness_reflection:
  enabled: true
  interval: 25
  min_programs: 4
  apply_mid_run: false
""",
        encoding="utf-8",
    )
    (tmp / "kb" / "patterns").mkdir(parents=True)
    (tmp / "kb" / "patterns" / "sample.md").write_text(
        "---\n"
        "pattern_name: sample\n"
        "description: a sample\n"
        "detection:\n"
        "  keywords: ['+']\n"
        "---\n\n"
        "## Optimal structure template\n\n"
        "```veclang\n"
        "(+ a b)\n"
        "```\n",
        encoding="utf-8",
    )

    from fhe_evolve.config import Config

    cfg = Config.from_yaml(cfg_yaml)
    assert cfg.database.inspiration_selection_mode == "structural"
    assert cfg.adaptive.stagnation_diagnosis_enabled is True
    assert cfg.adaptive.stagnation_threshold == 25
    assert cfg.adaptive.break_basin_window == 15
    assert cfg.memory.enabled is True
    assert cfg.memory.extraction_enabled is True
    assert Path(cfg.memory.kb_path).is_absolute()
    assert cfg.memory.kb_path.endswith("kb")
    assert cfg.fitness_reflection.enabled is True
    assert cfg.fitness_reflection.interval == 25
    assert cfg.fitness_reflection.apply_mid_run is False
    print("  OK config fields + kb_path resolution")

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

    from fhe_evolve.memory import (
        PatternExtractor,
        PatternExtractorConfig,
        PatternKB,
        PatternMatcher,
    )

    kb = PatternKB(Path(cfg.memory.kb_path))
    assert len(kb) == 1
    matcher = PatternMatcher(kb)
    print("  OK PatternKB / PatternMatcher")

    from fhe_evolve.fitness_reflection import (
        FitnessReflectionConfig,
        FitnessReflectionEngine,
        FitnessWeights,
    )

    fre = FitnessReflectionEngine(
        _DiagLLM(),
        FitnessReflectionConfig(enabled=True, interval=25, min_programs=4),
        initial_weights=FitnessWeights(),
    )
    print("  OK FitnessReflectionEngine")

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
                "delta_score": -0.5,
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

    print("== 4. Phase 3 end-to-end: match + format + extract ==")
    matches = matcher.match("(+ (Vec a) (Vec b))")
    assert matches and matches[0].pattern.pattern_name == "sample"
    print(
        f"  matcher returned {len(matches)} match: "
        f"{matches[0].pattern.pattern_name} (score={matches[0].score:.2f})"
    )

    from fhe_evolve.prompt.sampler import format_applicable_patterns

    rendered = format_applicable_patterns(matches)
    assert "Applicable patterns" in rendered
    assert "sample" in rendered
    print("  OK format_applicable_patterns emits prompt section")

    class _ExtractLLM:
        async def generate_with_context(self, **kw):
            return (
                "pattern_name: horner\n"
                "description: polynomial in Horner form\n"
                "detection:\n  keywords: ['*','+']\n"
                "example_benchmark: lin_reg_3\n"
                "example_score: 96.0\n"
                "applies_when: polynomials\n"
                "does_not_apply_when: multivariate\n"
                "tags: [polynomial]\n"
            )

    extractor = PatternExtractor(
        _ExtractLLM(),
        PatternExtractorConfig(enabled=True, min_score_for_extraction=85),
    )
    assert extractor.should_extract(90.0)
    pat = extractor.extract_sync(
        code="(+ (* x c1) c0)",
        metrics={"combined_score": 92},
        benchmark="lin_reg_3",
    )
    assert pat is not None and pat.pattern_name == "horner"
    saved = kb.save_extraction(pat)
    assert saved.exists()
    print(f"  OK extraction parsed + saved to {saved.relative_to(tmp)}")

    print("== 5. Phase 4 end-to-end: reflect_sync with LLM proposing deltas ==")

    class _WeightLLM:
        async def generate_with_context(self, **kw):
            return "reasoning: increase time weight\ndeltas:\n  time_weight: 0.02\n"

    fre2 = FitnessReflectionEngine(
        _WeightLLM(),
        FitnessReflectionConfig(
            enabled=True,
            interval=1,
            min_programs=3,
            min_correlation_gain=-99.0,
            apply_mid_run=True,
        ),
        initial_weights=FitnessWeights(),
    )
    ref = {"raw_weighted_cost": 400, "raw_mul_depth": 3, "execution_time_ms": 100}
    programs = [
        {
            "combined_score": 60, "raw_weighted_cost": 100, "raw_mul_depth": 2,
            "execution_time_ms": 30, "runtime_cv": 0.02, "correctness": 1.0,
        },
        {
            "combined_score": 55, "raw_weighted_cost": 200, "raw_mul_depth": 2,
            "execution_time_ms": 60, "runtime_cv": 0.02, "correctness": 1.0,
        },
        {
            "combined_score": 50, "raw_weighted_cost": 300, "raw_mul_depth": 3,
            "execution_time_ms": 120, "runtime_cv": 0.02, "correctness": 1.0,
        },
        {
            "combined_score": 45, "raw_weighted_cost": 500, "raw_mul_depth": 4,
            "execution_time_ms": 250, "runtime_cv": 0.02, "correctness": 1.0,
        },
    ]
    before = fre2.current_weights.time_weight
    proposal = fre2.reflect_sync(iteration=25, programs=programs, reference=ref)
    assert proposal is not None
    assert "time_weight" in proposal.proposed_deltas
    assert abs(proposal.proposed_deltas["time_weight"] - 0.02) < 1e-9
    assert proposal.validated is True
    assert proposal.applied is True
    assert abs(fre2.current_weights.time_weight - (before + 0.02)) < 1e-9
    print(f"  before_time_weight = {before}")
    print(f"  deltas             = {proposal.proposed_deltas}")
    print(
        f"  corr {proposal.correlation_before:.3f} -> {proposal.correlation_after:.3f}"
    )
    print(f"  validated={proposal.validated} applied={proposal.applied}")
    snap = fre2.to_dict()
    assert len(snap["history"]) == 1
    print("  OK engine snapshot serializable")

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
    ac.update_state(1, 0.5)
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

    print("== 8. PromptSampler.build_prompt with applicable_patterns kwarg ==")
    # Build a full mutation prompt with all the phase-3 pattern hints folded in.
    full_prompt = sampler.build_prompt(
        current_program="(+ (Vec a) (Vec b))",
        parent_program="(+ (Vec a) (Vec b))",
        program_metrics={"combined_score": 55.0},
        previous_programs=[],
        top_programs=[{"code": "(+ a b)", "metrics": {"combined_score": 40}}],
        inspirations=[],
        language="veclang",
        feature_dimensions=["vectorization_ratio", "rotation_share"],
        applicable_patterns=rendered,
    )
    assert "Applicable patterns" in full_prompt["user"]
    assert "sample" in full_prompt["user"]
    print("  OK applicable_patterns folds into full_rewrite_user prompt")

    print()
    print("=" * 58)
    print(" END-TO-END VERIFICATION: PASSED")
    print("=" * 58)
    return 0


if __name__ == "__main__":
    sys.exit(main())
