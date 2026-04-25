#!/usr/bin/env python3
"""
Test that veclang prompts load and render correctly.

Usage:
    cd chehab-llm/fhe-evolve
    python test_run/test_prompts.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from fhe_evolve.config import Config, load_config
from fhe_evolve.prompt.sampler import PromptSampler

SEPARATOR = "=" * 60


def main():
    # Load config with veclang prompts
    config = load_config(str(_ROOT / "test_run" / "test_config.yaml"))

    print(f"Template dir: {config.prompt.template_dir}")
    print(f"System message key: {config.prompt.system_message}")
    print(f"Stochasticity: {config.prompt.use_template_stochasticity}")
    print(f"Template variations: {list(config.prompt.template_variations.keys())}")

    # Create prompt sampler
    sampler = PromptSampler(config.prompt)

    # Verify all templates loaded
    tm = sampler.template_manager
    required_templates = [
        "system_message", "full_rewrite_user", "evolution_history",
        "previous_attempt", "top_program", "inspirations_section",
        "inspiration_program", "evaluation", "evaluator_system_message",
    ]
    for name in required_templates:
        assert name in tm.templates, f"Template '{name}' not loaded"
        print(f"  ✓ Template '{name}' loaded ({len(tm.templates[name])} chars)")

    # Verify fragments loaded
    required_fragments = [
        "no_specific_guidance", "attempt_all_metrics_improved",
        "inspiration_type_pareto_front", "inspiration_type_archive_sample",
    ]
    for name in required_fragments:
        assert name in tm.fragments, f"Fragment '{name}' not loaded"
    print(f"  ✓ {len(tm.fragments)} fragments loaded")

    # Verify system message contains VecLang content
    sys_msg = tm.get_template("system_message")
    assert "VecLang" in sys_msg, "System message should mention VecLang"
    assert "VecAdd" in sys_msg, "System message should mention VecAdd"
    assert "multiplicative" in sys_msg.lower(), "System message should mention multiplicative depth"
    assert "binary" in sys_msg.lower(), "System message should mention binary operators"
    print(f"  ✓ System message has VecLang domain content")

    # Verify user template reflects the guided rewrite format
    user_tmpl = tm.get_template("full_rewrite_user")
    assert "{mode_context}" in user_tmpl, "User template should have {mode_context} placeholder"
    assert "{guidance_section}" in user_tmpl, "User template should have {guidance_section} placeholder"
    assert "<thought_process>" in user_tmpl, "User template should require thought_process output"
    print(f"  ✓ User template has guided rewrite placeholders")

    # Test a full prompt render
    print(f"\n{SEPARATOR}")
    print("RENDERING TEST PROMPT")
    print(SEPARATOR)

    sample_metrics = {
        "combined_score": 0.678,
        "correctness": 1.0,
        "syntax_valid": 1.0,
        "mul_depth": 1.0,
        "total_ops": 0.6,
        "weighted_cost": 0.6,
        "expression_depth": 0.58,
        "raw_mul_depth": 0.0,
        "raw_total_ops": 101.0,
        "raw_weighted_cost": 25000.0,
        "raw_expression_depth": 5.0,
    }

    sample_expr = "(Vec (+ in_0_0 in_0_1) (+ in_1_0 in_1_1))"

    prompt = sampler.build_prompt(
        current_program=sample_expr,
        parent_program=sample_expr,
        program_metrics=sample_metrics,
        previous_programs=[],
        top_programs=[],
        inspirations=[],
        language="veclang",
        evolution_round=1,
        feature_dimensions=["raw_mul_depth", "raw_total_ops"],
    )

    print(f"\n--- SYSTEM MESSAGE ({len(prompt['system'])} chars) ---")
    print(prompt["system"][:500])
    if len(prompt["system"]) > 500:
        print(f"... ({len(prompt['system']) - 500} more chars)")

    print(f"\n--- USER MESSAGE ({len(prompt['user'])} chars) ---")
    print(prompt["user"])

    # Verify the rendered output
    assert "veclang" in prompt["user"].lower(), "User message should contain language"
    assert sample_expr in prompt["user"], "User message should contain the expression"
    assert "VecLang" in prompt["system"], "System should contain VecLang"
    assert "<thought_process>" in prompt["user"], "User message should require thought_process output"
    print(f"\n  ✓ Prompt rendered successfully")

    # Test stochasticity only when the template still includes stochastic placeholders
    if config.prompt.use_template_stochasticity:
        if "{optimization_focus}" not in user_tmpl:
            print("\n  ✓ Template stochasticity configured but no optimization_focus placeholder is present")
            return
        focus_variants = set()
        for _ in range(20):
            p = sampler.build_prompt(
                current_program=sample_expr,
                parent_program=sample_expr,
                program_metrics=sample_metrics,
                previous_programs=[],
                top_programs=[],
                inspirations=[],
                language="veclang",
                evolution_round=1,
                feature_dimensions=["raw_mul_depth", "raw_total_ops"],
            )
            # Extract which focus was chosen
            for variant in config.prompt.template_variations.get("optimization_focus", []):
                if variant[:30] in p["user"]:
                    focus_variants.add(variant[:50])
                    break

        print(f"\n  ✓ Template stochasticity: saw {len(focus_variants)} different focus variants in 20 renders")
        assert len(focus_variants) >= 2, f"Expected at least 2 variants, got {len(focus_variants)}"

    print(f"\n{SEPARATOR}")
    print("ALL PROMPT TESTS PASSED ✓")
    print(SEPARATOR)


if __name__ == "__main__":
    main()
