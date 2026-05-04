"""End-to-end audit of every Phase 7 mechanism.

Exercises each of:
  1. Reflection at min_delta=0.05
  2. Cost-plateau stagnation trigger (with tick-on-rejection)
  3. Breakthrough guidance JSON parser hardening
  4. Skill memory render with the matrix_mul pattern

Synthetic inputs only — no real LLM calls. Verifies the wiring is
correct so a real run will at least dispatch each mechanism.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/d/chehab/chehab-llm/fhe-evolve-v2")

import yaml


def section(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ----- 1. REFLECTION ---------------------------------------------------
section("1. REFLECTION at min_delta=0.05")

for cfg_name in [
    "c4_bare_reflection_stagnation",
    "c5_bare_reflection_breakthrough",
    "c45_stagnation_breakthrough",
    "c6_bare_reflection_skillmem",
]:
    with open(f"/mnt/d/chehab/chehab-llm/fhe-evolve-v2/configs/ablations/{cfg_name}.yaml") as f:
        d = yaml.safe_load(f)
    val = d.get("adaptive", {}).get("reflection_min_delta")
    ok = val == 0.05
    print(f"  {cfg_name}: reflection_min_delta={val} {'OK' if ok else 'WRONG'}")

from fhe_evolve.reflection import ReflectionConfig, ReflectionEngine

cfg = ReflectionConfig(
    enabled=True, min_delta_for_reflection=0.05, max_reflections_per_window=10
)


class _DummyLLM:
    pass


eng = ReflectionEngine(_DummyLLM(), cfg)
print(f"  should_reflect(0.04) = {eng.should_reflect(0.04)}  (expect False)")
print(f"  should_reflect(0.05) = {eng.should_reflect(0.05)}  (expect True)")
print(f"  should_reflect(0.20) = {eng.should_reflect(0.20)}  (expect True)")


# ----- 2. COST-PLATEAU STAGNATION --------------------------------------
section("2. COST-PLATEAU STAGNATION (tick-on-rejection)")

from fhe_evolve.adaptive import AdaptiveConfig, AdaptiveController

ac_cfg = AdaptiveConfig(
    stagnation_diagnosis_enabled=True,
    stagnation_threshold=5,
    break_basin_window=3,
    stagnation_diagnosis_cooldown=5,
    guidance_enabled=True,
)
ac = AdaptiveController(ac_cfg, num_islands=2)

# Establish baseline: one accepted-correct child per island
for i in range(2):
    ac.update_state(
        island_idx=i, moqd_before=1.0, moqd_after=2.0,
        child_cost=100.0, child_correctness=1.0,
    )
print(f"  baseline best_cost_seen[0] = {ac.islands[0].best_cost_seen}")
print(f"  trigger@0 plateau ticks: {ac.should_trigger_stagnation_diagnosis(0)}  (expect False)")

# Simulate 5 REJECTED children on island 0 via tick_cost_plateau
for _ in range(5):
    ac.tick_cost_plateau(0)
print(f"  after 5 ticks: counter={ac.islands[0].iterations_since_cost_improvement}")
print(f"  trigger@5 ticks: {ac.should_trigger_stagnation_diagnosis(0)}  (expect True)")
print(f"  trigger on island 1 (untouched): {ac.should_trigger_stagnation_diagnosis(1)}  (expect False)")


# ----- 3. BREAKTHROUGH GUIDANCE PARSER ---------------------------------
section("3. BREAKTHROUGH GUIDANCE parser hardening")

# Mimic the parser block from process_parallel._generate_breakthrough_guidance
def parse_response(response: str):
    cleaned = response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    json_match = re.search(r"\[[\s\S]*\]", cleaned)
    if not json_match:
        return None, "no_array"
    try:
        return json.loads(json_match.group()), None
    except json.JSONDecodeError as e:
        return None, f"parse_error: {e}"


tests = [
    # case, expected outcome
    ('[{"idea":"x","description":"y","target_objective":"both","trade_off":"none","cautions":""}]',
     "ok"),
    ('```json\n[{"idea":"x","description":"y","target_objective":"both","trade_off":"none","cautions":""}]\n```',
     "ok (markdown fenced)"),
    ('Here is my response:\n[{"idea":"x"}]\nHope that helps!',
     "ok (prose around)"),
    ("I cannot generate ideas without more context.",
     "fail (prose only)"),
    ('{"idea": "single object"}',
     "fail (object not array)"),
]
for resp, expected in tests:
    out, err = parse_response(resp)
    status = "OK" if out is not None else f"FAIL ({err})"
    print(f"  {expected:35} -> {status}")


# ----- 4. SKILL MEMORY RENDER ------------------------------------------
section("4. SKILL MEMORY render with matrix_mul pattern + benchmark")

from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.context_provider import (
    _benchmark_skill, _top_pattern_skills, _benchmark_match,
)
from fhe_evolve.skill_memory.skill_loader import SkillLoader
from fhe_evolve.skill_memory.models import SkillType

loader = SkillLoader(
    "/mnt/d/chehab/chehab-llm/fhe-evolve-v2/fhe_memory/skills"
)
loader.discover_skills()
sm_cfg = SkillMemoryConfig(
    enabled=True,
    skills_dir="/mnt/d/chehab/chehab-llm/fhe-evolve-v2/fhe_memory/skills",
    api_key="x",
)

for bench in ["matrix_mul_5", "matrix_mul_16", "matrix_mul_3"]:
    b = _benchmark_skill(loader, bench)
    p = _top_pattern_skills(loader, bench, sm_cfg.max_pattern_skills_in_context)
    print(f"  {bench:15} -> bench_skill={b.name if b else None!r}  patterns={[m.name for m in p]}")


# Final synthetic render check on matrix_mul_5
section("5. END-TO-END synthetic render for matrix_mul_5")

from fhe_evolve.skill_memory.context_provider import _render_block
from fhe_evolve.skill_memory.models import ContextGateDecision

decision = ContextGateDecision(
    needs_context=True,
    reason="synthetic test",
    requested_types=[],  # empty = load all types
)
block = _render_block(loader, "matrix_mul_5", sm_cfg, decision)
print(f"  rendered block length = {len(block)} chars")
has_bench = "### Benchmark: matrix_mul_5" in block
has_pattern = "mat_vec_outer_product_broadcast" in block
print(f"  contains benchmark section : {has_bench}")
print(f"  contains pattern section   : {has_pattern}")
print()
print("  --- first 300 chars of rendered block ---")
print(block[:300])
print()
print("ALL AUDITS COMPLETE.")
