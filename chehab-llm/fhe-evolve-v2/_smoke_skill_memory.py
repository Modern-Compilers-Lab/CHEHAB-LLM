"""End-to-end smoke test of the skill-memory plumbing.

Verifies that:
  1. Path(...).parent.name resolves the runner's reference.vec to the
     real benchmark slot.
  2. The skill loader discovers the on-disk skills.
  3. The benchmark lookup returns the matrix_mul_16 SKILL.md.
  4. The new family-match filter keeps matrix_mul_3..8 patterns when
     the search benchmark is matrix_mul_16, and drops them when the
     search benchmark is the broken "reference" string.
  5. _top_pattern_skills returns the matrix_mul pattern for matrix_mul_16.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/mnt/d/chehab/chehab-llm/fhe-evolve-v2")

from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.context_provider import (
    _benchmark_match,
    _benchmark_skill,
    _top_pattern_skills,
)
from fhe_evolve.skill_memory.models import SkillType
from fhe_evolve.skill_memory.skill_loader import SkillLoader


def main() -> int:
    ipath = (
        "/mnt/d/chehab/chehab-llm/fhe-evolve-v2/results/"
        "v1_validation_2axis/c6/matrix_mul_16/reference.vec"
    )
    print(f"benchmark via .parent.name (fixed): {Path(ipath).parent.name}")
    print(f"benchmark via .stem        (broken): {Path(ipath).stem}")
    print()

    loader = SkillLoader(
        "/mnt/d/chehab/chehab-llm/fhe-evolve-v2/fhe_memory/skills"
    )
    discovered = loader.discover_skills()
    print(f"discovered: {len(discovered)} skills")
    for m in discovered:
        print(
            f"  type={m.type.value:12} name={m.name:50} "
            f"benchmarks={m.benchmarks}"
        )
    print()

    bench = _benchmark_skill(loader, "matrix_mul_16")
    print(f"_benchmark_skill(matrix_mul_16): "
          f"{bench.name if bench else None}")
    print()

    patterns = [m for m in discovered if m.type == SkillType.PATTERN]
    for p in patterns:
        print(f"pattern={p.name}")
        print(f"  benchmarks_tag={p.benchmarks}")
        ok_real = _benchmark_match(p.benchmarks or [], "matrix_mul_16")
        ok_broken = _benchmark_match(p.benchmarks or [], "reference")
        print(f"  filter(matrix_mul_16)={ok_real}")
        print(f"  filter(reference   )={ok_broken}")
    print()

    cfg = SkillMemoryConfig(
        enabled=True,
        skills_dir="/mnt/d/chehab/chehab-llm/fhe-evolve-v2/fhe_memory/skills",
        api_key="x",
    )
    top_real = _top_pattern_skills(
        loader, "matrix_mul_16", cfg.max_pattern_skills_in_context
    )
    print(
        f"_top_pattern_skills(matrix_mul_16, n={cfg.max_pattern_skills_in_context}): "
        f"{[m.name for m in top_real]}"
    )
    top_broken = _top_pattern_skills(
        loader, "reference", cfg.max_pattern_skills_in_context
    )
    print(
        f"_top_pattern_skills(reference   , n={cfg.max_pattern_skills_in_context}): "
        f"{[m.name for m in top_broken]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
