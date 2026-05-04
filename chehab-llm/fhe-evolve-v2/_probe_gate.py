"""Standalone probe of the skill-memory gate to find why the c6 run
never surfaced any context_provider activity.

Reproduces the call site at process_parallel.py:3509 with a realistic
parent_code and reads the actual config + skills_dir that the c6
run used. Whatever exception was being swallowed at DEBUG level
shows up here at INFO level.
"""

from __future__ import annotations

import logging
import os
import sys

# Make every logger emit DEBUG so we see anything the in-pipeline run
# was hiding.
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

if os.path.exists("/mnt/d/chehab"):
    _ROOT = "/mnt/d/chehab/chehab-llm/fhe-evolve-v2"
else:
    _ROOT = "d:/chehab/chehab-llm/fhe-evolve-v2"
sys.path.insert(0, _ROOT)

from fhe_evolve.skill_memory.config import SkillMemoryConfig
from fhe_evolve.skill_memory.skill_loader import SkillLoader
from fhe_evolve.skill_memory import build_context_sync


# Reload the c6 cell's config so we use the exact same values the
# broken run used.
import yaml

cfg_path = f"{_ROOT}/results/v1_validation_2axis/c6/matrix_mul_16/resolved_config.yaml"
with open(cfg_path) as f:
    cfg_dict = yaml.safe_load(f)

sm_dict = cfg_dict["skill_memory"]
# Inherit the LLM provider from the mutation ensemble if not overridden
# (matches controller.py:353-356 logic).
if sm_dict.get("api_base") is None:
    sm_dict["api_base"] = cfg_dict["llm"]["api_base"]
# api_key is set from env at runtime; pull from OPENAI_API_KEY if needed.
if sm_dict.get("api_key") is None:
    sm_dict["api_key"] = os.environ.get("OPENAI_API_KEY") or os.environ.get(
        "OPENROUTER_API_KEY"
    )

cfg = SkillMemoryConfig(**sm_dict)
print(f"cfg.enabled={cfg.enabled} skills_dir={cfg.skills_dir} gate_model={cfg.gate_model}")
print(f"api_base={cfg.api_base} api_key_set={bool(cfg.api_key)}")
print()

loader = SkillLoader(cfg.skills_dir)
n = len(loader.discover_skills())
print(f"loader discovered {n} skills")
print()

# Realistic parent_code = the matrix_mul_16 seed.
ref_path = f"{_ROOT}/results/v1_validation_2axis/c6/matrix_mul_16/reference.vec"
with open(ref_path) as f:
    parent_code = f.read()

print(f"calling build_context_sync (parent_code length = {len(parent_code)} chars)")
try:
    out = build_context_sync(
        cfg,
        loader,
        benchmark_name="matrix_mul_16",
        parent_code=parent_code,
        iteration=10,
        stagnation_count=5,
    )
    print(f"\n--- RETURN ---")
    print(f"length = {len(out)} chars")
    if out:
        print(f"\n--- FIRST 800 CHARS ---")
        print(out[:800])
    else:
        print("(empty -- the gate decided no context, or build returned empty)")
except Exception:
    import traceback
    print("\n--- EXCEPTION ---")
    traceback.print_exc()
