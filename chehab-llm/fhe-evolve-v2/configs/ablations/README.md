# Ablation overlay configs

Each `c*.yaml` here is a **delta on top of `configs/default_config.yaml`** —
the `scripts/ablation/merge_config.py` helper deep-merges base + overlay
into a single concrete config that the CLI consumes.

The ablation ladder isolates the contribution of each meta-LLM /
skill-memory subsystem on top of the same mutation+crossover engine:

| Config | Mutation+Crossover | Reflection | Stagnation | Breakthrough | Skill memory |
|---|---|---|---|---|---|
| `c2_bare.yaml` | YES | — | — | — | — |
| `c3_bare_reflection.yaml` | YES | YES | — | — | — |
| `c4_bare_reflection_stagnation.yaml` | YES | YES | YES | — | — |
| `c5_bare_reflection_breakthrough.yaml` | YES | YES | — | YES (guidance) | — |
| `c6_bare_reflection_skillmem.yaml` | YES | YES | — | — | YES |
| `c7_full.yaml` | YES | YES | YES | YES | YES |

`c3_bare_reflection.yaml` is the **algorithmic baseline** — every
later config measures its own component against this row.

## v1 baseline (NOT an overlay here)

The v1 baseline lives in the sibling repo `chehab-llm/fhe-evolve/` and
is run by invoking the v1 CLI directly with the same LLM ensemble.
It's not a config overlay because v1 lacks the v2 controller fields
(adaptive break-basin, MOQD cell update, etc.); the only fair v1
comparison is the v1 codebase itself.

## Note on stateless vs stateful

* **Stateless** (effect dies with the run): `c4`, `c5`. Different
  benchmarks across runs can be combined to broaden coverage cheaply.
* **Stateful** (effect carries via skill_memory persisted to
  `fhe_memory/skills/`): `c6`, `c7`. To measure cross-run benefit,
  run the same benchmark family at increasing sizes *sequentially*
  with a single shared `skills_dir` so skills accumulate.
