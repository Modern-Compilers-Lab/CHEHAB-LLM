# FHE-Evolve: v1 vs v2

This document exists for one purpose: to make the **distinction between
`chehab-llm/fhe-evolve-v1/` and `chehab-llm/fhe-evolve-v2/` unambiguous**. For the
full description of how either tree works, see [fhe-evolve.md](fhe-evolve.md);
here we only cover *what changed and why*.

---

## TL;DR

**v1 is the maintained baseline; v2 is the same search engine plus three
feedback subsystems and a substantially redesigned adaptive controller.**

- They share the *entire* core: VecLang tooling, the six-phase evaluator, the
  three-stage equivalence cascade, multi-island MAP-Elites, Pareto-MOQD admission
  (MOME-PGX), UCB1 island selection, the LLM ensemble (OpenAI SDK), full-expression
  rewrites, two-layer reflection, and the `relative_moqd_delta` plateau signal.
- v2 **adds**, on top of that unchanged core:
  1. a long-term **skill-memory** subsystem (`skill_memory/`),
  2. **stagnation diagnosis + break-basin** steering (`reflection_stagnation.py`),
  3. **breakthrough guidance** and specialised LLM model pools,
  4. a **redesigned adaptive controller** — four-mode crossover dispatch,
     independent cost betas, an independent donor accumulator, and auto
     hypervolume reference.

If you only remember one sentence: **v1 and v2 already agree on *how candidates
are searched and judged*; v2 differs in *how the search is steered when it gets
stuck and how it remembers what worked across runs*.**

---

## A note on lineage (avoiding a common confusion)

There were historically **three** trees:

```
chehab-llm/fhe-evolve/      (original prototype — now removed/frozen)
        │  cleaned, dead code removed, behaviour preserved
        ▼
chehab-llm/fhe-evolve-v1/   ← "the baseline" in this document
        │  method-improvement work
        ▼
chehab-llm/fhe-evolve-v2/   ← "the improved tree" in this document
```

The v2 README's *Provenance* section ("diff-based mutations removed", "scalar
fitness replaced with Pareto-MOQD", "embedding novelty replaced with hash
dedup") describes the jump from the **original prototype** to v2. Those changes
were *already baked into* `fhe-evolve-v1` (the cleaned baseline). So when this
document says "v1", it means the **cleaned baseline tree**, and the v1-vs-v2 delta
below is the *real, code-level difference between the two folders* — which is
**narrower and more specific** than that Provenance list. Both folders already use
MOQD, full-expression rewrites, and hash dedup.

---

## The concrete code delta

### Files that exist only in v2

```
fhe_evolve/reflection_stagnation.py          ← Phase-2 stagnation diagnosis
fhe_evolve/skill_memory/                      ← entire subsystem (8 modules)
    ├── __init__.py
    ├── benchmark_describer.py
    ├── config.py
    ├── context_gate.py
    ├── context_provider.py
    ├── curator.py
    ├── models.py
    ├── skill_loader.py
    └── skill_writer.py
```

Plus top-level helper scripts in the v2 root for offline curation/analysis
(`_manual_curator.py`, `_extract_curator_candidates.py`,
`_manual_describer_training.py`, `_merge_c3_runs.py`, `_phase7_audit.py`,
`_probe_gate.py`, `_smoke_skill_memory.py`, `_analyze_*.py`) and a `fhe_memory/`
skills directory.

Every other module name (`controller.py`, `process_parallel.py`, `database.py`,
`evaluator.py`, `reflection.py`, the whole of `veclang_tools/`, `llm/`, `prompt/`,
`utils/`) is present and plays the same role in both trees.

### `adaptive.py` is where most of the change lives

```
fhe-evolve-v1/fhe_evolve/adaptive.py   →   712 lines
fhe-evolve-v2/fhe_evolve/adaptive.py   → 2 427 lines   (~3.4×)
```

The controller grew because the parent-selection / crossover logic was redesigned
(below) and because it now coordinates the new feedback subsystems.

### Config fields: removed, added, replaced

The shift shows up cleanly as a diff of `AdaptiveConfig` (and related) fields.

**Removed in v2** (v1-only knobs):

| v1 field | What it did | Why it's gone in v2 |
|----------|-------------|---------------------|
| `exploration_ratio`, `exploitation_ratio` | Three-mode parent sampling (explore / exploit / random) | Replaced by four-mode dispatch |
| `crossover_probability`, `sigmoid_lambda` | Single-knob sigmoid-weighted crossover | Replaced by `p_crossover_w1/w2/w3` + `p_crossover_bias` |
| `cascade_evaluation`, `cascade_thresholds` | Cheap-then-expensive evaluation gating | Folded into the evaluator |
| `cpu_limit`, `memory_limit_mb`, `max_artifact_storage` | Per-worker resource caps | Dropped from the surfaced config |
| `code_length_threshold`, `diversity_metric`, `early_stopping_metric` | Misc heuristics | Superseded / made implicit |

**Added in v2** (new knobs):

| v2 field(s) | Subsystem |
|-------------|-----------|
| `p_crossover_w1`, `p_crossover_w2`, `p_crossover_w3`, `p_crossover_bias` | Four-mode crossover dispatch |
| `gamma_donor` | Independent donor accumulator (decoupled from UCB reward) |
| `beta_q_base`, `beta_time_base`, `beta_d_base` | Independent cost-penalty betas (v1 had one shared `beta_base`) |
| `stagnation_diagnosis_enabled`, `stagnation_threshold`, `stagnation_diagnosis_cooldown`, `stagnation_diagnosis_timeout`, `stagnation_diagnosis_max_tokens`, `stagnation_models`, `stagnation_trajectory_window`, `stagnation_top_archive_window`, `stagnation_mutation_window`, `break_basin_window` | Stagnation diagnosis + break-basin |
| `guidance_enabled`, `guidance_models` | Breakthrough guidance |
| `reflection_models` | Dedicated reflection model pool |
| `skill_memory` (whole block) | Skill-memory subsystem |
| `hypervolume_ref_auto`, `hypervolume_ref_auto_factors` | Auto-derived MOQD reference point |
| `inspiration_selection_mode`, `diversity_reference_size`, `mode_slot_counts`, `n_candidates_max`, `max_n_for_tools`, `plateau_threshold`, `debug_moqd_verification[_period]` | Finer prompt/diversity/diagnostic control |

---

## What changed, by mechanism

### 1. Adaptive controller redesign — parent selection & crossover

**v1**: three sampling modes governed by ratios (`exploration_ratio`,
`exploitation_ratio`, residual random), with crossover applied as a separate
event of probability `crossover_probability` using a single sigmoid weight
(`sigmoid_lambda`).

**v2**: a unified **four-mode dispatch** per iteration —

| Mode | Behaviour |
|------|-----------|
| **Exploit** | Mutate an elite from the chosen island; greedy. |
| **Explore** | Mutate from a diverse archive region; creative. |
| **Exploit-leaning crossover** | Blend with a *near* donor; low novelty. |
| **Explore-leaning crossover** | Blend with a *structurally distant* donor; high novelty. |

The mode probabilities come from `p_crossover_w1/w2/w3` and a sigmoid centred by
`p_crossover_bias` on the island's EMA progress `α`, and **donor accounting
(`gamma_donor`) is tracked independently of the UCB reward** — donating genetic
material no longer distorts which island the bandit thinks is "winning".

### 2. Independent cost betas

**v1** used a single `beta_base` to scale the cost penalty. Because the two
objectives have different magnitudes, one shared β made the time penalty roughly
**3× more aggressive** than the quality penalty. **v2** splits it into
`beta_q_base` (quality), `beta_time_base` (time), and `beta_d_base` (depth) so
each objective is scaled on its own footing.

### 3. Stagnation diagnosis & break-basin *(new in v2)*

v1 has no notion of "this island is stuck, change strategy". v2 adds
`reflection_stagnation.py`: after `stagnation_threshold` flat iterations, one
**metrics-only** LLM call returns a structured diagnosis (`target_op_shift`,
`forbidden_patterns`, `suggested_structure`) and opens a `break_basin_window`
during which mutations are deliberately biased to escape the local basin. This is
the "Phase-2" steering layer.

### 4. Skill memory *(new in v2)*

v1 has no cross-run memory. v2 adds the `skill_memory/` package — a filesystem of
`SKILL.md` files (benchmarks, optimisation patterns, failure modes) maintained by
**Pydantic-AI** agents:

- **Describer** seeds a benchmark description for a fresh problem.
- **Curator** turns repeated, time-improving transformations into reusable named
  patterns (fire-and-forget, rate-limited, `try/except`-wrapped).
- **Context gate + provider** decide whether — and inject which — memory shows up
  in the next mutation prompt.

It is **disabled by default** and **best-effort**: any failure degrades to an
empty memory context, so v2 with skill memory off behaves like v1-plus-stagnation.

### 5. Breakthrough guidance & specialised model pools *(new in v2)*

v1 runs reflection on a small `evaluator_models` pool. v2 separates the roster
into `models` (mutation), `reflection_models`, `stagnation_models`, and
`guidance_models`, so the cheap "judge/diagnose/guide" calls can use different
(usually cheaper) models than the main mutation ensemble, and adds an explicit
breakthrough-guidance hint path (`guidance_enabled`).

### 6. Auto hypervolume reference *(new in v2)*

v1 requires a fixed `hypervolume_ref` nadir point. v2 can derive it automatically
(`hypervolume_ref_auto` + `hypervolume_ref_auto_factors`) from the observed
objective ranges, making the MOQD score robust across benchmarks of very different
scale.

---

## Side-by-side summary

| Dimension | v1 (baseline) | v2 (improved) |
|-----------|---------------|---------------|
| VecLang tooling, parser, type-checker | ✅ identical | ✅ identical |
| Six-phase evaluator | ✅ | ✅ |
| Three-stage equivalence cascade (random → symbolic → SMT) | ✅ | ✅ |
| Multi-island MAP-Elites + Pareto-MOQD (MOME-PGX) | ✅ | ✅ |
| UCB1 island bandit, exploration intensity `I_t`, adaptive temperature/batch | ✅ | ✅ |
| Full-expression rewrites, hash dedup | ✅ | ✅ |
| Two-layer reflection | ✅ | ✅ |
| LLM stack (OpenAI SDK, ensemble, agentic verification tools) | ✅ | ✅ |
| **Parent/crossover selection** | 3-mode ratios + single sigmoid | **4-mode dispatch + independent donor accumulator** |
| **Cost penalty scaling** | single `beta_base` | **independent `beta_q/time/d_base`** |
| **Stagnation diagnosis + break-basin** | ❌ | ✅ `reflection_stagnation.py` |
| **Skill memory (curator/describer/gate)** | ❌ | ✅ `skill_memory/` (Pydantic-AI) |
| **Breakthrough guidance + specialised model pools** | ❌ | ✅ |
| **Auto hypervolume reference** | ❌ (fixed) | ✅ |
| `adaptive.py` size | 712 lines | 2 427 lines |
| Extra runtime deps | — | `pydantic-ai` |

---

## How to think about choosing one

- **Reproducing the reference results / wanting the simplest correct engine** →
  **v1**. It is the frozen-behaviour baseline; fewer moving parts, no extra
  dependencies.
- **Studying or extending the method** — escaping local optima, accumulating
  reusable optimisation knowledge across runs, or steering a stuck search →
  **v2**. Turn `skill_memory` and `stagnation_diagnosis` on to exercise the new
  feedback loops; leave them off and v2 is essentially v1 with the improved
  adaptive controller.
