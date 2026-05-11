from pathlib import Path
import os

WORKSPACE_ROOT = Path(os.environ.get("CHEHAB_ROOT", Path(__file__).resolve().parents[2]))
RESULTS_DIR = WORKSPACE_ROOT / "results"

# All five FHE-Agentic variants now read from the unified comparaisons_v2
# layout: ``raw_inputs/by_variant_logs/<variant>/benchmarks/<name>/`` with
# ``agent.json`` (per-benchmark result) and an optional ``tool_trace.jsonl``
# next to it. This is a superset of the older per-provider raw dirs and
# covers all 71 benchmarks per variant (vs. the partial coverage before).
_AGENTIC_LOGS_DIR = RESULTS_DIR / "comparaisons_v2/2026-05-04/raw_inputs/by_variant_logs"

# Per-variant config for the FHE-Agentic theater picker. Each entry carries
# both the data source and the (model, exec_mode) discriminators so the UI
# can render two coordinated pickers (model dropdown + with-exec / no-exec
# pill) instead of one flat list.
#
# ``logs_dir`` points at ``<comparaisons>/<variant>/benchmarks`` — each
# child dir is a benchmark with ``agent.json`` (always present) plus an
# optional ``tool_trace.jsonl`` (claude variants always emit one; codex /
# kimi never do; haiku has it for ~half the benchmarks).
# All five variants now read from the unified comparaisons_v2 logs tree
# (per-benchmark dirs with ``agent.json`` + optional ``tool_trace.jsonl``).
# This requires the LFS objects to be checked out — see .gitattributes for
# the filter rule that makes ``git lfs checkout`` materialize them.
_AGENTIC_VARIANTS = {
    "claude_with_exec": {
        "label": "Sonnet 4.6 (with HE exec)",
        "model_id": "claude_sonnet",
        "model_label": "Sonnet 4.6",
        "exec_mode": "with_exec",
        "logs_dir": _AGENTIC_LOGS_DIR / "claude_sonnet__real_execution" / "benchmarks",
        "trace_filename": "tool_trace.jsonl",
    },
    "claude_no_exec": {
        "label": "Sonnet 4.6 (no HE exec)",
        "model_id": "claude_sonnet",
        "model_label": "Sonnet 4.6",
        "exec_mode": "no_exec",
        "logs_dir": _AGENTIC_LOGS_DIR / "claude_sonnet__without_execution" / "benchmarks",
        "trace_filename": "tool_trace.jsonl",
    },
    "haiku_no_exec": {
        "label": "Haiku 4.5 (no HE exec)",
        "model_id": "claude_haiku",
        "model_label": "Haiku 4.5",
        "exec_mode": "no_exec",
        "logs_dir": _AGENTIC_LOGS_DIR / "haiku" / "benchmarks",
        "trace_filename": "tool_trace.jsonl",
    },
    "codex_v3": {
        "label": "Codex 5.3 (with HE exec)",
        "model_id": "codex",
        "model_label": "Codex 5.3",
        "exec_mode": "with_exec",
        "logs_dir": _AGENTIC_LOGS_DIR / "codex" / "benchmarks",
        "trace_filename": None,
        # Codex doesn't emit a structured tool_trace.jsonl, but its raw
        # stderr.log has a readable narrative + exec sections we can parse
        # into synthetic tool-trace entries for theater playback.
        "synth_trace_source": "stderr.log",
        "synth_parser": "codex",
    },
    "codex_no_exec": {
        "label": "Codex 5.3 (no HE exec)",
        "model_id": "codex",
        "model_label": "Codex 5.3",
        "exec_mode": "no_exec",
        "logs_dir": _AGENTIC_LOGS_DIR / "codex__without_execution" / "benchmarks",
        "trace_filename": None,
        "synth_trace_source": "stderr.log",
        "synth_parser": "codex",
    },
    "kimi": {
        "label": "Kimi K2 (with HE exec)",
        "model_id": "kimi",
        "model_label": "Kimi K2",
        "exec_mode": "with_exec",
        "logs_dir": _AGENTIC_LOGS_DIR / "opencode_kimi" / "benchmarks",
        "trace_filename": None,
        # Same idea as codex: parse stderr.log into synthetic entries.
        "synth_trace_source": "stderr.log",
        "synth_parser": "kimi",
    },
}

_AGENTIC_DEFAULT_VARIANT = "claude_with_exec"

SOLUTION_SOURCES = {
    "3-agentic": {
        # ``aggregated`` is no longer a single JSON — variant results are
        # synthesized from per-benchmark agent.json files under each
        # variant's logs_dir. Kept here for legacy callers (set to None so
        # they fail closed rather than read stale data).
        "aggregated": None,
        "variants": _AGENTIC_VARIANTS,
        "default_variant": _AGENTIC_DEFAULT_VARIANT,
    },
    "4-evolve": {
        # Default `aggregated` keeps the v1 path so legacy code paths
        # (benchmarks list endpoint) continue to work without a version
        # parameter. The version-aware `/api/results/4-evolve?version=...`
        # route consults `aggregated_v1` / `aggregated_v2_<config>` directly.
        "aggregated": RESULTS_DIR / "fhe-evolve" / "fhe_evolve_optimizer_results.json",
        "aggregated_v1": RESULTS_DIR / "fhe-evolve" / "fhe_evolve_optimizer_results.json",
        # v2 has one aggregated file per ablation config. c3 is the demo
        # default (reflection on, everything else off). c4-c7/c45 are the
        # ablation studies the user runs to compare features.
        "aggregated_v2_c3": (
            RESULTS_DIR / "fhe-evolve-v2" / "fhe_evolve_v2_optimizer_results.json"
        ),
        "aggregated_v2_c4": (
            RESULTS_DIR / "fhe-evolve-v2" / "fhe_evolve_v2_optimizer_results_c4.json"
        ),
        "aggregated_v2_c5": (
            RESULTS_DIR / "fhe-evolve-v2" / "fhe_evolve_v2_optimizer_results_c5.json"
        ),
        "aggregated_v2_c6": (
            RESULTS_DIR / "fhe-evolve-v2" / "fhe_evolve_v2_optimizer_results_c6.json"
        ),
        "aggregated_v2_c45": (
            RESULTS_DIR / "fhe-evolve-v2" / "fhe_evolve_v2_optimizer_results_c45.json"
        ),
        "aggregated_v2_c7": (
            RESULTS_DIR / "fhe-evolve-v2" / "fhe_evolve_v2_optimizer_results_c7.json"
        ),
        "raw_dir": RESULTS_DIR / "fhe-evolve" / "fhe_evolve_optimizer_raw",
        "trace_file": "evolution_trace.jsonl",
        "summary_file": "evolution_summary.json",
        # Per-version raw run trees for trace replay. v1 mirrors raw_dir;
        # v2 has one tree per config — the trace replay route walks all the
        # config's source dirs in order and stops at the first hit.
        "v1_raw_dir": RESULTS_DIR / "fhe-evolve" / "fhe_evolve_optimizer_raw",
        "v2_raw_dirs": {
            # c3 = three sources merged (mcr is the main 56-run set; the two
            # v1_validation_2axis dirs add coverage for benchmarks not in mcr).
            "c3": [
                WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "mutation_crossover_reflection",
                WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "v1_validation_2axis" / "c3",
                WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "v1_validation_2axis" / "c3hvfix",
            ],
            "c4": [WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "v1_validation_2axis" / "c4"],
            "c5": [WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "v1_validation_2axis" / "c5"],
            "c6": [WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "v1_validation_2axis" / "c6"],
            "c45": [
                WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "v1_validation_2axis" / "c45",
                WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "phase7" / "c45",
            ],
            "c7": [WORKSPACE_ROOT / "chehab-llm" / "fhe-evolve-v2" / "results" / "phase7" / "c7"],
        },
    },
    "baseline-egraph": {
        "aggregated": RESULTS_DIR / "codex_egraph_rl_benchmarks_like.csv",
    },
    "baseline-rl": {
        "aggregated": RESULTS_DIR / "codex_egraph_rl_benchmarks_like.csv",
    },
}

MCP_SERVER_URL = os.environ.get("CHEHAB_MCP_URL", "http://127.0.0.1:8765/mcp")
