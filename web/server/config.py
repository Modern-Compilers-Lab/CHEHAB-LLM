from pathlib import Path
import os

WORKSPACE_ROOT = Path(os.environ.get("CHEHAB_ROOT", Path(__file__).resolve().parents[2]))
RESULTS_DIR = WORKSPACE_ROOT / "results"

_AGENTIC_CLAUDE_DIR = RESULTS_DIR / "fhe-agentic/fhe-agentic-claude/fhe-agentic-claude-real-execution"

SOLUTION_SOURCES = {
    "3-agentic": {
        "aggregated": _AGENTIC_CLAUDE_DIR / "agentic_fhe_optimizer_tools_only_results.json",
        "raw_dir": _AGENTIC_CLAUDE_DIR / "agentic_fhe_optimizer_tools_only_raw/agentic_fhe_optimizer_tools_only_raw",
        "trace_glob": "*_traces/tool_trace.jsonl",
    },
    "4-evolve": {
        "aggregated": RESULTS_DIR / "fhe_evolve_optimizer_results.json",
        "raw_dir": RESULTS_DIR / "fhe_evolve_optimizer_raw",
        "trace_file": "evolution_trace.jsonl",
        "summary_file": "evolution_summary.json",
    },
    "baseline-egraph": {
        "aggregated": RESULTS_DIR / "codex_egraph_rl_benchmarks_like.csv",
    },
    "baseline-rl": {
        "aggregated": RESULTS_DIR / "codex_egraph_rl_benchmarks_like.csv",
    },
}

MCP_SERVER_URL = os.environ.get("CHEHAB_MCP_URL", "http://127.0.0.1:8765/mcp")
