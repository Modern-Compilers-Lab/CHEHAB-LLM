"""CLI entry point for the Chehab optimization agent.

Subcommands:
  optimize          — original expression-level Pareto/egraph/RL workflow (kept).
  optimize-config   — Loop 1: sweep compiler params for a named benchmark.
  optimize-llm      — Loop 2: LLM-proposed rewrites + verify + agentic selection.
  classify          — single orchestrator turn (intent classification only).
  explain           — explainer Q&A over the Chehab pipeline (read-only MCP).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from chehab_agent.llm.explainer import answer as explainer_answer
from chehab_agent.llm.orchestrator import classify_intent
from chehab_agent.mcp_client import build_chehab_mcp_server
from chehab_agent.models import CompilerConfig
from chehab_agent.settings import Settings
from chehab_agent.workflows.optimize_config import (
    ConfigSweepParams,
    optimize_compiler_config,
)
from chehab_agent.workflows.optimize_expression import (
    OptimizeParams,
    optimize_expression,
)
from chehab_agent.workflows.optimize_llm import LLMOptimizeParams, optimize_expression_llm


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chehab-agent", description="Chehab optimization agent")
    sub = parser.add_subparsers(dest="command", required=True)

    # optimize (original)
    opt = sub.add_parser("optimize", help="Expression-level Pareto + egraph + RL workflow")
    src = opt.add_mutually_exclusive_group(required=True)
    src.add_argument("--expression", help="VecLang expression string")
    src.add_argument("--expression-file", type=Path, help="Path to a .vec file")
    opt.add_argument("--vector-width", type=int, default=4)
    opt.add_argument("--initial-ruleset", type=int, default=2)
    opt.add_argument("--input-slot-count", type=int, default=1)
    opt.add_argument("--default-input-value", type=int, default=1)
    opt.add_argument("--execution-runs", type=int, default=5)
    opt.add_argument("--workspace-root", type=Path, default=None)
    opt.add_argument("--out", type=Path, default=None)

    # optimize-config (Loop 1)
    oc = sub.add_parser(
        "optimize-config", help="Loop 1: compiler-parameter sweep on a named benchmark"
    )
    oc.add_argument("--benchmark", required=True, help="Name of a benchmark under benchmarks/")
    oc.add_argument("--slot-count", type=int, default=4)
    oc.add_argument(
        "--strategy",
        choices=("stage_a", "stage_b", "ofat", "full"),
        default="stage_a",
        help="Search strategy; 'stage_a' + do-stage-b is the default staged search.",
    )
    oc.add_argument("--no-stage-b", action="store_true", help="Skip Stage B after Stage A")
    oc.add_argument("--workspace-root", type=Path, default=None)
    oc.add_argument("--out", type=Path, default=None)

    # optimize-llm (Loop 2)
    ol = sub.add_parser("optimize-llm", help="Loop 2: LLM-proposed rewrites + agentic selection")
    src2 = ol.add_mutually_exclusive_group(required=True)
    src2.add_argument("--expression")
    src2.add_argument("--expression-file", type=Path)
    ol.add_argument("--model", default=None, help="e.g. anthropic:claude-opus-4-6")
    ol.add_argument("--slot-count", type=int, default=4)
    ol.add_argument("--random-trials", type=int, default=32)
    ol.add_argument("--no-smt", action="store_true")
    ol.add_argument("--no-execution", action="store_true", help="Skip run_veclang_expression measurement")
    ol.add_argument("--execution-runs", type=int, default=3)
    ol.add_argument("--max-iterations", type=int, default=2)
    ol.add_argument("--max-candidates", type=int, default=5)
    ol.add_argument("--vector-width", type=int, default=4)
    ol.add_argument("--workspace-root", type=Path, default=None)
    ol.add_argument("--out", type=Path, default=None)

    # classify — orchestrator single turn
    cl = sub.add_parser(
        "classify",
        help="Orchestrator single turn: classify user intent and return the dispatch decision.",
    )
    cl_src = cl.add_mutually_exclusive_group(required=True)
    cl_src.add_argument("--message", help="User message to classify")
    cl_src.add_argument(
        "--message-file", type=Path, help="Path to a file containing the user message"
    )
    cl.add_argument("--model", default=None)
    cl.add_argument("--workspace-root", type=Path, default=None)
    cl.add_argument("--out", type=Path, default=None)

    # explain — explainer Q&A
    ex = sub.add_parser(
        "explain",
        help="Explainer Q&A over the Chehab pipeline (read-only MCP access).",
    )
    ex_src = ex.add_mutually_exclusive_group(required=True)
    ex_src.add_argument("--question", help="User question")
    ex_src.add_argument("--question-file", type=Path, help="Path to a file with the question")
    ex.add_argument("--model", default=None)
    ex.add_argument("--workspace-root", type=Path, default=None)
    ex.add_argument("--out", type=Path, default=None)

    return parser


def _settings_from(args: argparse.Namespace) -> Settings:
    base = Settings()
    return Settings(
        workspace_root=args.workspace_root or base.workspace_root,
        build_dir=base.build_dir,
        egraphs_dir=base.egraphs_dir,
        model=getattr(args, "model", None) or base.model,
        mcp_server_cmd=base.mcp_server_cmd,
        mcp_server_extra_args=base.mcp_server_extra_args,
        default_timeout_seconds=base.default_timeout_seconds,
        max_iterations=base.max_iterations,
        execution_runs=getattr(args, "execution_runs", base.execution_runs),
    )


def _write_result(payload: dict, out: Path | None) -> None:
    text = json.dumps(payload, indent=2, default=str)
    if out:
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text)


async def _run_optimize(args: argparse.Namespace) -> int:
    expression = args.expression or args.expression_file.read_text(encoding="utf-8").strip()
    settings = _settings_from(args)
    params = OptimizeParams(
        input_slot_count=args.input_slot_count,
        default_input_value=args.default_input_value,
        execution_runs=args.execution_runs,
        vector_width=args.vector_width,
        initial_ruleset=args.initial_ruleset,
    )
    server = build_chehab_mcp_server(settings)
    async with server:
        result = await optimize_expression(server, expression, params=params)
    _write_result(result.model_dump(mode="json"), args.out)
    return 0


async def _run_optimize_config(args: argparse.Namespace) -> int:
    settings = _settings_from(args)
    params = ConfigSweepParams(
        slot_count=args.slot_count,
        strategy=args.strategy,
        do_stage_b=not args.no_stage_b,
    )
    server = build_chehab_mcp_server(settings)
    async with server:
        result = await optimize_compiler_config(
            server,
            benchmark=args.benchmark,
            params=params,
            baseline_config=CompilerConfig(slot_count=args.slot_count),
        )
    _write_result(result.model_dump(mode="json"), args.out)
    return 0


async def _run_optimize_llm(args: argparse.Namespace) -> int:
    expression = args.expression or args.expression_file.read_text(encoding="utf-8").strip()
    settings = _settings_from(args)
    params = LLMOptimizeParams(
        slot_count=args.slot_count,
        random_trials=args.random_trials,
        use_smt=not args.no_smt,
        measure_execution=not args.no_execution,
        execution_runs=args.execution_runs,
        vector_width=args.vector_width,
        max_iterations=args.max_iterations,
        max_candidates_per_iteration=args.max_candidates,
    )
    server = build_chehab_mcp_server(settings)
    async with server:
        result = await optimize_expression_llm(
            server, expression, params=params, settings=settings, model=args.model
        )
    _write_result(result.model_dump(mode="json"), args.out)
    return 0


async def _run_classify(args: argparse.Namespace) -> int:
    if args.message is not None:
        message = args.message
    else:
        message = args.message_file.read_text(encoding="utf-8").strip()
    settings = _settings_from(args)
    decision = await classify_intent(message, settings=settings, model=args.model)
    _write_result(decision.model_dump(), args.out)
    return 0


async def _run_explain(args: argparse.Namespace) -> int:
    if args.question is not None:
        question = args.question
    else:
        question = args.question_file.read_text(encoding="utf-8").strip()
    settings = _settings_from(args)
    text = await explainer_answer(question, settings=settings, model=args.model)
    payload = {"answer": text}
    _write_result(payload, args.out)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "optimize":
        return asyncio.run(_run_optimize(args))
    if args.command == "optimize-config":
        return asyncio.run(_run_optimize_config(args))
    if args.command == "optimize-llm":
        return asyncio.run(_run_optimize_llm(args))
    if args.command == "classify":
        return asyncio.run(_run_classify(args))
    if args.command == "explain":
        return asyncio.run(_run_explain(args))
    return 2


if __name__ == "__main__":
    sys.exit(main())
