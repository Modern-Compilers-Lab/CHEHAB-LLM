"""Tool registry construction for CHEHAB MCP server."""

from __future__ import annotations

from typing import Any

from schema_models import (
    BuildArgs,
    BuildHEArgs,
    BuildHEOutput,
    BuildOutput,
    CancelJobArgs,
    CancelJobOutput,
    CollectDiagnosticsArgs,
    CompileBenchmarkArgs,
    CompileBenchmarkOutput,
    ConfigureBuildArgs,
    ConfigureBuildOutput,
    DiagnosticsOutput,
    EgraphOptimizeArgs,
    EgraphOptimizeOutput,
    GenerateIOArgs,
    GenerateIOOutput,
    GetArtifactArgs,
    GetArtifactOutput,
    GetBenchmarkSourceArgs,
    GetBenchmarkSourceOutput,
    GrepArgs,
    GrepOutput,
    JobRecordOutput,
    JobStatusArgs,
    ListBenchmarksArgs,
    ListBenchmarksOutput,
    ListOptimizationOptionsArgs,
    OptimizationOptionsOutput,
    ProjectDetailsArgs,
    ProjectDetailsOutput,
    ReadRepoFileArgs,
    ReadRepoFileOutput,
    RlOptimizeArgs,
    RlOptimizeOutput,
    RunHEArgs,
    RunHEOutput,
    RunVeclangExpressionArgs,
    RunVeclangExpressionOutput,
    RunVeclangExpressionRepeatedArgs,
    RunVeclangExpressionRepeatedOutput,
    SymbolLookupArgs,
    SymbolLookupOutput,
    VecLangParseCheckArgs,
    VecLangParseCheckOutput,
)

from .types import ToolSpec


def build_tool_registry(server: Any) -> dict[str, ToolSpec]:
    return {
        "chehab.list_benchmarks": ToolSpec(
            name="chehab.list_benchmarks",
            description="List available CHEHAB benchmark targets.",
            args_model=ListBenchmarksArgs,
            handler=lambda _args, _cancel: {"benchmarks": server.runner.list_benchmarks()},
            output_model=ListBenchmarksOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.configure_build": ToolSpec(
            name="chehab.configure_build",
            description="Run CMake configure for CHEHAB root project.",
            args_model=ConfigureBuildArgs,
            handler=lambda args, cancel: server.runner.configure_build(
                cmake_args=args.cmake_args,
                build_dir=args.build_dir,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=ConfigureBuildOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.build": ToolSpec(
            name="chehab.build",
            description="Build the configured CHEHAB project.",
            args_model=BuildArgs,
            handler=lambda args, cancel: server.runner.build(
                target=args.target,
                jobs=args.jobs,
                build_dir=args.build_dir,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=BuildOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.generate_io": ToolSpec(
            name="chehab.generate_io",
            description="Generate benchmark IO fixtures using benchmark generator script.",
            args_model=GenerateIOArgs,
            handler=lambda args, cancel: server.runner.generate_io(
                benchmark=args.benchmark,
                slot_count=args.slot_count,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=GenerateIOOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.compile_benchmark": ToolSpec(
            name="chehab.compile_benchmark",
            description="Run benchmark executable to trigger CHEHAB compilation phase and collect metrics.",
            args_model=CompileBenchmarkArgs,
            handler=lambda args, cancel: server.runner.compile_benchmark(
                benchmark=args.benchmark,
                vectorize_code=args.vectorize_code,
                slot_count=args.slot_count,
                optimization_method=args.optimization_method,
                window=args.window,
                call_quantifier=args.call_quantifier,
                cse=args.cse,
                const_folding=args.const_folding,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=CompileBenchmarkOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.build_he": ToolSpec(
            name="chehab.build_he",
            description="Build generated homomorphic code in benchmark HE folder.",
            args_model=BuildHEArgs,
            handler=lambda args, cancel: server.runner.build_he(
                benchmark=args.benchmark,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=BuildHEOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.run_he": ToolSpec(
            name="chehab.run_he",
            description="Run the generated HE executable and parse runtime/noise metrics.",
            args_model=RunHEArgs,
            handler=lambda args, cancel: server.runner.run_he(
                benchmark=args.benchmark,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=RunHEOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.egraph_optimize": ToolSpec(
            name="chehab.egraph_optimize",
            description="Run Rust egraph optimizer on one expression/input file.",
            args_model=EgraphOptimizeArgs,
            handler=lambda args, cancel: server.runner.egraph_optimize(
                vector_width=args.vector_width,
                initial_ruleset=args.initial_ruleset,
                input_file=args.input_file,
                expression=args.expression,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=EgraphOptimizeOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.rl_optimize": ToolSpec(
            name="chehab.rl_optimize",
            description="Run RL optimizer on one expression/input file.",
            args_model=RlOptimizeArgs,
            handler=lambda args, cancel: server.runner.rl_optimize(
                input_file=args.input_file,
                expression=args.expression,
                tokenizer_type=args.tokenizer_type,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=RlOptimizeOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.run_veclang_expression": ToolSpec(
            name="chehab.run_veclang_expression",
            description="Execute a VecLang expression through CHEHAB codegen and SEAL runtime.",
            args_model=RunVeclangExpressionArgs,
            handler=lambda args, cancel: server.runner.run_veclang_expression(
                expression=args.expression,
                vector_width=args.vector_width,
                initial_ruleset=args.initial_ruleset,
                input_slot_count=args.input_slot_count,
                default_input_value=args.default_input_value,
                input_values=args.input_values,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=RunVeclangExpressionOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.run_veclang_expression_repeated": ToolSpec(
            name="chehab.run_veclang_expression_repeated",
            description=(
                "Execute a VecLang expression through CHEHAB codegen/SEAL, "
                "run HE execution multiple times for better cost calculation, and return mean metrics."
            ),
            args_model=RunVeclangExpressionRepeatedArgs,
            handler=lambda args, cancel: server.runner.run_veclang_expression_repeated(
                expression=args.expression,
                vector_width=args.vector_width,
                initial_ruleset=args.initial_ruleset,
                input_slot_count=args.input_slot_count,
                default_input_value=args.default_input_value,
                input_values=args.input_values,
                execution_runs=args.execution_runs,
                timeout_seconds=args.timeout_seconds,
                cancel_event=cancel,
            ),
            output_model=RunVeclangExpressionRepeatedOutput,
            read_only=False,
            destructive=False,
            open_world=True,
        ),
        "chehab.veclang_parse_check": ToolSpec(
            name="chehab.veclang_parse_check",
            description=(
                "Parse-only VecLang syntax check. Returns structured ok/error "
                "without spinning up the Rust egraph binary — use this for "
                "cheap validation before paying for egraph_optimize."
            ),
            args_model=VecLangParseCheckArgs,
            handler=lambda args, _cancel: server.runner.veclang_parse_check(args.expression),
            output_model=VecLangParseCheckOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.list_optimization_options": ToolSpec(
            name="chehab.list_optimization_options",
            description=(
                "Enumerate the Chehab optimization config space: valid "
                "optimization_method values, ruleset/vector_width/window/slot_count "
                "ranges, toggle flags, and RL tokenizers."
            ),
            args_model=ListOptimizationOptionsArgs,
            handler=lambda _args, _cancel: server.runner.list_optimization_options(),
            output_model=OptimizationOptionsOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.get_benchmark_source": ToolSpec(
            name="chehab.get_benchmark_source",
            description=(
                "Return the raw C/C++ source files (and optional Python "
                "generator) for a named benchmark under benchmarks/<name>/."
            ),
            args_model=GetBenchmarkSourceArgs,
            handler=lambda args, _cancel: server.runner.get_benchmark_source(
                benchmark=args.benchmark,
                include_generator=args.include_generator,
            ),
            output_model=GetBenchmarkSourceOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.read_repo_file": ToolSpec(
            name="chehab.read_repo_file",
            description=(
                "Read an arbitrary file under workspace_root, bounded by "
                "max_bytes (default 64 KiB, hard cap 512 KiB). Path is "
                "validated against traversal (no '..', no absolute, no drive "
                "letters) and resolved-path must remain inside workspace_root."
            ),
            args_model=ReadRepoFileArgs,
            handler=lambda args, _cancel: server.runner.read_repo_file(
                relative_path=args.relative_path,
                max_bytes=args.max_bytes,
            ),
            output_model=ReadRepoFileOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.grep": ToolSpec(
            name="chehab.grep",
            description=(
                "Repo-wide regex search over source / docs / config files. "
                "Default roots: src, benchmarks, egraphs, mcp/src. Caller "
                "may scope via `path`, filter by filename glob, and request "
                "context lines. Bounded by `limit` (<=200)."
            ),
            args_model=GrepArgs,
            handler=lambda args, _cancel: server.runner.grep(
                pattern=args.pattern,
                path=args.path,
                case_sensitive=args.case_sensitive,
                limit=args.limit,
                context_lines=args.context_lines,
                include_glob=args.include_glob,
            ),
            output_model=GrepOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.project_details": ToolSpec(
            name="chehab.project_details",
            description="Read workspace/compiler project details and build readiness summary.",
            args_model=ProjectDetailsArgs,
            handler=lambda _args, _cancel: server.runner.project_details(),
            output_model=ProjectDetailsOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.collect_diagnostics": ToolSpec(
            name="chehab.collect_diagnostics",
            description="Collect read-only diagnostics for project layout and benchmark build readiness.",
            args_model=CollectDiagnosticsArgs,
            handler=lambda args, _cancel: server.runner.collect_diagnostics(args.benchmark),
            output_model=DiagnosticsOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.symbol_lookup": ToolSpec(
            name="chehab.symbol_lookup",
            description="Search source files for a symbol and return exact match locations.",
            args_model=SymbolLookupArgs,
            handler=lambda args, _cancel: server.runner.symbol_lookup(args.symbol, args.limit),
            output_model=SymbolLookupOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.job_status": ToolSpec(
            name="chehab.job_status",
            description="Get status for a background tool call.",
            args_model=JobStatusArgs,
            handler=lambda args, _cancel: server._job_status(args.job_id),
            output_model=JobRecordOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
        "chehab.cancel_job": ToolSpec(
            name="chehab.cancel_job",
            description="Request cancellation for a background tool call.",
            args_model=CancelJobArgs,
            handler=lambda args, _cancel: server._cancel_job(args.job_id),
            output_model=CancelJobOutput,
            read_only=False,
            destructive=True,
            open_world=False,
        ),
        "chehab.get_artifact": ToolSpec(
            name="chehab.get_artifact",
            description="Read benchmark artifact (logs, metrics, generated source).",
            args_model=GetArtifactArgs,
            handler=lambda args, _cancel: server._get_artifact(args.benchmark, args.artifact),
            output_model=GetArtifactOutput,
            read_only=True,
            destructive=False,
            open_world=False,
        ),
    }


__all__ = ["build_tool_registry"]
