"""Pydantic schemas for MCP tool outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .args import StrictModel


class CommandResultOutput(StrictModel):
    command: list[str]
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    cancelled: bool


class CompileMetricsOutput(StrictModel):
    compile_time_ms: float | None = None
    depth: int | None = None
    multiplicative_depth: int | None = None


class HEMetricsOutput(StrictModel):
    execution_time_ms: float | None = None
    remaining_noise_budget: int | None = None


class ListBenchmarksOutput(StrictModel):
    benchmarks: list[str]


class ConfigureBuildOutput(StrictModel):
    build_dir: str
    result: CommandResultOutput


class BuildOutput(StrictModel):
    build_dir: str
    target: str | None = None
    result: CommandResultOutput


class GenerateIOOutput(StrictModel):
    benchmark: str
    slot_count: int
    script: str
    result: CommandResultOutput


class CompileBenchmarkOutput(StrictModel):
    benchmark: str
    result: CommandResultOutput
    metrics: CompileMetricsOutput


class BuildHEOutput(StrictModel):
    benchmark: str
    results: list[CommandResultOutput]


class RunHEOutput(StrictModel):
    benchmark: str
    result: CommandResultOutput
    metrics: HEMetricsOutput


class EgraphOptimizeOutput(StrictModel):
    input: str
    vector_width: int
    initial_ruleset: int
    result: CommandResultOutput


class RlOptimizeOutput(StrictModel):
    input: str
    output: str
    tokenizer_type: str
    optimized_expression: str | None = None
    vector_sizes: list[int]
    result: CommandResultOutput


class EgraphMetadataOutput(StrictModel):
    slot_count: int
    vector_size: int
    stop_reached: int
    egraph_iteration: int


class RunVeclangExpressionOutput(StrictModel):
    mode: str
    run_id: str
    run_root: str
    bench_dir: str
    vectorized_expression: str
    egraph_result: CommandResultOutput
    egraph_metadata: EgraphMetadataOutput
    inputs: list[str]
    codegen_result: CommandResultOutput
    he_build_results: list[CommandResultOutput]
    he_run_result: CommandResultOutput
    he_metrics: HEMetricsOutput


class RepeatedHEMetricsMeanOutput(StrictModel):
    execution_time_ms: float | None = None
    remaining_noise_budget: float | None = None


class RunVeclangExpressionRepeatedOutput(StrictModel):
    mode: str
    run_id: str
    run_root: str
    bench_dir: str
    vectorized_expression: str
    egraph_result: CommandResultOutput
    egraph_metadata: EgraphMetadataOutput
    inputs: list[str]
    codegen_result: CommandResultOutput
    he_build_results: list[CommandResultOutput]
    execution_runs: int
    he_run_results: list[CommandResultOutput]
    he_metrics_runs: list[HEMetricsOutput]
    he_metrics_mean: RepeatedHEMetricsMeanOutput


class JobRecordOutput(StrictModel):
    job_id: str
    tool_name: str
    params: dict[str, Any]
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    cancellation_requested: bool


class CancelJobOutput(JobRecordOutput):
    cancel_requested: bool


class GetArtifactOutput(StrictModel):
    benchmark: str
    artifact: str
    data: dict[str, Any] | str


class ProjectFileSummaryOutput(StrictModel):
    cpp_files: int
    python_files: int
    rust_files: int
    cmake_files: int


class BuildReadinessOutput(StrictModel):
    build_dir_exists: bool
    egraphs_dir_exists: bool
    configured_benchmarks: int
    compiled_benchmarks: int
    he_ready_benchmarks: int


class ProjectDetailsOutput(StrictModel):
    workspace_root: str
    build_dir: str
    egraphs_dir: str
    benchmarks: list[str]
    benchmark_count: int
    file_summary: ProjectFileSummaryOutput
    build_readiness: BuildReadinessOutput


class DiagnosticItemOutput(StrictModel):
    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    path: str | None = None
    benchmark: str | None = None
    suggestion: str | None = None


class DiagnosticsOutput(StrictModel):
    diagnostics: list[DiagnosticItemOutput]


class SymbolMatchOutput(StrictModel):
    path: str
    line: int
    column: int
    context: str


class SymbolLookupOutput(StrictModel):
    symbol: str
    limit: int
    has_more: bool
    matches: list[SymbolMatchOutput]


class BackgroundToolAcceptedOutput(StrictModel):
    job_id: str
    status: str
    background: bool = True


class ToolErrorOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    error: str
    tool: str


__all__ = [
    "CommandResultOutput",
    "CompileMetricsOutput",
    "HEMetricsOutput",
    "ListBenchmarksOutput",
    "ConfigureBuildOutput",
    "BuildOutput",
    "GenerateIOOutput",
    "CompileBenchmarkOutput",
    "BuildHEOutput",
    "RunHEOutput",
    "EgraphOptimizeOutput",
    "RlOptimizeOutput",
    "EgraphMetadataOutput",
    "RunVeclangExpressionOutput",
    "RepeatedHEMetricsMeanOutput",
    "RunVeclangExpressionRepeatedOutput",
    "JobRecordOutput",
    "CancelJobOutput",
    "GetArtifactOutput",
    "ProjectFileSummaryOutput",
    "BuildReadinessOutput",
    "ProjectDetailsOutput",
    "DiagnosticItemOutput",
    "DiagnosticsOutput",
    "SymbolMatchOutput",
    "SymbolLookupOutput",
    "BackgroundToolAcceptedOutput",
    "ToolErrorOutput",
]
