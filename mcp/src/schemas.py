"""Pydantic schemas for MCP tool arguments."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListBenchmarksArgs(StrictModel):
    pass


class JobControlMixin(StrictModel):
    background: bool = Field(default=False)
    timeout_seconds: float | None = Field(default=None, ge=1.0, le=86400.0)


class ConfigureBuildArgs(JobControlMixin):
    build_dir: str | None = Field(default=None, description="Build directory, relative to workspace root.")
    cmake_args: list[str] = Field(default_factory=list)


class BuildArgs(JobControlMixin):
    target: str | None = None
    jobs: int | None = Field(default=None, ge=1, le=256)
    build_dir: str | None = None


class GenerateIOArgs(JobControlMixin):
    benchmark: str
    slot_count: int = Field(ge=1, le=65536)


class CompileBenchmarkArgs(JobControlMixin):
    benchmark: str
    vectorize_code: bool = True
    slot_count: int = Field(default=4, ge=1, le=65536)
    optimization_method: Literal[0, 1] = 0
    window: int = Field(default=0, ge=0, le=4096)
    call_quantifier: bool = True
    cse: bool = True
    const_folding: bool = True


class BuildHEArgs(JobControlMixin):
    benchmark: str


class RunHEArgs(JobControlMixin):
    benchmark: str


class EgraphOptimizeArgs(JobControlMixin):
    vector_width: int = Field(ge=1, le=2048)
    initial_ruleset: int = Field(default=2, ge=0, le=256)
    input_file: str | None = None
    expression: str | None = None

    @model_validator(mode="after")
    def check_source(self) -> "EgraphOptimizeArgs":
        if not self.input_file and not self.expression:
            raise ValueError("Either input_file or expression must be provided")
        if self.input_file and self.expression:
            raise ValueError("Provide only one of input_file or expression")
        return self


class RunVeclangExpressionArgs(JobControlMixin):
    expression: str = Field(min_length=1, description="VecLang expression to execute through CHEHAB+SEAL.")
    vector_width: int = Field(default=4, ge=1, le=2048)
    initial_ruleset: int = Field(default=2, ge=0, le=256)
    input_slot_count: int = Field(default=1, ge=1, le=8192)
    default_input_value: int = Field(default=1)
    input_values: dict[str, int | list[int]] = Field(default_factory=dict)


class JobStatusArgs(StrictModel):
    job_id: str


class CancelJobArgs(StrictModel):
    job_id: str


class GetArtifactArgs(StrictModel):
    benchmark: str
    artifact: str


class ProjectDetailsArgs(StrictModel):
    pass


class CollectDiagnosticsArgs(StrictModel):
    benchmark: str | None = None


class SymbolLookupArgs(StrictModel):
    symbol: str = Field(min_length=1)
    limit: int = Field(default=20, ge=1, le=200)


class ReadResourceArgs(StrictModel):
    uri: str


class PromptGetArgs(StrictModel):
    name: str
    arguments: dict = Field(default_factory=dict)


class PromptCompileFailureArgs(StrictModel):
    benchmark: str
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""


class PromptOptimizeArgs(StrictModel):
    benchmark: str
    slot_count: int = Field(default=4, ge=1, le=65536)
    optimization_method: Literal["egraph", "rl"] = "egraph"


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
    egraph_metadata: EgraphMetadataOutput
    inputs: list[str]
    egraph_result: CommandResultOutput
    codegen_result: CommandResultOutput
    he_build_results: list[CommandResultOutput]
    he_run_result: CommandResultOutput
    he_metrics: HEMetricsOutput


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
