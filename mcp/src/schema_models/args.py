"""Pydantic schemas for MCP tool and prompt arguments."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from constants import ALLOWED_ARTIFACTS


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


class RlOptimizeArgs(JobControlMixin):
    input_file: str | None = None
    expression: str | None = None
    tokenizer_type: Literal["dynamic", "bpe"] = "dynamic"

    @model_validator(mode="after")
    def check_source(self) -> "RlOptimizeArgs":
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


class RunVeclangExpressionRepeatedArgs(JobControlMixin):
    expression: str = Field(min_length=1, description="VecLang expression to execute through CHEHAB+SEAL repeatedly.")
    vector_width: int = Field(default=4, ge=1, le=2048)
    initial_ruleset: int = Field(default=2, ge=0, le=256)
    input_slot_count: int = Field(default=1, ge=1, le=8192)
    default_input_value: int = Field(default=1)
    input_values: dict[str, int | list[int]] = Field(default_factory=dict)
    execution_runs: int = Field(default=10, ge=2, le=200)


class VecLangParseCheckArgs(StrictModel):
    expression: str = Field(min_length=1, description="VecLang S-expression to syntax-check.")


class ListOptimizationOptionsArgs(StrictModel):
    pass


class GetBenchmarkSourceArgs(StrictModel):
    benchmark: str
    include_generator: bool = Field(
        default=True,
        description="Include the generator .py script if present under benchmarks/<name>/.",
    )


class JobStatusArgs(StrictModel):
    job_id: str


class CancelJobArgs(StrictModel):
    job_id: str


class GetArtifactArgs(StrictModel):
    benchmark: str
    artifact: str

    @field_validator("artifact")
    @classmethod
    def validate_artifact(cls, v: str) -> str:
        if v not in ALLOWED_ARTIFACTS:
            raise ValueError(f"Unknown artifact {v!r}. Allowed: {sorted(ALLOWED_ARTIFACTS)}")
        return v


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


__all__ = [
    "StrictModel",
    "ListBenchmarksArgs",
    "JobControlMixin",
    "ConfigureBuildArgs",
    "BuildArgs",
    "GenerateIOArgs",
    "CompileBenchmarkArgs",
    "BuildHEArgs",
    "RunHEArgs",
    "EgraphOptimizeArgs",
    "RlOptimizeArgs",
    "RunVeclangExpressionArgs",
    "RunVeclangExpressionRepeatedArgs",
    "VecLangParseCheckArgs",
    "ListOptimizationOptionsArgs",
    "GetBenchmarkSourceArgs",
    "JobStatusArgs",
    "CancelJobArgs",
    "GetArtifactArgs",
    "ProjectDetailsArgs",
    "CollectDiagnosticsArgs",
    "SymbolLookupArgs",
    "ReadResourceArgs",
    "PromptGetArgs",
    "PromptCompileFailureArgs",
    "PromptOptimizeArgs",
]
