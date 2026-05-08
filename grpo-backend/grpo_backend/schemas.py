"""Pydantic request/response models.

The backend exposes up to THREE model variants at the same time — ``cot``
(chain-of-thought v1), ``cot_v2`` (a second-generation CoT checkpoint with a
different training setup), and ``no_cot`` (terminal-answer only). Every
request-side model carries an optional ``variant`` field; when omitted, the
server default is used. Variant also determines the prompt format — the
caller's ``prompt_include_cot`` is overridden to match the variant so
requests can't accidentally send a CoT prompt to the no-CoT model (which
would silently produce garbage).
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Variant = Literal["cot", "no_cot", "cot_v2"]


# --------------------------------------------------------------------------- #
# Shared generation / prompt knobs
# --------------------------------------------------------------------------- #


class GenerationParams(BaseModel):
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=8192)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class PromptParams(BaseModel):
    """Prompt-assembly overrides. ``prompt_include_cot`` is advisory — the
    actual value used is forced to match the request's ``variant``."""

    prompt_action_mode: Optional[Literal["indexed", "json", "auto"]] = None
    prompt_include_cot: Optional[Literal["yes", "no", "auto"]] = None
    max_actions: Optional[int] = Field(default=None, ge=0)
    actions_seed: Optional[int] = None
    shuffle_actions: Optional[bool] = None
    no_unconditional_identity_rules: Optional[bool] = None
    include_target_preview: Optional[bool] = None
    target_preview_depth: Optional[int] = Field(default=None, ge=0)
    target_preview_max_nodes: Optional[int] = Field(default=None, ge=1)
    omit_expression: Optional[bool] = None


# --------------------------------------------------------------------------- #
# /v1/predict
# --------------------------------------------------------------------------- #


class PredictRequest(BaseModel):
    expression: str = Field(..., description="Input s-expression. IDs auto-assigned if absent.")
    variant: Optional[Variant] = Field(
        default=None,
        description="Which loaded model to use. Omit for server default.",
    )
    generation: Optional[GenerationParams] = None
    prompt: Optional[PromptParams] = None
    apply_action: bool = Field(
        default=False,
        description=(
            "If true, apply the parsed action once and return the resulting "
            "expression + cost delta."
        ),
    )


class ParsedAction(BaseModel):
    rule: str
    target_id: int
    direction: Literal["forward", "backward"]


class PredictResponse(BaseModel):
    variant: Variant
    expression: str
    prompt_action_mode: Literal["indexed", "json"]
    prompt_include_cot: bool
    raw_output: str
    parsed_action: Optional[ParsedAction] = None
    parsed_action_index: Optional[int] = None
    applied: Optional[bool] = None
    new_expression: Optional[str] = None
    cost_before: Optional[float] = None
    cost_after: Optional[float] = None
    generate_seconds: float
    tokens_generated: int


# --------------------------------------------------------------------------- #
# /v1/optimize
# --------------------------------------------------------------------------- #


class OptimizeRequest(BaseModel):
    expression: str
    variant: Optional[Variant] = None
    max_iters: Optional[int] = Field(default=None, ge=1, le=200)
    generation: Optional[GenerationParams] = None
    prompt: Optional[PromptParams] = None
    include_prompts: bool = False
    include_raw_output: bool = False


class OptimizeStep(BaseModel):
    step: int
    rule: str
    target_id: int
    direction: str
    expr_before: str
    expr_after: str
    cost_before: Optional[float] = None
    cost_after: Optional[float] = None
    prompt: Optional[str] = None
    raw_output: Optional[str] = None
    parsed_action_index: Optional[int] = None
    generate_seconds: Optional[float] = None


class OptimizeResponse(BaseModel):
    variant: Variant
    prompt_include_cot: bool
    initial_expression: str
    final_expression: str
    initial_cost: Optional[float] = None
    final_cost: Optional[float] = None
    cost_delta: Optional[float] = None
    steps_taken: int
    stopped_reason: str
    steps: list[OptimizeStep]
    total_seconds: float


# --------------------------------------------------------------------------- #
# /v1/models
# --------------------------------------------------------------------------- #


class ModelInfo(BaseModel):
    variant: Variant
    model_dir: str
    base_model: Optional[str] = None
    tokenizer_path: Optional[str] = None
    is_adapter: bool
    load_in_4bit: bool
    torch_dtype: Optional[str] = None
    device_map: str
    device: str
    dtype: str
    loaded: bool
    load_seconds: Optional[float] = None
    chat_template_source: Literal["tokenizer", "fallback_qwen"]


class LoadRequest(BaseModel):
    variant: Variant = Field(..., description="Which slot to load into: 'cot', 'cot_v2', or 'no_cot'.")
    model_dir: Optional[str] = Field(
        default=None,
        description="Path or 'auto'. Defaults to GRPO_MODEL_DIR_{VARIANT}.",
    )
    base_model: Optional[str] = None
    tokenizer_path: Optional[str] = None
    load_in_4bit: Optional[bool] = None
    torch_dtype: Optional[str] = None
    device_map: Optional[str] = None
    force: bool = False


# --------------------------------------------------------------------------- #
# /health, /readiness
# --------------------------------------------------------------------------- #


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    cuda_available: bool
    cuda_device_count: int
    repo_root: str


class VariantReadiness(BaseModel):
    variant: Variant
    loaded: bool
    model_dir: Optional[str] = None


class ReadinessResponse(BaseModel):
    ready: bool
    default_variant: Variant
    variants: list[VariantReadiness]
    keepalive_running: bool
    gpu_utilization_percent: Optional[int] = None
    gpu_memory_mib: Optional[int] = None
    last_heartbeat_unix: Optional[float] = None


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[Any] = None
