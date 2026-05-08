"""Runtime settings (pydantic-settings, GRPO_ prefix).

Up to three model checkpoints are supported simultaneously:

- ``GRPO_MODEL_DIR_COT``       — CoT variant (v1)
- ``GRPO_MODEL_DIR_COT_V2``    — second-generation CoT variant
- ``GRPO_MODEL_DIR_NO_COT``    — no-CoT variant

Each is optional (leave blank or set to ``"xx"`` to skip). Configured ones
are preloaded into VRAM at startup and selectable per request via the
``variant`` field. ``GRPO_MODEL_DIR`` (singular) is accepted for backward
compatibility and, if set, is used as the v1 CoT default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ._sys_path import REPO_ROOT


def _is_placeholder(value: Optional[str]) -> bool:
    if not value:
        return True
    return value.strip().lower() in {"xx", ""}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GRPO_",
        env_file=str(Path(__file__).resolve().parents[1] / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- serving ---- #
    host: str = "0.0.0.0"
    port: int = 8100
    api_prefix: str = "/v1"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    api_token: Optional[str] = None

    # ---- variant gating ---- #
    # Explicit on/off switches. A disabled variant is completely hidden —
    # not listed in /readiness.variants, not in /v1/models, and any
    # /v1/predict or /v1/optimize request that targets it returns 503.
    # Default: all enabled (override with GRPO_ENABLE_COT=false etc).
    enable_cot: bool = True
    enable_no_cot: bool = True
    enable_cot_v2: bool = True

    # ---- model paths (each variant exposed at once when enabled) ---- #
    model_dir_cot: Optional[str] = None
    model_dir_no_cot: Optional[str] = None
    model_dir_cot_v2: Optional[str] = None
    # Legacy: if set and model_dir_cot is empty, used as the CoT path.
    model_dir: Optional[str] = None
    # Which variant is returned when a request omits `variant`. If this
    # variant is disabled, the engine falls back to the first enabled one.
    default_variant: Literal["cot", "no_cot", "cot_v2"] = "cot"

    base_model: Optional[str] = None
    tokenizer_path: Optional[str] = None
    load_in_4bit: bool = True
    torch_dtype: Optional[str] = None
    device_map: str = "auto"
    preload_on_startup: bool = True

    # ---- prompt / optimization defaults ---- #
    # NOTE: prompt_include_cot is advisory at the Settings layer; the engine
    # forces include_cot to match the variant of each request.
    prompt_action_mode: Literal["indexed", "json", "auto"] = "indexed"
    prompt_include_cot: Literal["yes", "no", "auto"] = "auto"
    max_iters: int = 5
    max_new_tokens: int = 2048
    temperature: float = 0.2
    top_p: float = 0.9
    max_actions: int = 0
    include_target_preview: bool = False
    target_preview_depth: int = 2
    target_preview_max_nodes: int = 64
    omit_expression: bool = False
    no_unconditional_identity_rules: bool = False
    shuffle_actions: bool = False
    actions_seed: int = 0

    # ---- GPU keepalive ---- #
    keepalive_enabled: bool = True
    keepalive_interval_seconds: float = 20.0
    keepalive_matmul_size: int = 1024
    nvidia_smi_log_enabled: bool = True
    nvidia_smi_log_interval_seconds: float = 30.0

    # ---- misc ---- #
    log_level: str = "INFO"
    repo_root: str = Field(default_factory=lambda: str(REPO_ROOT))

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @model_validator(mode="after")
    def _apply_legacy_model_dir(self) -> "Settings":
        if _is_placeholder(self.model_dir_cot) and not _is_placeholder(self.model_dir):
            # Fall back to legacy single-model env.
            self.model_dir_cot = self.model_dir
        # Canonicalise placeholders to None so downstream code can do a
        # simple truthiness check.
        if _is_placeholder(self.model_dir_cot):
            self.model_dir_cot = None
        if _is_placeholder(self.model_dir_no_cot):
            self.model_dir_no_cot = None
        if _is_placeholder(self.model_dir_cot_v2):
            self.model_dir_cot_v2 = None
        return self

    def enabled_variants(self) -> list[str]:
        """Variants the operator has turned on.

        A disabled variant is never loaded, never appears in /readiness or
        /v1/models, and returns 503 on targeted predict/optimize requests.
        """
        out: list[str] = []
        if self.enable_cot:
            out.append("cot")
        if self.enable_no_cot:
            out.append("no_cot")
        if self.enable_cot_v2:
            out.append("cot_v2")
        return out

    def is_enabled(self, variant: str) -> bool:
        return variant in self.enabled_variants()

    def configured_variants(self) -> list[str]:
        """Enabled variants that ALSO have a non-placeholder model_dir.

        These are the ones auto-loaded by the startup preloader.
        """
        out: list[str] = []
        if self.enable_cot and self.model_dir_cot:
            out.append("cot")
        if self.enable_no_cot and self.model_dir_no_cot:
            out.append("no_cot")
        if self.enable_cot_v2 and self.model_dir_cot_v2:
            out.append("cot_v2")
        return out


_SETTINGS: Optional[Settings] = None


def get_settings() -> Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
    return _SETTINGS


def cors_origin_list(settings: Settings) -> list[str]:
    return [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
