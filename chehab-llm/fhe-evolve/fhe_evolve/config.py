"""
Configuration handling for FHE-Evolve.

- Always full-expression generation (no diffs).
- Hash-based deduplication (no embedding / novelty LLM).
- Pluggable expression_validator_module path.
- Default language is "veclang".
"""

import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

import dacite
import yaml

if TYPE_CHECKING:
    from fhe_evolve.llm.base import LLMInterface

logger = logging.getLogger(__name__)


_ENV_VAR_PATTERN = re.compile(r"^\$\{([^}]+)\}$")


def _resolve_env_var(value: Optional[str]) -> Optional[str]:
    """Resolve ${VAR} environment variable reference in a string value."""
    if value is None:
        return None
    match = _ENV_VAR_PATTERN.match(value)
    if not match:
        return value
    var_name = match.group(1)
    env_value = os.environ.get(var_name)
    if env_value is None:
        raise ValueError(f"Environment variable {var_name} is not set")
    logger.debug("Resolved environment variable reference | variable=%s", var_name)
    return env_value


@dataclass
class LLMRandomSemanticsToolConfig:
    """Configuration for the random semantics verification tool."""

    enabled: bool = True
    trials: int = 24
    min_value: int = -16
    max_value: int = 16
    max_failures_reported: int = 3
    default_min_pass_rate: float = 1.0


@dataclass
class LLMToolsConfig:
    """Configuration for mutation-time tool-calling (agentic verification)."""

    enabled: bool = True
    max_tool_rounds: int = 3
    tool_call_timeout: Optional[float] = 20.0
    fail_open: bool = False  # If True, retry without tools on tool-related failure
    syntax_tool_enabled: bool = True
    random_semantics_tool_enabled: bool = True
    random_semantics: LLMRandomSemanticsToolConfig = field(
        default_factory=LLMRandomSemanticsToolConfig
    )


@dataclass
class LLMModelConfig:
    """Configuration for a single LLM model"""

    api_base: str = None
    api_key: Optional[str] = None
    name: str = None
    init_client: Optional[Callable] = None
    weight: float = 1.0
    system_message: Optional[str] = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int = None
    timeout: int = None
    retries: int = None
    retry_delay: int = None
    random_seed: Optional[int] = None
    reasoning_effort: Optional[str] = None
    manual_mode: Optional[bool] = None
    _manual_queue_dir: Optional[str] = None

    def __post_init__(self):
        self.api_key = _resolve_env_var(self.api_key)


@dataclass
class LLMConfig(LLMModelConfig):
    """Configuration for LLM models"""

    api_base: str = "https://api.openai.com/v1"
    system_message: Optional[str] = "system_message"
    temperature: float | None = 0.7
    top_p: float | None = None
    max_tokens: int = 4096
    timeout: int = 60
    retries: int = 3
    retry_delay: int = 5
    models: List[LLMModelConfig] = field(default_factory=list)
    evaluator_models: List[LLMModelConfig] = field(default_factory=lambda: [])
    primary_model: str = None
    primary_model_weight: float = None
    secondary_model: str = None
    secondary_model_weight: float = None
    reasoning_effort: Optional[str] = None
    manual_mode: bool = False
    tools: LLMToolsConfig = field(default_factory=LLMToolsConfig)

    def __post_init__(self):
        super().__post_init__()
        if self.primary_model:
            self.models.append(
                LLMModelConfig(name=self.primary_model, weight=self.primary_model_weight or 1.0)
            )
        if self.secondary_model:
            if self.secondary_model_weight is None or self.secondary_model_weight > 0:
                self.models.append(
                    LLMModelConfig(
                        name=self.secondary_model,
                        weight=self.secondary_model_weight if self.secondary_model_weight is not None else 0.2,
                    )
                )
        if (
            self.primary_model or self.secondary_model or self.primary_model_weight or self.secondary_model_weight
        ) and not self.models:
            raise ValueError("No LLM models configured.")
        if not self.evaluator_models:
            self.evaluator_models = self.models.copy()
        shared_config = {
            "api_base": self.api_base, "api_key": self.api_key,
            "temperature": self.temperature, "top_p": self.top_p,
            "max_tokens": self.max_tokens, "timeout": self.timeout,
            "retries": self.retries, "retry_delay": self.retry_delay,
            "random_seed": self.random_seed, "reasoning_effort": self.reasoning_effort,
            "manual_mode": self.manual_mode,
        }
        self.update_model_params(shared_config)

    def update_model_params(self, args: Dict[str, Any], overwrite: bool = False) -> None:
        for model in self.models + self.evaluator_models:
            for key, value in args.items():
                if overwrite or getattr(model, key, None) is None:
                    setattr(model, key, value)

    def rebuild_models(self) -> None:
        self.models = []
        self.evaluator_models = []
        if self.primary_model:
            self.models.append(LLMModelConfig(name=self.primary_model, weight=self.primary_model_weight or 1.0))
        if self.secondary_model and (self.secondary_model_weight is None or self.secondary_model_weight > 0):
            self.models.append(LLMModelConfig(
                name=self.secondary_model,
                weight=self.secondary_model_weight if self.secondary_model_weight is not None else 0.2,
            ))
        if not self.evaluator_models:
            self.evaluator_models = self.models.copy()
        shared = {
            "api_base": self.api_base, "api_key": self.api_key,
            "temperature": self.temperature, "top_p": self.top_p,
            "max_tokens": self.max_tokens, "timeout": self.timeout,
            "retries": self.retries, "retry_delay": self.retry_delay,
            "random_seed": self.random_seed, "reasoning_effort": self.reasoning_effort,
        }
        self.update_model_params(shared)


@dataclass
class PromptConfig:
    """Configuration for prompt generation"""

    template_dir: Optional[str] = None
    system_message: str = "system_message"
    evaluator_system_message: str = "evaluator_system_message"
    num_top_programs: int = 3
    num_diverse_programs: int = 2
    use_template_stochasticity: bool = True
    template_variations: Dict[str, List[str]] = field(default_factory=dict)
    include_artifacts: bool = True
    max_artifact_bytes: int = 20 * 1024
    artifact_security_filter: bool = True
    suggest_simplification_after_chars: Optional[int] = 2000
    include_changes_under_chars: Optional[int] = 100
    concise_implementation_max_lines: Optional[int] = 10
    comprehensive_implementation_min_lines: Optional[int] = 50
    code_length_threshold: Optional[int] = None  # deprecated


@dataclass
class DatabaseConfig:
    """Configuration for the program database.

    NOTE: Embedding-based novelty is removed. Dedup uses normalized expression hashing.

    MOQD Architecture (Multi-Objective Quality-Diversity)
    =====================================================
    The archive uses a Pareto-based cell update rule instead of a scalar
    fitness comparison.  Two concepts are separated:

    *objectives* — what we minimise (Pareto-compared within each cell):
      - ``raw_mul_depth``       : multiplicative chain length
      - ``raw_weighted_cost``   : FHE-calibrated execution cost proxy

    *feature_dimensions* (descriptors) — structural properties that define
    which cell a solution belongs to (not quality axes):
      - ``vectorization_ratio`` : vec_ops / total_ops  (scalar vs SIMD)
      - ``rotation_share``      : rotation_ops / total_ops  (data movement)

    Each cell stores a bounded Pareto front of up to *pareto_front_max_size*
    non-dominated solutions.  When the front exceeds this limit, the solution
    with the smallest NSGA-II crowding distance is evicted.

    Post-hoc filters (deployment-time, not archive-time):
      - ``post_filters`` is a placeholder dict for future criteria such as
        ``num_distinct_rotation_amounts <= K`` or ``expression_depth <= D``.
    """

    db_path: Optional[str] = None
    in_memory: bool = True
    log_prompts: bool = True
    population_size: int = 1000
    archive_size: int = 100
    num_islands: int = 5
    elite_selection_ratio: float = 0.1
    exploration_ratio: float = 0.2
    exploitation_ratio: float = 0.7
    diversity_metric: str = "edit_distance"

    # --- MOQD: objectives (minimised, Pareto-compared within each cell) ---
    objectives: List[str] = field(
        default_factory=lambda: [
            "raw_mul_depth",
            "raw_weighted_cost",
        ]
    )

    # --- MOQD: behaviour descriptors (define archive cells) ---
    feature_dimensions: List[str] = field(
        default_factory=lambda: [
            "vectorization_ratio",
            "rotation_share",
        ]
    )

    # --- MOQD: per-cell Pareto front size limit ---
    pareto_front_max_size: int = 15

    # --- MOQD: reference (nadir) point for hypervolume computation ---
    # Should be worse than any expected solution on each objective.
    # [max_expected_mul_depth, max_expected_weighted_cost]
    hypervolume_ref: List[float] = field(default_factory=lambda: [20.0, 100000.0])

    # --- Post-hoc deployment-time filters (empty for now) ---
    post_filters: Dict[str, Any] = field(default_factory=dict)

    feature_bins: Union[int, Dict[str, int]] = 10
    diversity_reference_size: int = 20
    migration_interval: int = 50
    migration_rate: float = 0.1
    random_seed: Optional[int] = 42
    artifacts_base_path: Optional[str] = None
    artifact_size_threshold: int = 32 * 1024
    cleanup_old_artifacts: bool = True
    artifact_retention_days: int = 30
    max_snapshot_artifacts: Optional[int] = 100
    # Hash-based deduplication (replaces embedding-based novelty)
    dedup_enabled: bool = True


@dataclass
class EvaluatorConfig:
    """Configuration for program evaluation"""

    timeout: int = 300
    max_retries: int = 3
    memory_limit_mb: Optional[int] = None
    cpu_limit: Optional[float] = None
    cascade_evaluation: bool = True
    cascade_thresholds: List[float] = field(default_factory=lambda: [0.5, 0.75, 0.9])
    parallel_evaluations: int = 1
    distributed: bool = False
    use_llm_feedback: bool = False
    llm_feedback_weight: float = 0.1
    enable_artifacts: bool = True
    max_artifact_storage: int = 100 * 1024 * 1024


@dataclass
class EvolutionTraceConfig:
    """Configuration for evolution trace logging"""

    enabled: bool = False
    format: str = "jsonl"
    include_code: bool = False
    include_prompts: bool = True
    output_path: Optional[str] = None
    buffer_size: int = 10
    compress: bool = False


@dataclass
class AdaptiveEvolutionConfig:
    """Configuration for adaptive evolution mechanisms (AdaEvolve + ShinkaEvolve)."""

    enabled: bool = True

    # Level 1: exploration intensity
    i_min: float = 0.10
    i_max: float = 0.70
    rho: float = 0.92
    epsilon: float = 1e-8

    # Level 2: UCB island selection
    ucb_c: float = 1.414
    stagnation_spawn_threshold: float = 0.02
    max_islands: int = 8

    # Level 3: meta-guidance
    meta_stagnation_threshold: float = 0.12
    meta_pattern_window: int = 50
    max_meta_hints: int = 3

    # Crossover
    crossover_probability: float = 0.15

    # Retry on parse/type failures
    max_retries_on_parse_fail: int = 2

    # Adaptive temperature
    temp_min: float = 0.4
    temp_max: float = 1.0

    # ShinkaEvolve offspring penalty
    offspring_penalty_enabled: bool = True
    sigmoid_lambda: float = 5.0

    # LLM-based reflection on improvements (uses evaluator_models)
    reflection_enabled: bool = True
    reflection_timeout: float = 15.0
    reflection_min_delta: float = 0.5  # Min fitness improvement to trigger reflection
    reflection_max_per_window: int = 10  # Rate limit per meta_pattern_window


@dataclass
class Config:
    """Master configuration for FHE-Evolve.

    - Always full-expression generation (no diffs).
    - Pluggable *expression_validator_module*.
    - Default language is 'veclang', file_suffix is '.vec'.
    """

    max_iterations: int = 10000
    checkpoint_interval: int = 100
    log_level: str = "INFO"
    log_dir: Optional[str] = None
    random_seed: Optional[int] = 42
    language: str = "veclang"
    file_suffix: str = ".vec"

    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    evolution_trace: EvolutionTraceConfig = field(default_factory=EvolutionTraceConfig)
    adaptive: AdaptiveEvolutionConfig = field(default_factory=AdaptiveEvolutionConfig)

    # Expression length limit
    max_expression_length: int = 50000

    # Plugin modules (paths to Python files). None => use built-in defaults.
    expression_validator_module: Optional[str] = None

    # Early stopping settings
    early_stopping_patience: Optional[int] = None
    convergence_threshold: float = 0.001
    early_stopping_metric: str = "combined_score"

    # Parallel controller settings
    max_tasks_per_child: Optional[int] = None

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        config_path = Path(path).resolve()
        logger.info("Loading config from YAML | path=%s", config_path)
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
        config = cls.from_dict(config_dict)

        if config.prompt.template_dir:
            template_path = Path(config.prompt.template_dir)
            if not template_path.is_absolute():
                config.prompt.template_dir = str((config_path.parent / template_path).resolve())

        for attr in ("expression_validator_module",):
            val = getattr(config, attr, None)
            if val:
                p = Path(val)
                if not p.is_absolute():
                    setattr(config, attr, str((config_path.parent / p).resolve()))
        logger.info(
            "Loaded config from YAML | template_dir=%s validator_module=%s",
            config.prompt.template_dir,
            config.expression_validator_module,
        )
        return config

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        removed_legacy_fields: List[str] = []
        if "llm" in config_dict:
            if "temperature" in config_dict["llm"] and config_dict["llm"]["temperature"] is None:
                del config_dict["llm"]["temperature"]
            if "top_p" in config_dict["llm"] and config_dict["llm"]["top_p"] is None:
                del config_dict["llm"]["top_p"]

        # Strip legacy fields that no longer apply
        for legacy in (
            "diff_based_evolution",
            "diff_pattern",
            "max_code_length",
            "metrics_module",
            "objective_module",
        ):
            if legacy in config_dict:
                removed_legacy_fields.append(legacy)
                config_dict.pop(legacy, None)
        db = config_dict.get("database", {})
        for legacy_db in ("embedding_model", "similarity_threshold", "novelty_llm"):
            if legacy_db in db:
                removed_legacy_fields.append(f"database.{legacy_db}")
                db.pop(legacy_db, None)

        config: Config = dacite.from_dict(
            data_class=cls,
            data=config_dict,
            config=dacite.Config(cast=[List, Union], forward_references={"LLMInterface": Any}),
        )
        if config.database.random_seed is None and config.random_seed is not None:
            config.database.random_seed = config.random_seed
        if removed_legacy_fields:
            logger.info(
                "Ignored deprecated config fields | fields=%s",
                ",".join(sorted(removed_legacy_fields)),
            )
        logger.info(
            "Config object constructed | models=%d evaluator_models=%d islands=%d workers=%d",
            len(config.llm.models),
            len(config.llm.evaluator_models),
            config.database.num_islands,
            config.evaluator.parallel_evaluations,
        )
        return config

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: Union[str, Path]) -> None:
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def load_config(config_path: Optional[Union[str, Path]] = None) -> Config:
    """Load configuration from a YAML file or use defaults"""
    if config_path and os.path.exists(config_path):
        config = Config.from_yaml(config_path)
        logger.info("Using YAML config | path=%s", config_path)
    else:
        config = Config()
        api_key = os.environ.get("OPENAI_API_KEY")
        api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
        config.llm.update_model_params({"api_key": api_key, "api_base": api_base})
        logger.info(
            "Using default config with environment overrides | api_base=%s api_key_set=%s",
            api_base,
            bool(api_key),
        )

    config.llm.update_model_params({"system_message": config.prompt.system_message})
    logger.debug(
        "Applied shared system message to model configs | system_message=%s",
        config.prompt.system_message,
    )
    return config
