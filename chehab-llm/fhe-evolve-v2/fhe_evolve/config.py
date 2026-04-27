"""Configuration handling for FHE-Evolve.

This module is the single source of truth for every tunable knob exposed to
users of the FHE-Evolve evolutionary compiler.  It defines a layered set of
``@dataclass`` containers (``Config`` at the root, with nested ``LLMConfig``,
``PromptConfig``, ``DatabaseConfig``, ``EvaluatorConfig``,
``EvolutionTraceConfig`` and ``AdaptiveEvolutionConfig``)
and the YAML/dict loaders that hydrate them.

Design contracts honoured by this module:

* **Full-expression generation only** — diff/patch-style mutations were
  removed in v2; legacy fields like ``diff_pattern`` / ``max_code_length``
  are silently dropped during loading for backwards-compatibility with old
  YAML files.
* **Hash-based deduplication** — embedding/novelty-LLM features were
  retired; legacy ``database.embedding_model`` / ``similarity_threshold`` /
  ``novelty_llm`` fields are also silently dropped.
* **Pluggable** ``expression_validator_module`` — users may point at a
  Python file that supplies the syntax/semantics validator; relative paths
  are resolved against the YAML file's directory.
* **Default language** is ``veclang`` (FHE vector DSL) with file suffix
  ``.vec``.

Loaders perform two pieces of magic worth flagging:

1. ``${VAR}`` environment-variable substitution for ``api_key`` (and any
   future opt-in field that calls :func:`_resolve_env_var`).
2. Path normalisation for ``prompt.template_dir`` and
   ``expression_validator_module`` so YAML configs can use short
   relative paths.

Called by:
    * ``fhe_evolve.cli`` — entry point parses CLI args then calls
      :func:`load_config`.
    * ``fhe_evolve.api`` — programmatic ``run_fhe_evolve(...)`` accepts a
      YAML path which is forwarded to :func:`load_config`.
    * Many tests under ``tests/`` build :class:`Config` instances directly
      (see ``tests/test_*config*.py`` and ``tests/test_fhe_evolve.py``).
"""

import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

import dacite
import yaml

from fhe_evolve.skill_memory.config import SkillMemoryConfig

# ``LLMInterface`` is only imported for type-checker visibility — importing
# it eagerly would create a circular dependency between ``fhe_evolve.config``
# and ``fhe_evolve.llm.base`` because the LLM stack itself needs ``LLMConfig``.
if TYPE_CHECKING:
    from fhe_evolve.llm.base import LLMInterface

# Module-level logger.  All log lines emitted from this file flow through
# the standard ``logging`` machinery so the controller can capture them in
# the run's log directory.
logger = logging.getLogger(__name__)


# Regex for the ``${VAR_NAME}`` syntax used to indirect API keys through
# environment variables.  The pattern intentionally requires the *entire*
# string to be a single placeholder (no partial substitution / no chaining).
_ENV_VAR_PATTERN = re.compile(r"^\$\{([^}]+)\}$")


def _resolve_env_var(value: Optional[str]) -> Optional[str]:
    """Resolve a ``${VAR}`` environment-variable reference.

    The function is a tiny security/ergonomics helper used so users can
    keep secrets out of YAML files: writing ``api_key: "${OPENAI_API_KEY}"``
    causes the runtime to substitute the literal value of the
    ``OPENAI_API_KEY`` environment variable at load time.

    Behaviour matrix:
        * ``value is None``                                   -> returns ``None``
        * ``value`` does not match ``^\\$\\{NAME\\}$`` exactly -> returned verbatim
        * ``value`` matches but ``os.environ`` lacks the var  -> raises ``ValueError``
        * otherwise                                            -> returns the env-var value

    Args:
        value: Raw string from the parsed YAML/dict, or ``None``.

    Returns:
        The resolved string, the original string, or ``None`` (see matrix
        above).

    Raises:
        ValueError: If ``value`` is a ``${VAR}`` placeholder and ``VAR`` is
            not set in ``os.environ``.

    Called by:
        * :meth:`LLMModelConfig.__post_init__` — applies to ``api_key``.
        * ``tests/test_api_key_from_env.py`` — direct unit-test calls.

    Calls:
        * :func:`re.Pattern.match` (compiled at module load).
        * :func:`os.environ.get`.
    """
    # Preserve None so callers can keep using truthy/None checks downstream.
    if value is None:
        return None
    match = _ENV_VAR_PATTERN.match(value)
    if not match:
        # Not a placeholder — caller passed a literal secret or a normal
        # string field; just hand it back untouched.
        return value
    var_name = match.group(1)
    env_value = os.environ.get(var_name)
    if env_value is None:
        # Hard-fail rather than silently leaking ``None`` into the LLM
        # client where it would yield a confusing 401 later.
        raise ValueError(f"Environment variable {var_name} is not set")
    logger.debug("Resolved environment variable reference | variable=%s", var_name)
    return env_value


@dataclass
class LLMRandomSemanticsToolConfig:
    """Configuration for the random-semantics verification tool.

    The "random semantics" tool is a mutation-time agentic verifier that
    plugs random integer assignments into both the parent and child
    expressions and checks that they evaluate to the same value.  It is
    one of two tools the LLM can call mid-generation (the other being
    syntax/type checking).  These settings control how aggressive that
    sampling is.

    Attributes:
        enabled: Master on/off switch for the random-semantics tool.
        trials: Number of random test cases generated per invocation.
            Higher = stronger empirical equivalence check but more CPU.
        min_value: Minimum random integer assigned to free variables.
        max_value: Maximum random integer assigned to free variables.
        max_failures_reported: Cap on how many counter-examples are echoed
            back to the LLM (keeps the prompt budget bounded).
        default_min_pass_rate: Fraction of trials that must pass for the
            mutation to be accepted; ``1.0`` means strict equivalence.
    """

    enabled: bool = True
    trials: int = 24
    min_value: int = -16
    max_value: int = 16
    max_failures_reported: int = 3
    default_min_pass_rate: float = 1.0


@dataclass
class LLMToolsConfig:
    """Configuration for mutation-time tool-calling (agentic verification).

    Wraps the suite of self-verification tools the LLM can invoke while
    drafting a mutation.  Tools provide compile/runtime feedback before
    the candidate ever reaches the evaluator, raising the success rate of
    each LLM call.

    Attributes:
        enabled: Master switch — disables every tool when ``False``.
        max_tool_rounds: Maximum number of tool-call rounds per LLM
            generation; prevents runaway loops.
        tool_call_timeout: Per-tool timeout in seconds (``None`` = no cap).
        fail_open: When ``True``, on a tool-related failure the system
            retries without tools rather than aborting.  Default ``False``
            preserves correctness over throughput.
        syntax_tool_enabled: Toggle for the parse + type-check + variable
            safety tool.
        random_semantics_tool_enabled: Toggle for randomized equivalence
            testing.
        max_n_for_tools: Tool-calling is reserved for low-fanout
            iterations (``n_candidates ≤ max_n_for_tools``). When the
            adaptive controller asks for more candidates than this
            threshold, the worker drops the ``tools`` parameter and uses
            the batched ``n=N`` API path instead — trading per-candidate
            self-verification for one cheap LLM call. Post-generation
            validation (syntax + evaluator) still runs on every
            candidate. Default 2 means ``N=1, 2`` get tools; ``N=3, 4``
            do not.
        random_semantics: Nested config controlling the random-semantics
            tool's sampling parameters.
    """

    enabled: bool = True
    max_tool_rounds: int = 3
    tool_call_timeout: Optional[float] = 20.0
    fail_open: bool = False  # If True, retry without tools on tool-related failure
    syntax_tool_enabled: bool = True
    random_semantics_tool_enabled: bool = True
    # Threshold above which tools are dropped in favour of batched n=N.
    # Default 2 — tools available for N=1,2; disabled for N=3,4.
    max_n_for_tools: int = 2
    random_semantics: LLMRandomSemanticsToolConfig = field(
        default_factory=LLMRandomSemanticsToolConfig
    )


@dataclass
class LLMModelConfig:
    """Configuration for a single LLM model.

    One :class:`LLMModelConfig` describes a single model endpoint that the
    ensemble can sample.  Multiple instances live inside :class:`LLMConfig`
    (``models`` for mutation, ``evaluator_models`` for evaluator/reflection
    calls) and are randomly sampled with weights at each generation.

    Attributes:
        api_base: Base URL of the OpenAI-compatible HTTP endpoint.
            Inherits from the parent :class:`LLMConfig` if unset.
        api_key: API token.  ``${VAR}`` placeholders are resolved against
            ``os.environ`` in :meth:`__post_init__`.
        name: Provider-specific model identifier (e.g. ``"gpt-4o-mini"``,
            ``"gemini-2.0-flash"``).
        init_client: Optional callable injection point used by tests / custom
            transports to override the default HTTP client.
        weight: Ensemble sampling weight; relative to siblings in
            ``models``/``evaluator_models``.  ``1.0`` = uniform when alone.
        system_message: Per-model system prompt override.  Falls back to
            ``LLMConfig.system_message`` if ``None``.
        temperature: Sampling temperature (``0.0``-``2.0``); ``None`` =
            inherit.
        top_p: Nucleus sampling threshold; ``None`` = inherit.
        max_tokens: Max generation tokens for completions.
        timeout: HTTP request timeout in seconds.
        retries: Number of retries on transient failures.
        retry_delay: Seconds slept between retries.
        random_seed: Provider-side determinism seed (e.g. OpenAI's
            ``seed``); ``None`` = unseeded.
        reasoning_effort: Optional ``"low"``/``"medium"``/``"high"`` knob
            for reasoning models (e.g. o-series); ``None`` if unsupported.
        manual_mode: When ``True``, route requests through a file-system
            queue instead of an HTTP API (used for human-in-the-loop runs
            and offline LLM proxies).
        _manual_queue_dir: Internal — directory path used by manual mode.
            Underscored to mark it as not user-facing.
    """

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
        """Resolve ``${VAR}`` env-var placeholders in ``api_key``.

        Runs automatically after dataclass construction.  No-ops for keys
        that are literal strings or ``None``.

        Called by:
            * Python dataclass machinery — fires once per construction.
            * :meth:`LLMConfig.__post_init__` (via ``super().__post_init__``)
              for the top-level :class:`LLMConfig` instance.

        Calls:
            :func:`_resolve_env_var`.
        """
        self.api_key = _resolve_env_var(self.api_key)


@dataclass
class LLMConfig(LLMModelConfig):
    """Top-level LLM configuration aggregating ensemble + tools.

    Inherits from :class:`LLMModelConfig` because the top-level block
    doubles as a "default" model spec — fields like ``temperature`` and
    ``max_tokens`` set here propagate down to children that left those
    fields ``None``.

    Five pools of models are tracked:

    * ``models`` — sampled at mutation/crossover time to draft programs.
    * ``evaluator_models`` — fallback pool for LLM-judge / reflection /
      stagnation / guidance calls (defaults to a copy of ``models`` if
      not specified).
    * ``reflection_models`` — optional override for the per-promotion
      reflection engine. Falls back to ``evaluator_models`` when empty.
    * ``stagnation_models`` — optional override for the rare strategic
      stagnation diagnosis. Falls back to ``evaluator_models``.
    * ``guidance_models`` — optional override for the rare breakthrough
      guidance call. Falls back to ``evaluator_models``.

    Each role-specific list is empty by default so old YAMLs that only
    set ``evaluator_models`` keep behaving identically.

    For a tiny YAML, two convenience aliases are accepted:

    * ``primary_model`` (+ ``primary_model_weight``)
    * ``secondary_model`` (+ ``secondary_model_weight``)

    These are expanded into ``LLMModelConfig`` entries inside the
    ``models`` list during ``__post_init__``.

    Attributes:
        api_base: Default endpoint URL for child models that lack one.
        system_message: Default system prompt; the controller usually
            overrides this with :class:`PromptConfig.system_message`.
        temperature: Default sampling temperature (``0.7``).
        top_p: Default nucleus-sampling threshold (``None`` = unset).
        max_tokens: Default token cap.
        timeout: Default HTTP timeout (seconds).
        retries: Default retry count for transient failures.
        retry_delay: Default seconds slept between retries.
        models: Ensemble used to draft mutations.
        evaluator_models: Default ensemble used for evaluator-style
            calls (reflection / stagnation / guidance) when no
            role-specific list is set. Mirrors ``models`` if empty.
        reflection_models: Optional override pool for the per-promotion
            reflection engine. Empty list = inherit ``evaluator_models``.
        stagnation_models: Optional override pool for the strategic
            stagnation-diagnosis engine. Empty list = inherit
            ``evaluator_models``.
        guidance_models: Optional override pool for the breakthrough
            guidance generator. Empty list = inherit ``evaluator_models``.
        primary_model: Convenience alias — name of the dominant model.
        primary_model_weight: Sampling weight for ``primary_model``.
        secondary_model: Convenience alias — name of the fallback model.
        secondary_model_weight: Sampling weight for ``secondary_model``;
            zero (and not-None) means *do not* register it.
        reasoning_effort: Default reasoning-effort for reasoning models.
        manual_mode: If ``True``, route every model through the manual
            (file-queue) transport.
        tools: Mutation-time tool-calling configuration.
    """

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
    # Role-specific override pools. Empty list = inherit evaluator_models
    # at the use site (process_parallel reads ``X_models or evaluator_models``).
    reflection_models: List[LLMModelConfig] = field(default_factory=list)
    stagnation_models: List[LLMModelConfig] = field(default_factory=list)
    guidance_models: List[LLMModelConfig] = field(default_factory=list)
    primary_model: str = None
    primary_model_weight: float = None
    secondary_model: str = None
    secondary_model_weight: float = None
    reasoning_effort: Optional[str] = None
    manual_mode: bool = False
    tools: LLMToolsConfig = field(default_factory=LLMToolsConfig)

    def __post_init__(self):
        """Expand primary/secondary aliases and propagate shared defaults.

        Steps:
            1. Run :meth:`LLMModelConfig.__post_init__` to resolve
               ``${VAR}`` in ``api_key``.
            2. Expand ``primary_model`` / ``secondary_model`` aliases into
               ``models`` entries (skipping zero-weighted secondaries).
            3. Validate that *some* model exists if any alias was set.
            4. Default ``evaluator_models`` to a copy of ``models``.
            5. Push shared defaults (api_base, temperature, ...) into every
               child whose field is still ``None`` via
               :meth:`update_model_params`.

        Raises:
            ValueError: If aliases were given but none produced a model
                entry (e.g. only weights without names).

        Called by:
            * Dataclass machinery on construction.
            * :class:`Config.from_dict` indirectly through ``dacite``.

        Calls:
            * :meth:`LLMModelConfig.__post_init__` (super).
            * :meth:`update_model_params`.
        """
        super().__post_init__()
        # Alias expansion: ``primary_model: "gpt-4"`` becomes a single
        # ``LLMModelConfig(name="gpt-4", weight=primary_model_weight or 1.0)``
        # appended to ``models``.  This keeps simple YAMLs concise.
        if self.primary_model:
            self.models.append(
                LLMModelConfig(name=self.primary_model, weight=self.primary_model_weight or 1.0)
            )
        if self.secondary_model:
            # An explicit ``secondary_model_weight: 0`` disables the
            # secondary entirely (handy for ablations).
            if self.secondary_model_weight is None or self.secondary_model_weight > 0:
                self.models.append(
                    LLMModelConfig(
                        name=self.secondary_model,
                        weight=self.secondary_model_weight if self.secondary_model_weight is not None else 0.2,
                    )
                )
        # If the user supplied alias-related fields but the resulting list
        # is empty, fail fast — silent fall-through would later surface as
        # a confusing "no models" error deep inside the ensemble.
        if (
            self.primary_model or self.secondary_model or self.primary_model_weight or self.secondary_model_weight
        ) and not self.models:
            raise ValueError("No LLM models configured.")
        # Default ``evaluator_models`` mirror ``models`` so configs that
        # don't care about a separate judge pool just work.
        if not self.evaluator_models:
            self.evaluator_models = self.models.copy()
        # Build the shared-defaults dict pushed into children.  Note:
        # ``manual_mode`` is included here but omitted from
        # :meth:`rebuild_models` (CLI overrides should not flip the
        # transport).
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
        """Propagate shared parameters into every nested model config.

        Iterates over the union ``models + evaluator_models`` and sets the
        given keys on each ``LLMModelConfig`` instance.  By default only
        fills in *missing* values (``None``); pass ``overwrite=True`` to
        force-override.

        Args:
            args: Mapping of attribute name to value.
            overwrite: If ``True``, replace existing values; otherwise
                leave non-``None`` fields untouched.

        Returns:
            None — mutates the model instances in place.

        Called by:
            * :meth:`LLMConfig.__post_init__`.
            * :meth:`LLMConfig.rebuild_models`.
            * :func:`load_config` (for ``api_key``/``api_base``/system_message
              defaults from environment and prompt config).

        Calls:
            * Built-in ``getattr`` / ``setattr``.
        """
        for model in (
            self.models
            + self.evaluator_models
            + self.reflection_models
            + self.stagnation_models
            + self.guidance_models
        ):
            for key, value in args.items():
                if overwrite or getattr(model, key, None) is None:
                    setattr(model, key, value)

    def rebuild_models(self) -> None:
        """Discard ``models``/``evaluator_models`` and rebuild from aliases.

        Used by the CLI when ``--model``/``--secondary-model`` flags are
        passed: those flags overwrite ``primary_model`` /
        ``secondary_model`` then call this method to regenerate the
        ensemble lists from scratch.  Differs from :meth:`__post_init__`
        in that it skips ``manual_mode`` propagation (the CLI doesn't
        change transports).

        Returns:
            None — mutates ``self`` in place.

        Called by:
            * :func:`fhe_evolve.cli` when ``--model`` is supplied.
            * Many tests under ``tests/test_cli_model_override.py``.

        Calls:
            * :meth:`update_model_params`.
        """
        # Wipe all pools so previous entries don't linger.
        self.models = []
        self.evaluator_models = []
        self.reflection_models = []
        self.stagnation_models = []
        self.guidance_models = []
        if self.primary_model:
            self.models.append(LLMModelConfig(name=self.primary_model, weight=self.primary_model_weight or 1.0))
        if self.secondary_model and (self.secondary_model_weight is None or self.secondary_model_weight > 0):
            self.models.append(LLMModelConfig(
                name=self.secondary_model,
                weight=self.secondary_model_weight if self.secondary_model_weight is not None else 0.2,
            ))
        # Mirror ``models`` into ``evaluator_models`` if the user didn't
        # specify a separate judge pool.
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
    """Configuration for prompt generation.

    The prompt layer assembles the LLM context window from templates +
    program samples drawn from the database.  This dataclass controls
    *which* templates, *how many* samples of each kind, and
    *post-processing* such as stochastic phrase substitution.

    Attributes:
        template_dir: Directory holding ``.txt`` / ``.json`` templates.
            Resolved relative to the YAML file's directory by
            :meth:`Config.from_yaml`.  ``None`` falls back to built-in
            defaults.
        system_message: System prompt used for mutation calls.
        evaluator_system_message: System prompt used for evaluator/LLM
            judge calls.
        num_top_programs: How many top-fitness programs to include in the
            "good examples" section of the prompt.
        num_diverse_programs: How many MAP-Elites diverse programs to
            include in the "structurally different examples" section.
        use_template_stochasticity: When ``True``, randomly pick from
            ``template_variations`` to vary the prompt across calls.
        template_variations: Map of slot name -> list of phrase
            alternatives sampled when ``use_template_stochasticity``.
        include_artifacts: Whether evaluator artifacts (logs, IR, etc.)
            are injected into prompts.
        max_artifact_bytes: Hard cap on artifact bytes in the prompt;
            larger artifacts are truncated.
        artifact_security_filter: When ``True``, scrub artifacts for
            secrets / paths before inclusion.
        suggest_simplification_after_chars: If a program exceeds this
            many characters, the prompt nudges the LLM toward simpler
            forms.  ``None`` disables.
        include_changes_under_chars: Threshold below which a "diff
            summary" is shown alongside the new program.  ``None``
            disables.
        concise_implementation_max_lines: Threshold tagging programs as
            "concise" in prompt metadata.
        comprehensive_implementation_min_lines: Threshold tagging
            programs as "comprehensive" in prompt metadata.
        mode_slot_counts: Per-mode slot table — see attribute comment
            below for the full schema.
    """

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

    # --- Mode-aware prompt slot tables (3d + crossover redesign) ---------
    # Per-mode counts for ``top``/``diverse``/``inspirations``/``failed``
    # slots. Mode names match the four-way dispatch from
    # :meth:`AdaptiveController.select_mode` (``exploit`` /
    # ``crossover_exploit`` / ``explore`` / ``crossover_explore``).
    #
    # Hard cap: at most 3 full code blocks per prompt (parent + 2 others).
    # The ``failed`` count drives the truncated-code section which does
    # NOT count toward the full-code cap (each failure is hard-capped at
    # 800 chars in :func:`_format_failed_children_section`).
    #
    # Defaults reflect the explore/exploit dial within that 3-code budget:
    #   * exploit  → 2 elite anchors + 3 truncated failures (refinement
    #     needs structural anchors plus avoidance signal).
    #   * explore  → 1 diverse + 1 inspiration + 1 truncated failure
    #     (synthesis from a structurally distant pair, minimal noise).
    #
    # Crossover variants share the base mode's slot table but the
    # rendering path additionally clamps ``inspirations`` to ≤2 and
    # zeroes ``diverse`` / ``failed`` for explore-crossover, since P2
    # already provides structural diversity.
    mode_slot_counts: Dict[str, Dict[str, int]] = field(
        default_factory=lambda: {
            "exploit": {"top": 2, "diverse": 0, "inspirations": 0, "failed": 3},
            "explore": {"top": 0, "diverse": 1, "inspirations": 1, "failed": 1},
        }
    )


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

    Attributes:
        db_path: Filesystem path for persistent SQLite storage; ``None``
            (with ``in_memory=True``) keeps everything ephemeral.
        in_memory: When ``True``, database lives only in RAM (faster but
            no checkpoints).
        log_prompts: When ``True``, every LLM prompt/response is recorded
            to disk for audit & debugging.
        population_size: Total number of programs retained across all
            islands (oldest evicted when exceeded).
        archive_size: Maximum number of cells in the global MAP-Elites
            archive.
        num_islands: Number of parallel sub-populations (island model).
            Higher = more diversity, slower convergence.
        elite_selection_ratio: Fraction of inspirations drawn from elites
            (top archive cells) inside :meth:`_sample_inspirations`.
    """

    db_path: Optional[str] = None
    in_memory: bool = True
    log_prompts: bool = True
    population_size: int = 1000
    archive_size: int = 100
    num_islands: int = 5
    elite_selection_ratio: float = 0.1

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

    # When True, replace ``hypervolume_ref`` at startup with a value
    # derived from the reference program's metrics:
    #   ref = [raw_mul_depth * factors[0], raw_weighted_cost * factors[1]]
    # This rescales the HV nadir to the actual benchmark, so hypervolume
    # numbers remain comparable across runs with very different cost
    # ranges (otherwise the static [20, 100000] either saturates HV or
    # leaves all programs cramped near zero).  The override only happens
    # once, before the seed is added; downstream code keeps reading
    # ``self.config.hypervolume_ref`` exactly as before.
    hypervolume_ref_auto: bool = False
    hypervolume_ref_auto_factors: List[float] = field(
        default_factory=lambda: [1.5, 2.0]
    )

    # Number of bins per feature dimension.  Either a single int applied
    # to every dimension, or a dict mapping dimension name -> bin count
    # for non-uniform discretisation.  More bins = finer-grained archive
    # cells but harder to fill.
    feature_bins: Union[int, Dict[str, int]] = 10
    # Sample size used by edit-distance diversity calculations against
    # the reference set (cap on per-call O(N*M) work).
    diversity_reference_size: int = 20
    # Migration cadence (in generations) between islands; lower = more
    # cross-pollination, higher = more independent evolution.
    migration_interval: int = 50
    # Fraction of an island's top programs migrated each interval.
    migration_rate: float = 0.1
    # Seed for deterministic island assignment + sampling (``None`` =
    # OS entropy).  Falls back to top-level ``Config.random_seed``.
    random_seed: Optional[int] = 42
    # Base directory for artifact storage (logs, IR dumps, traces).
    # ``None`` = derive from log_dir / db_path.
    artifacts_base_path: Optional[str] = None
    # Inline-vs-file threshold for artifact persistence: payloads under
    # this size are stored inline in the DB row, larger ones spill to
    # ``artifacts_base_path`` to keep the SQLite file lean.
    artifact_size_threshold: int = 32 * 1024
    # Whether to garbage-collect old artifacts during checkpoints.
    cleanup_old_artifacts: bool = True
    # Retention horizon (days) before old artifacts are eligible for GC.
    artifact_retention_days: int = 30
    # Cap on artifacts retained per snapshot file (prevents runaway
    # disk usage on long runs).  ``None`` = unbounded.
    max_snapshot_artifacts: Optional[int] = 100
    # Hash-based deduplication (replaces embedding-based novelty)
    dedup_enabled: bool = True

    # Debug-only flag: when True, ``add_with_status`` periodically
    # recomputes the MOQD score from scratch via
    # :meth:`_compute_moqd_score` and asserts it agrees with the
    # incremental ``self.moqd_score`` cache. This catches drift between
    # the incremental hooks and the canonical formula at the cost of an
    # O(all_cells × front_size) sweep — never enable in production
    # runs. Useful when adding new code paths that touch
    # ``island_cell_hvs`` to confirm the increment math is correct.
    debug_moqd_verification: bool = False
    # When ``debug_moqd_verification`` is True, run the assertion every
    # ``debug_moqd_verification_period`` accepted inserts. Smaller =
    # tighter coverage; larger = lower overhead. 50 is a sane default
    # for development.
    debug_moqd_verification_period: int = 50

    # --- Phase 1: structural-distance inspiration selection (v2) ---
    # "random":     legacy behaviour — random.sample over non-elite pool.
    # "structural": greedy max-min op-count distance from (parent ∪ already-picked)
    #               to force the LLM to see inspirations outside the current basin.
    # Fallback:     "structural" silently degrades to "random" for candidates whose
    #               operation_counts are missing (safe for unit tests and legacy data).
    inspiration_selection_mode: str = "structural"


@dataclass
class EvaluatorConfig:
    """Configuration for program evaluation.

    The evaluator runs candidate VecLang programs through the FHE metric
    pipeline (mul-depth, weighted-cost, vectorization ratio, ...).  This
    config governs *resource budgets* and *staging behaviour* but **not**
    the metric definitions themselves (those live in
    ``fhe_evolve.utils.metric``).

    Attributes:
        timeout: Per-program evaluation timeout in seconds.
        max_retries: Number of retries on transient evaluator errors
            (e.g. flaky subprocess crashes).
        parallel_evaluations: Number of evaluator workers (process pool).
        enable_artifacts: Whether to persist evaluator artifacts (IR
            dumps, traces) to disk.
    """

    timeout: int = 300
    max_retries: int = 3
    parallel_evaluations: int = 1
    enable_artifacts: bool = True


@dataclass
class EvolutionTraceConfig:
    """Configuration for evolution trace logging.

    The trace is a structured per-iteration log capturing parent/child
    pairs, fitness deltas, and (optionally) raw code & prompts.  Used for
    post-hoc analysis, plotting, and reproducibility.

    Attributes:
        enabled: Master on/off for trace emission.
        format: Output format; currently only ``"jsonl"`` is supported.
        include_code: When ``True``, embed parent + child VecLang
            expressions in each trace record (significantly larger files).
        include_prompts: When ``True``, embed the full LLM prompt that
            produced each child.
        output_path: File path for the trace stream.  ``None`` defaults
            to a path under ``log_dir``.
        buffer_size: Number of records buffered before flushing to disk.
        compress: When ``True``, gzip the trace file.
    """

    enabled: bool = False
    format: str = "jsonl"
    include_code: bool = False
    include_prompts: bool = True
    output_path: Optional[str] = None
    buffer_size: int = 10
    compress: bool = False


@dataclass
class AdaptiveEvolutionConfig:
    """Configuration for adaptive evolution mechanisms (AdaEvolve + ShinkaEvolve).

    Three layered adaptive loops drive evolution:

    1. **Exploration intensity** — a moving-average over recent fitness
       gain modulates ``mode_intensity`` between ``i_min`` (full exploit)
       and ``i_max`` (full explore).  Drives the explore/exploit dial in
       :class:`PromptConfig.mode_slot_counts`.
    2. **UCB island selection** — Upper-Confidence-Bound bandit picks
       which island to mutate next; ``ucb_c`` is the exploration
       coefficient.
    3. **Meta-guidance** — over a sliding window of recent improvements,
       the controller mines patterns and feeds hints back into prompts.

    On top of these, three orthogonal mechanisms:

    * **Reflexion-style retry** on parse/type failures
      (``max_retries_on_parse_fail``).
    * **Adaptive temperature** tied to the exploration intensity
      (``temp_min``..``temp_max``).
    * **ShinkaEvolve offspring penalty** — reduces selection probability
      of programs already heavily reproduced.

    Attributes:
        enabled: Master switch for adaptive mechanisms.
        i_min: Minimum exploration probability (full exploit).
        i_max: Maximum exploration probability (full explore).
        rho: EMA decay for tracking recent improvement rate.
        epsilon: Small constant added to denominators for numeric safety.
        ucb_c: UCB1 exploration coefficient (``sqrt(2)`` is canonical).
        stagnation_spawn_threshold: Below this gain rate, dynamically
            spawn a new island (capped by ``max_islands``).
        max_islands: Hard cap on island count.
        meta_stagnation_threshold: Below this rate, meta-hints are
            injected into prompts.
        meta_pattern_window: Sliding window length (iterations) used by
            meta pattern miner.
        max_meta_hints: Cap on hints emitted per prompt.
        max_retries_on_parse_fail: Reflexion-style retry budget when an
            LLM mutation fails to parse.
        temp_min: Lower bound of adaptive temperature.
        temp_max: Upper bound of adaptive temperature.
        offspring_penalty_enabled: Toggle ShinkaEvolve penalty (1/(1+offspring_count)).
        beta_q_base: Base coefficient for the quality-distribution
            sharpness only. Effective β_q = ``beta_q_base * alpha`` —
            multiplies an IQR-normalized HV-contribution deviation
            ``(s − q_med) / q_spread`` whose typical range is
            ``[-2.5, 2.5]``. Exploit (α≈1) sharpens preference for high-HV
            programs; explore (α≈0) flattens it.
        beta_time_base: Base coefficient for the log-time penalty only.
            Effective β_time = ``beta_time_base * alpha`` — multiplies a
            raw log-time deviation ``log(t) - median_log`` whose magnitude
            depends on the timing distribution (~``±3.5`` for FHE
            programs spanning 3 orders of magnitude). Independent of
            ``beta_q_base`` because the operands have different magnitudes;
            with a single shared base the time penalty was ~3× more
            aggressive than the quality term.
        n_candidates_max: Upper bound on the number of children generated
            per iteration. Effective N = ``round(1 + (1 - alpha) * (n_candidates_max - 1))``,
            so exploit (α≈1) collapses to a single focused candidate and
            explore (α≈0) fans out to ``n_candidates_max`` parallel
            candidates from the same parent.
        reflection_enabled: Enable LLM-judge reflection on improvements.
        reflection_timeout: Per-call reflection timeout (seconds).
        reflection_min_delta: Minimum fitness improvement to trigger a
            reflection call.
        reflection_max_per_window: Rate limit on reflection calls per
            ``meta_pattern_window``.
        stagnation_diagnosis_enabled: Phase-2 break-basin gate.  See
            attribute comment below for the full mechanism.
        stagnation_threshold: Iterations of no improvement before
            diagnosis fires.
        break_basin_window: Iterations spent in break-basin mode after
            diagnosis.
        stagnation_diagnosis_cooldown: Iterations of cool-down before a
            new diagnosis can fire.
        stagnation_diagnosis_timeout: Per-diagnosis LLM-call timeout.
        stagnation_diagnosis_max_tokens: Max tokens for the diagnosis
            response (kept small — metrics only).
    """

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

    # Retry on parse/type failures
    max_retries_on_parse_fail: int = 2

    # Adaptive temperature. ``temp_max`` is the upper bound the explore
    # wing pushes toward. Set to 1.0 so non-Codex models (Kimi, Flash,
    # Sonnet, etc.) get the full exploration spread they handle well.
    # Codex-family models degrade on code generation above ~0.8, so
    # ``OpenAILLM`` independently clips Codex at 0.8 — the global
    # ``temp_max`` does not need to be lowered to protect Codex.
    temp_min: float = 0.4
    temp_max: float = 1.0

    # ShinkaEvolve offspring penalty
    offspring_penalty_enabled: bool = True

    # Quality / time / diversity sharpness — independent bases (see
    # ``adaptive.AdaptiveConfig`` docstring for the full rationale).
    # All three scale with α (or 1−α for β_d) so the within-cell blend
    # is symmetric: quality and time peak at exploit, diversity peaks
    # at explore. Tune each independently rather than sharing a global
    # knob; defaults are equal here so the initial behaviour matches a
    # neutral 50/50 blend at α = 0.5.
    beta_q_base: float = 0.5
    beta_time_base: float = 0.5
    beta_d_base: float = 0.5
    n_candidates_max: int = 4

    # LLM-based reflection on improvements (uses evaluator_models)
    reflection_enabled: bool = True
    reflection_timeout: float = 15.0
    reflection_min_delta: float = 0.5  # Min fitness improvement to trigger reflection
    reflection_max_per_window: int = 10  # Rate limit per meta_pattern_window

    # --- Phase 2: stagnation diagnosis + break-basin mutation mode (v2) ---
    # Gate OFF by default — flip on only after Phase 2 is validated.
    #
    # Mechanism:
    #   1. Per-island counter tracks iterations_since_last_improvement.
    #   2. When counter >= stagnation_threshold AND island not in cool-down:
    #        - Fire an LLM diagnosis call (metrics only, NO full code).
    #        - The LLM returns TARGET_OP_SHIFT / FORBIDDEN_PATTERNS / SUGGESTED_STRUCTURE.
    #        - The island enters break_basin mode for break_basin_window iterations.
    #   3. During break_basin, the mutation prompt deliberately hides the parent
    #      (anti-anchoring) and uses a structurally distant archive donor instead.
    #   4. After the window closes, the island enters stagnation_diagnosis_cooldown
    #      iterations before another diagnosis can fire (avoids spamming the LLM).
    stagnation_diagnosis_enabled: bool = False
    # Breakthrough / guidance toggle. When True (default) the controller
    # fires the rare LLM-driven guidance call on global stagnation
    # (see :meth:`AdaptiveController.check_global_stagnation`). Distinct
    # from ``stagnation_diagnosis_enabled``: stagnation diagnosis is the
    # per-island strategic redirect; guidance is the global "you have
    # plateaued — here is a higher-level reframe" prompt injection. The
    # two are independent so ablations can flip either without affecting
    # the other.
    guidance_enabled: bool = True
    stagnation_threshold: int = 30
    break_basin_window: int = 20
    stagnation_diagnosis_cooldown: int = 40
    stagnation_diagnosis_timeout: float = 30.0
    stagnation_diagnosis_max_tokens: int = 600
    # Window sizes for the diagnosis prompt's metrics-only context.
    # ``stagnation_top_archive_window`` is how many top archive programs
    # get folded into the per-op mean/stdev. ``stagnation_mutation_window``
    # is how many recent (parent_ops, child_ops, delta) triples are shown.
    # ``stagnation_trajectory_window`` is how many best-score points are
    # included.
    stagnation_top_archive_window: int = 20
    stagnation_mutation_window: int = 20
    stagnation_trajectory_window: int = 30

    # --- Crossover probability signal (independent of alpha) ---
    # Drives ``compute_p_crossover`` which combines three orthogonal
    # signals via a sigmoid:
    #   p_cross = σ(w1*(1 - D_k) + w2*Δ_norm + w3*plateau_norm - bias)
    # where ``D_k`` = raw internal-island diversity in [0, 1] (low pushes
    # toward crossover), ``Δ_norm = Δ_k / (Δ_max + ε)`` = self-calibrated
    # inter-island divergence (high pushes toward crossover),
    # ``plateau_norm`` = single-parent plateau length (long pushes toward
    # crossover).
    #
    # The default ``p_crossover_bias=3.3`` is calibrated against a
    # representative neutral state on the *raw D_k* signal. Mid-run
    # typical values: D_k ≈ 0.3, Δ_norm ≈ 0.6, plateau_norm ≈ 0.5 —
    # unbiased argument ≈ 1.55. Targeting p_cross ≈ 0.15 at neutral
    # (sigmoid arg ≈ -1.74) yields bias ≈ 1.55 + 1.74 ≈ 3.3 — crossover
    # is a triggered escape mode, not the default.
    plateau_threshold: int = 30        # iters before plateau signal saturates
    p_crossover_w1: float = 1.0        # weight: internal diversity
    p_crossover_w2: float = 1.0        # weight: inter-island divergence
    p_crossover_w3: float = 0.5        # weight: plateau
    p_crossover_bias: float = 3.3      # sigmoid offset (neutral p_cross ≈ 0.15)
    # Donor reward discount. Used to update the donor island's separate
    # ``R_donor`` accumulator on every ``crossover_explore`` win; never
    # touches UCB ``R_t``/``V_t``/``n_k``.
    gamma_donor: float = 0.3


@dataclass
class Config:
    """Master configuration for FHE-Evolve.

    - Always full-expression generation (no diffs).
    - Pluggable *expression_validator_module*.
    - Default language is 'veclang', file_suffix is '.vec'.

    The ``Config`` object is the single value passed to every major
    subsystem (controller, database, evaluator, prompt sampler).  It
    therefore acts as the contract surface between the YAML/CLI layer
    and the runtime.

    Attributes:
        max_iterations: Total generations to run before clean exit.
        checkpoint_interval: Iterations between database checkpoints.
        log_level: Standard ``logging`` level name (``"DEBUG"``,
            ``"INFO"``, ``"WARNING"``, ``"ERROR"``).
        log_dir: Directory for log output; ``None`` defers to default
            handlers.
        random_seed: Seed for global RNGs; ``None`` = OS entropy.
            Propagated to ``database.random_seed`` if that is unset.
        language: Identifier for the target DSL — selects prompt
            templates and validator.  Default ``"veclang"``.
        file_suffix: File extension used for serialised programs
            (``".vec"`` for VecLang).
        llm: Nested LLM configuration.
        prompt: Nested prompt configuration.
        database: Nested database / archive configuration.
        evaluator: Nested evaluator configuration.
        evolution_trace: Nested trace-logging configuration.
        adaptive: Nested adaptive-evolution configuration.
        max_expression_length: Hard cap on expression character length;
            longer mutations are rejected outright.
        expression_validator_module: Optional Python file path supplying
            a custom validator.  Resolved relative to the YAML file's
            directory by :meth:`from_yaml`.
        early_stopping_patience: MOQD plateau length before halt.
            ``None`` or non-positive disables early stopping.
        convergence_threshold: Relative MOQD-delta threshold below which
            an iteration counts toward the patience window.
        max_tasks_per_child: Multiprocessing knob — recycle a worker
            after this many tasks (helps mitigate memory leaks in C
            extensions).  ``None`` disables recycling.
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
    # Optional SKILL.md-based memory system. Disabled by default; when
    # enabled the controller spawns the benchmark describer at startup
    # and the worker pipeline injects relevant skills into mutation
    # prompts. See :mod:`fhe_evolve.skill_memory.config`.
    skill_memory: SkillMemoryConfig = field(default_factory=SkillMemoryConfig)

    # Expression length limit
    max_expression_length: int = 50000

    # Plugin modules (paths to Python files). None => use built-in defaults.
    expression_validator_module: Optional[str] = None

    # Early stopping settings
    # Early stopping based on MOQD-score plateau. ``early_stopping_patience``
    # is the number of consecutive iterations with relative MOQD delta below
    # ``convergence_threshold`` before the run halts. ``None`` disables it,
    # ``0`` is treated as disabled (any non-positive patience).
    early_stopping_patience: Optional[int] = None
    convergence_threshold: float = 0.001

    # Parallel controller settings
    max_tasks_per_child: Optional[int] = None

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load and hydrate a :class:`Config` from a YAML file.

        Reads the YAML, delegates dataclass hydration to :meth:`from_dict`,
        and then resolves a few path-style fields relative to the YAML
        file's directory so configs can use short relative paths.

        Path fields normalised here:
            * ``prompt.template_dir``
            * ``expression_validator_module``

        Args:
            path: Filesystem path to the YAML configuration.

        Returns:
            Fully constructed :class:`Config` instance with absolute paths.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            yaml.YAMLError: If the YAML payload is malformed.
            ValueError: Propagated from :meth:`LLMConfig.__post_init__` /
                :func:`_resolve_env_var` when env vars are missing.

        Called by:
            * :func:`load_config`.
            * Tests under ``tests/test_valid_configs.py``,
              ``tests/test_template_dir_resolution.py``, etc.

        Calls:
            * :func:`yaml.safe_load`.
            * :meth:`from_dict`.
            * :class:`pathlib.Path` arithmetic for path resolution.
        """
        config_path = Path(path).resolve()
        logger.info("Loading config from YAML | path=%s", config_path)
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
        config = cls.from_dict(config_dict)

        # Resolve template_dir relative to the YAML file so users can
        # write ``template_dir: "../fhe_evolve/prompts/veclang"`` and
        # have it work regardless of CWD.
        if config.prompt.template_dir:
            template_path = Path(config.prompt.template_dir)
            if not template_path.is_absolute():
                config.prompt.template_dir = str((config_path.parent / template_path).resolve())

        # Same trick for plugin module paths.  The loop is single-element
        # today but kept as a tuple to make adding future plugin path
        # fields a one-line change.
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
        """Hydrate a :class:`Config` from a plain dictionary.

        This is the central deserialisation routine used by both
        :meth:`from_yaml` and programmatic API callers (see
        ``fhe_evolve.api``).  It performs three jobs:

        1. **Sanitise** ``llm.temperature`` / ``llm.top_p`` if explicitly
           set to ``None`` (otherwise dacite would fail because the
           field defaults are non-``None``).
        2. **Strip deprecated fields** (top-level: ``diff_pattern``,
           ``max_code_length``, ``metrics_module``, ``objective_module``;
           ``database.*``: ``embedding_model``, ``similarity_threshold``,
           ``novelty_llm``).  These are silently dropped so old YAMLs
           keep working.
        3. **Construct** the dataclass tree via ``dacite``, then sync the
           database seed from the top-level seed if not given.

        Args:
            config_dict: Pre-parsed YAML dict (or hand-built mapping).

        Returns:
            Hydrated :class:`Config` instance.

        Raises:
            dacite.DaciteError: On schema mismatches that survive sanitisation.
            ValueError: Propagated from nested ``__post_init__`` hooks.

        Called by:
            * :meth:`from_yaml`.
            * ``fhe_evolve.api.run_fhe_evolve`` when a dict is supplied.

        Calls:
            * :func:`dacite.from_dict`.
            * Various ``logger.info`` lines for telemetry.
        """
        removed_legacy_fields: List[str] = []
        # Treat explicit ``None`` for temperature/top_p as "use the
        # default" — convenient when YAMLs build the LLM block from
        # templates that may emit nulls.
        if "llm" in config_dict:
            if "temperature" in config_dict["llm"] and config_dict["llm"]["temperature"] is None:
                del config_dict["llm"]["temperature"]
            if "top_p" in config_dict["llm"] and config_dict["llm"]["top_p"] is None:
                del config_dict["llm"]["top_p"]

        # Strip legacy fields that no longer apply
        # These all date back to v1 (diff-based evolution + embedding
        # novelty).  Keeping them around silently lets users migrate
        # gradually without breaking on first load.
        for legacy in (
            "diff_pattern",
            "max_code_length",
            "metrics_module",
            "objective_module",
        ):
            if legacy in config_dict:
                removed_legacy_fields.append(legacy)
                config_dict.pop(legacy, None)
        db = config_dict.get("database", {})
        for legacy_db in (
            "embedding_model",
            "similarity_threshold",
            "novelty_llm",
            # Removed: never consumed at runtime. Strip silently so
            # legacy YAMLs (and the example YAML that referenced
            # ``diversity_metric: edit_distance``) still load.
            "diversity_metric",
            "post_filters",
        ):
            if legacy_db in db:
                removed_legacy_fields.append(f"database.{legacy_db}")
                db.pop(legacy_db, None)
        # Cascade evaluation was removed in 2026-04: the production
        # VecLang evaluator already runs parse + type + cost + HE in a
        # single pass, so the multi-stage cascade was unused. Strip the
        # keys silently so older YAMLs still load.
        ev = config_dict.get("evaluator", {})
        for legacy_ev in (
            "cascade_evaluation",
            "cascade_thresholds",
            # YAML orphans — these have NO corresponding dataclass field
            # in EvaluatorConfig but historically slipped through dacite
            # without effect. Strip with a deprecation note so users
            # who set them and expected behaviour are warned.
            "cascade_stages",
            "evaluation_budget",
            "llm_feedback",
            # Removed: never consumed at runtime. Artifact GC uses
            # ``cleanup_old_artifacts`` + ``artifact_retention_days``
            # on ``DatabaseConfig``, not a byte budget on
            # ``EvaluatorConfig``.
            "max_artifact_storage",
        ):
            if legacy_ev in ev:
                removed_legacy_fields.append(f"evaluator.{legacy_ev}")
                ev.pop(legacy_ev, None)
        # YAML orphan in PromptConfig: ``code_length_threshold`` was
        # never wired to a dataclass field. Strip with a deprecation
        # note. The actual code-length nudge is driven by
        # ``prompt.suggest_simplification_after_chars``.
        pr = config_dict.get("prompt", {})
        if "code_length_threshold" in pr:
            removed_legacy_fields.append("prompt.code_length_threshold")
            pr.pop("code_length_threshold", None)
        # ``adaptive.beta_base`` was split into ``beta_q_base`` (quality
        # softmax) and ``beta_time_base`` (log-time penalty) so the two
        # terms can be tuned independently — the operands have different
        # magnitudes (IQR-normalised vs raw log-time). Strip the legacy
        # key silently; if it was the only ``adaptive`` knob set, the
        # split defaults (0.5 / 0.3) take over.
        ad = config_dict.get("adaptive", {})
        if "beta_base" in ad:
            removed_legacy_fields.append("adaptive.beta_base")
            ad.pop("beta_base", None)
        # ``memory`` (the pattern-memory subsystem) was removed entirely.
        # Strip the whole top-level block silently so legacy YAMLs that
        # carry a ``memory:`` section still load. The runtime no longer
        # has any pattern-memory plumbing, so the old fields would have
        # had no effect anyway.
        if "memory" in config_dict:
            removed_legacy_fields.append("memory")
            config_dict.pop("memory", None)

        # ``dacite`` walks the nested type annotations and constructs the
        # full dataclass tree.  ``cast=[List, Union]`` lets it coerce
        # YAML lists into the right generic types; the forward-reference
        # mapping shuts up the deferred ``LLMInterface`` import.
        config: Config = dacite.from_dict(
            data_class=cls,
            data=config_dict,
            config=dacite.Config(cast=[List, Union], forward_references={"LLMInterface": Any}),
        )
        # Inherit top-level seed into the database if user left it blank.
        # Reproducibility is best-effort but this avoids the surprising
        # case where ``random_seed: 7`` at the top level is ignored by
        # the archive.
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
        """Recursively convert the dataclass tree into a plain dict.

        Returns:
            ``dict`` representation suitable for JSON / YAML serialisation.

        Called by:
            * :meth:`to_yaml`.
            * Tests / external introspection tools.

        Calls:
            * :func:`dataclasses.asdict`.
        """
        return asdict(self)

    def to_yaml(self, path: Union[str, Path]) -> None:
        """Serialise this config back to a YAML file.

        Args:
            path: Output path; existing files are overwritten.

        Returns:
            None.

        Called by:
            * Tests that round-trip configs.
            * Manual export workflows.

        Calls:
            * :meth:`to_dict`.
            * :func:`yaml.dump`.
        """
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def load_config(config_path: Optional[Union[str, Path]] = None) -> Config:
    """Load configuration from a YAML file or use built-in defaults.

    This is the *recommended* entry point for any code that wants a
    fully wired :class:`Config`.  When a path is supplied the file is
    parsed via :meth:`Config.from_yaml`; otherwise a default
    :class:`Config` is built and overlaid with two environment
    variables:

    * ``OPENAI_API_KEY`` — applied to every model lacking ``api_key``.
    * ``OPENAI_API_BASE`` — applied to every model lacking ``api_base``;
      defaults to ``"https://api.openai.com/v1"``.

    Regardless of branch, the prompt's ``system_message`` is then
    propagated into every model config (only filling in unset fields)
    so the controller can rely on a non-``None`` system prompt
    everywhere.

    Args:
        config_path: Optional path to a YAML config file.  ``None`` or a
            non-existent path falls through to the defaults branch.

    Returns:
        Fully configured :class:`Config` instance ready for use by the
        controller / API layer.

    Called by:
        * :mod:`fhe_evolve.cli` — main CLI entry point.
        * :mod:`fhe_evolve.api` — programmatic ``run_fhe_evolve``.
        * ``test_run/test_prompts.py`` and integration tests.

    Calls:
        * :meth:`Config.from_yaml`.
        * :meth:`LLMConfig.update_model_params`.
        * :func:`os.environ.get`, :func:`os.path.exists`.
    """
    if config_path and os.path.exists(config_path):
        config = Config.from_yaml(config_path)
        logger.info("Using YAML config | path=%s", config_path)
    else:
        # No path (or missing file) — build a vanilla default and overlay
        # the two most common environment variables.  This is the path
        # used by smoke tests and quick-start scripts that just set
        # ``OPENAI_API_KEY`` and run.
        config = Config()
        api_key = os.environ.get("OPENAI_API_KEY")
        api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
        config.llm.update_model_params({"api_key": api_key, "api_base": api_base})
        logger.info(
            "Using default config with environment overrides | api_base=%s api_key_set=%s",
            api_base,
            bool(api_key),
        )

    # Always sync the prompt-level system_message into every nested
    # model config (only if that model didn't override it).  This keeps
    # the contract "every LLM call has a system prompt" trivially true
    # in downstream code.
    config.llm.update_model_params({"system_message": config.prompt.system_message})
    logger.debug(
        "Applied shared system message to model configs | system_message=%s",
        config.prompt.system_message,
    )
    return config
