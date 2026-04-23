"""
Process-based parallel controller for true parallelism
"""

import asyncio
import logging
import multiprocessing as mp
import os
import pickle
import signal
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase
from fhe_evolve.logging_utils import ensure_console_logging
from fhe_evolve.utils.metrics_utils import get_fitness_score

logger = logging.getLogger(__name__)


@dataclass
class SerializableResult:
    """Result that can be pickled and sent between processes"""

    child_program_dict: Optional[Dict[str, Any]] = None
    parent_id: Optional[str] = None
    iteration_time: float = 0.0
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    artifacts: Optional[Dict[str, Any]] = None
    iteration: int = 0
    error: Optional[str] = None
    target_island: Optional[int] = None  # Island where child should be placed
    parent_island: Optional[int] = None
    worker_pid: Optional[int] = None
    worker_name: Optional[str] = None
    inspiration_count: int = 0
    llm_seed: Optional[int] = None
    prompt_chars: int = 0
    response_chars: int = 0
    llm_generation_time: float = 0.0
    evaluation_time: float = 0.0
    # Adaptive evolution metadata
    mutation_type: str = "full_rewrite"  # "full_rewrite" or "crossover"
    retries_used: int = 0
    model_used: Optional[str] = None  # LLM model name from ensemble selection


def _worker_init(config_dict: dict, evaluation_file: str, parent_env: dict = None) -> None:
    """Initialize worker process with necessary components"""
    import os

    # Set environment from parent process
    if parent_env:
        os.environ.update(parent_env)

    global _worker_config
    global _worker_evaluation_file
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    # Store config for later use
    # Reconstruct Config object from nested dictionaries
    from fhe_evolve.config import (
        Config,
        DatabaseConfig,
        EvaluatorConfig,
        LLMConfig,
        LLMModelConfig,
        PromptConfig,
    )

    # Reconstruct model objects
    models = [LLMModelConfig(**m) for m in config_dict["llm"]["models"]]
    evaluator_models = [LLMModelConfig(**m) for m in config_dict["llm"]["evaluator_models"]]

    # Create LLM config with models
    llm_dict = config_dict["llm"].copy()
    llm_dict["models"] = models
    llm_dict["evaluator_models"] = evaluator_models

    # Reconstruct tools config
    from fhe_evolve.config import LLMToolsConfig, LLMRandomSemanticsToolConfig
    tools_raw = llm_dict.pop("tools", {})
    if tools_raw and isinstance(tools_raw, dict):
        rs_raw = tools_raw.pop("random_semantics", {})
        rs_config = LLMRandomSemanticsToolConfig(**rs_raw) if rs_raw else LLMRandomSemanticsToolConfig()
        llm_dict["tools"] = LLMToolsConfig(**tools_raw, random_semantics=rs_config)
    else:
        llm_dict["tools"] = LLMToolsConfig()

    llm_config = LLMConfig(**llm_dict)

    # Create other configs
    prompt_config = PromptConfig(**config_dict["prompt"])
    database_config = DatabaseConfig(**config_dict["database"])
    evaluator_config = EvaluatorConfig(**config_dict["evaluator"])

    # Filter out nested dataclass configs that are handled separately
    extra_kwargs = {
        k: v
        for k, v in config_dict.items()
        if k not in ["llm", "prompt", "database", "evaluator", "adaptive", "evolution_trace"]
    }
    # Reconstruct adaptive config if present
    from fhe_evolve.config import AdaptiveEvolutionConfig
    adaptive_config = AdaptiveEvolutionConfig(**config_dict["adaptive"]) if "adaptive" in config_dict else AdaptiveEvolutionConfig()

    _worker_config = Config(
        llm=llm_config,
        prompt=prompt_config,
        database=database_config,
        evaluator=evaluator_config,
        adaptive=adaptive_config,
        **extra_kwargs,
    )
    _worker_evaluation_file = evaluation_file

    # Ensure child workers emit structured logs even when spawned without inherited handlers.
    ensure_console_logging(_worker_config.log_level)

    # These will be lazily initialized on first use
    _worker_evaluator = None
    _worker_llm_ensemble = None
    _worker_prompt_sampler = None

    logger.info(
        "Worker initialized | worker=%s pid=%d eval_file=%s model_count=%d evaluator_model_count=%d",
        mp.current_process().name,
        os.getpid(),
        evaluation_file,
        len(models),
        len(evaluator_models),
    )


def _lazy_init_worker_components():
    """Lazily initialize expensive components on first use"""
    import os

    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    if _worker_llm_ensemble is None:
        from fhe_evolve.llm.ensemble import LLMEnsemble

        logger.info(
            "Worker component init | worker=%s pid=%d component=llm_ensemble models=%d",
            mp.current_process().name,
            os.getpid(),
            len(_worker_config.llm.models),
        )
        _worker_llm_ensemble = LLMEnsemble(_worker_config.llm.models)

    if _worker_prompt_sampler is None:
        from fhe_evolve.prompt.sampler import PromptSampler

        logger.info(
            "Worker component init | worker=%s pid=%d component=prompt_sampler template_dir=%s",
            mp.current_process().name,
            os.getpid(),
            _worker_config.prompt.template_dir,
        )
        _worker_prompt_sampler = PromptSampler(_worker_config.prompt)

    if _worker_evaluator is None:
        from fhe_evolve.evaluator import Evaluator
        from fhe_evolve.llm.ensemble import LLMEnsemble
        from fhe_evolve.prompt.sampler import PromptSampler

        # Create evaluator-specific components
        evaluator_llm = LLMEnsemble(_worker_config.llm.evaluator_models)
        evaluator_prompt = PromptSampler(_worker_config.prompt)
        evaluator_prompt.set_templates("evaluator_system_message")

        logger.info(
            "Worker component init | worker=%s pid=%d component=evaluator timeout=%ss retries=%s",
            mp.current_process().name,
            os.getpid(),
            _worker_config.evaluator.timeout,
            _worker_config.evaluator.max_retries,
        )
        _worker_evaluator = Evaluator(
            _worker_config.evaluator,
            _worker_evaluation_file,
            evaluator_llm,
            evaluator_prompt,
            database=None,  # No shared database in worker
            suffix=getattr(_worker_config, "file_suffix", ".py"),
        )


def _run_iteration_worker(
    iteration: int, db_snapshot: Dict[str, Any], parent_id: str, inspiration_ids: List[str]
) -> SerializableResult:
    """
    Run a single iteration in a worker process.

    Supports adaptive features via db_snapshot keys:
    - "adaptive_params": dict with temperature_override, evaluation_feedback,
      meta_hints, is_crossover, crossover_parent_id, max_retries
    """
    try:
        import os

        worker_pid = os.getpid()
        worker_name = mp.current_process().name
        worker_start = time.time()
        sampling_island = db_snapshot.get("sampling_island")

        # Adaptive parameters (injected by main process)
        adaptive_params = db_snapshot.get("adaptive_params", {})
        is_crossover = adaptive_params.get("is_crossover", False)
        crossover_parent_id = adaptive_params.get("crossover_parent_id")
        temperature_override = adaptive_params.get("temperature_override")
        evaluation_feedback = adaptive_params.get("evaluation_feedback", "")
        meta_hints = adaptive_params.get("meta_hints", "")
        max_retries = adaptive_params.get("max_retries", 0)
        mode_name = adaptive_params.get("mode_name", "")
        guidance_text = adaptive_params.get("guidance_text", "")
        # Phase 2: break_basin overrides the mutation-mode branch below.
        mutation_mode = adaptive_params.get("mutation_mode", "")
        break_basin_donor_id = adaptive_params.get("break_basin_donor_id")
        break_basin_diagnosis = adaptive_params.get("break_basin_diagnosis") or {}
        break_basin_threshold = adaptive_params.get("break_basin_stagnation_threshold", 30)
        # Phase 3: pre-rendered pattern-memory hint section ("" when disabled).
        applicable_patterns = adaptive_params.get("applicable_patterns", "")

        # Lazy initialization
        _lazy_init_worker_components()

        # Apply adaptive temperature override if provided
        if temperature_override is not None:
            for model in _worker_llm_ensemble.models:
                model.temperature = temperature_override

        # Reconstruct programs from snapshot
        programs = {pid: Program(**prog_dict) for pid, prog_dict in db_snapshot["programs"].items()}

        parent = programs[parent_id]
        inspirations = [programs[pid] for pid in inspiration_ids if pid in programs]

        # Get parent artifacts if available
        parent_artifacts = db_snapshot["artifacts"].get(parent_id)

        # Get island-specific programs for context
        parent_island = parent.metadata.get("island", db_snapshot["current_island"])
        island_programs = [
            programs[pid] for pid in db_snapshot["islands"][parent_island] if pid in programs
        ]

        mutation_type = "crossover" if is_crossover else "full_rewrite"

        logger.info(
            "Worker iteration start | iteration=%d worker=%s(pid=%d) sampling_island=%s parent=%s parent_island=%s inspirations=%d programs_snapshot=%d island_population=%d mutation=%s temp=%.2f",
            iteration,
            worker_name,
            worker_pid,
            sampling_island,
            parent_id,
            parent_island,
            len(inspirations),
            len(programs),
            len(island_programs),
            mutation_type,
            temperature_override or _worker_config.llm.temperature or 0.7,
        )

        # Sort by metrics for top programs. Use ``get_fitness_score`` so
        # the fallback (when a program lacks ``combined_score``) follows
        # the same hard-fail / objective-derived policy as selection —
        # never the old heterogeneous average that could invert ranking.
        island_programs.sort(
            key=lambda p: get_fitness_score(
                p.metrics,
                _worker_config.database.feature_dimensions,
                _worker_config.database.objectives,
            ),
            reverse=True,
        )

        programs_for_prompt = island_programs[
            : _worker_config.prompt.num_top_programs + _worker_config.prompt.num_diverse_programs
        ]
        best_programs_only = island_programs[: _worker_config.prompt.num_top_programs]

        # Build mode_context from template (pre-format {metrics} before passing)
        mode_context_str = ""
        if mode_name:
            tmpl_name = f"mode_context_{mode_name}"
            tm = _worker_prompt_sampler.template_manager
            if tmpl_name in tm.templates:
                metrics_lines = []
                for k, v in parent.metrics.items():
                    if isinstance(v, (int, float)):
                        try:
                            metrics_lines.append(f"{k}: {v:.4f}")
                        except (ValueError, TypeError):
                            metrics_lines.append(f"{k}: {v}")
                mode_context_str = tm.get_template(tmpl_name).format(
                    metrics="\n".join(metrics_lines)
                )

        # Build prompt — crossover or standard rewrite
        prompt_start = time.time()

        if mutation_mode == "break_basin" and break_basin_donor_id and break_basin_donor_id in programs:
            donor = programs[break_basin_donor_id]
            prompt = _worker_prompt_sampler.build_break_basin_prompt(
                donor_code=donor.code,
                donor_metrics=donor.metrics,
                diagnosis=break_basin_diagnosis,
                stagnation_threshold=break_basin_threshold,
                language=_worker_config.language,
            )
            changes_summary = "Break-basin mutation (stagnation diagnosis-driven)"
            mutation_type = "break_basin"
        elif is_crossover and crossover_parent_id and crossover_parent_id in programs:
            parent2 = programs[crossover_parent_id]
            prompt = _worker_prompt_sampler.build_crossover_prompt(
                parent1_code=parent.code,
                parent2_code=parent2.code,
                parent1_metrics=parent.metrics,
                parent2_metrics=parent2.metrics,
                language=_worker_config.language,
                feature_dimensions=db_snapshot.get("feature_dimensions", []),
                evaluation_feedback=evaluation_feedback,
                meta_hints=meta_hints,
            )
            changes_summary = "Crossover mutation"
        else:
            # Standard full-rewrite with adaptive enhancements
            prompt = _worker_prompt_sampler.build_prompt(
                current_program=parent.code,
                parent_program=parent.code,
                program_metrics=parent.metrics,
                previous_programs=[p.to_dict() for p in best_programs_only],
                top_programs=[p.to_dict() for p in programs_for_prompt],
                inspirations=[p.to_dict() for p in inspirations],
                language=_worker_config.language,
                evolution_round=iteration,
                program_artifacts=parent_artifacts,
                feature_dimensions=db_snapshot.get("feature_dimensions", []),
                evaluation_feedback=evaluation_feedback,
                meta_hints=meta_hints,
                mode_context=mode_context_str,
                guidance_section=guidance_text,
                applicable_patterns=applicable_patterns,
            )
            changes_summary = "Full expression rewrite"
            mutation_type = "full_rewrite"

        prompt_build_time = time.time() - prompt_start
        prompt_chars = len(prompt.get("system", "")) + len(prompt.get("user", ""))
        logger.info(
            "Worker prompt built | iteration=%d worker=%s(pid=%d) parent_island=%s prompt_chars=%d build_time=%.2fs mutation=%s",
            iteration, worker_name, worker_pid, parent_island, prompt_chars, prompt_build_time, mutation_type,
        )

        llm_generation_time = 0.0
        evaluation_time = 0.0
        retries_used = 0

        from fhe_evolve.utils.code_utils import parse_full_expression

        child_code = None
        llm_response = None
        llm_seed = None

        # --- Tool-calling setup (agentic verification) ---
        tools_cfg = getattr(_worker_config.llm, "tools", None)
        tools_enabled = bool(tools_cfg and tools_cfg.enabled)
        llm_kwargs: Dict[str, Any] = {}
        llm_system_message = prompt["system"]

        if tools_enabled:
            from fhe_evolve.llm.mutation_tools import (
                MutationToolRuntimeConfig,
                build_mutation_tools_and_executor,
            )
            from fhe_evolve.llm.base import LLMToolCallContext

            runtime_cfg = MutationToolRuntimeConfig(
                trials=max(1, int(tools_cfg.random_semantics.trials)),
                min_value=int(tools_cfg.random_semantics.min_value),
                max_value=int(tools_cfg.random_semantics.max_value),
                max_failures_reported=int(tools_cfg.random_semantics.max_failures_reported),
                default_min_pass_rate=float(tools_cfg.random_semantics.default_min_pass_rate),
            )
            tool_specs, tool_executor = build_mutation_tools_and_executor(
                parent_expression=parent.code,
                runtime_cfg=runtime_cfg,
                seed=llm_seed,
                syntax_tool_enabled=bool(tools_cfg.syntax_tool_enabled),
                random_semantics_tool_enabled=bool(tools_cfg.random_semantics_tool_enabled),
            )
            llm_system_message += (
                "\n\nTool usage policy for this request:\n"
                "- Use verify_syntax on your candidate before finalizing.\n"
                "- If syntax fails, repair and re-check.\n"
                "- Do not invent or rename variables; keep candidate variables within the parent variable set.\n"
                "- Vector ops (VecAdd/VecMinus/VecMul/Vec*Rot) require vector operands; build vectors explicitly with Vec(...).\n"
                "- Never use lane-extraction/indexing syntax like (expr)_0 or (expr)[0]; VecLang does not support it.\n"
                "- Use verify_random_semantics with explicit left_adapter and right_adapter (identity/input_projection).\n"
                "- If semantic checks fail, retry with a different adapter combination.\n"
                "- Fix failing semantic cases before your final answer.\n"
                "- Final response must be only the final candidate expression."
            )
            llm_kwargs.update({
                "tools": tool_specs,
                "tool_executor": tool_executor,
                "tool_context": LLMToolCallContext(
                    iteration=iteration,
                    parent_expression=parent.code,
                    seed=llm_seed,
                    metadata={"language": _worker_config.language},
                ),
                "max_tool_rounds": int(tools_cfg.max_tool_rounds),
                "tool_call_timeout": tools_cfg.tool_call_timeout,
            })
            logger.info(
                "Worker tools enabled | iteration=%d syntax=%s semantics=%s max_rounds=%d",
                iteration, tools_cfg.syntax_tool_enabled,
                tools_cfg.random_semantics_tool_enabled, tools_cfg.max_tool_rounds,
            )

        # --- LLM generation ---
        llm_start = time.time()
        try:
            llm_response = asyncio.run(
                _worker_llm_ensemble.generate_with_context(
                    system_message=llm_system_message,
                    messages=[{"role": "user", "content": prompt["user"]}],
                    **llm_kwargs,
                )
            )
            llm_generation_time = time.time() - llm_start
            logger.info(
                "Worker LLM complete | iteration=%d worker=%s(pid=%d) response_chars=%d llm_time=%.2fs tools=%s",
                iteration, worker_name, worker_pid,
                len(llm_response) if llm_response else 0,
                llm_generation_time, tools_enabled,
            )
        except Exception as e:
            llm_generation_time = time.time() - llm_start

            # fail_open: retry without tools if tool-related failure
            if tools_enabled and tools_cfg and tools_cfg.fail_open:
                logger.warning(
                    "Worker tool-enabled LLM failed; retrying without tools | iteration=%d error=%s",
                    iteration, e,
                )
                try:
                    llm_start2 = time.time()
                    llm_response = asyncio.run(
                        _worker_llm_ensemble.generate_with_context(
                            system_message=prompt["system"],
                            messages=[{"role": "user", "content": prompt["user"]}],
                        )
                    )
                    llm_generation_time += time.time() - llm_start2
                    retries_used = 1
                except Exception as e2:
                    llm_generation_time += time.time() - llm_start2
                    return SerializableResult(
                        error=f"LLM generation failed (with and without tools): {e2}",
                        iteration=iteration, target_island=sampling_island,
                        parent_island=parent_island, worker_pid=worker_pid,
                        worker_name=worker_name, inspiration_count=len(inspirations),
                        prompt_chars=prompt_chars, llm_generation_time=llm_generation_time,
                        mutation_type=mutation_type, retries_used=retries_used,
                    )
            else:
                return SerializableResult(
                    error=f"LLM generation failed: {e}",
                    iteration=iteration, target_island=sampling_island,
                    parent_island=parent_island, worker_pid=worker_pid,
                    worker_name=worker_name, inspiration_count=len(inspirations),
                    prompt_chars=prompt_chars, llm_generation_time=llm_generation_time,
                    mutation_type=mutation_type, retries_used=retries_used,
                )

        if llm_response is None:
            return SerializableResult(
                error="LLM returned None response",
                iteration=iteration, target_island=sampling_island,
                parent_island=parent_island, worker_pid=worker_pid,
                worker_name=worker_name, inspiration_count=len(inspirations),
                prompt_chars=prompt_chars, llm_generation_time=llm_generation_time,
                mutation_type=mutation_type, retries_used=retries_used,
            )

        # Parse response
        child_code = parse_full_expression(llm_response, _worker_config.language)

        # Fallback retry if parse fails and tools were not used (or tools didn't help)
        if not child_code and max_retries > 0:
            for attempt in range(max_retries):
                retries_used += 1
                error_msg = "No valid expression could be parsed from your response. Check syntax."
                retry_prompt = _worker_prompt_sampler.build_retry_prompt(
                    original_prompt=prompt,
                    error_message=error_msg,
                    failed_code=llm_response[:2000] if llm_response else "",
                    language=_worker_config.language,
                )
                logger.info(
                    "Fallback retry | iteration=%d attempt=%d/%d worker=%s(pid=%d)",
                    iteration, attempt + 1, max_retries, worker_name, worker_pid,
                )
                retry_start = time.time()
                try:
                    llm_response = asyncio.run(
                        _worker_llm_ensemble.generate_with_context(
                            system_message=retry_prompt["system"],
                            messages=[{"role": "user", "content": retry_prompt["user"]}],
                        )
                    )
                    llm_generation_time += time.time() - retry_start
                except Exception:
                    llm_generation_time += time.time() - retry_start
                    continue

                if llm_response:
                    child_code = parse_full_expression(llm_response, _worker_config.language)
                    if child_code:
                        break

        if not child_code:
            return SerializableResult(
                error=f"No valid expression found after generation (tools={tools_enabled}, retries={retries_used})",
                iteration=iteration, target_island=sampling_island,
                parent_island=parent_island, worker_pid=worker_pid,
                worker_name=worker_name, inspiration_count=len(inspirations),
                prompt_chars=prompt_chars,
                response_chars=len(llm_response) if llm_response else 0,
                llm_generation_time=llm_generation_time,
                mutation_type=mutation_type, retries_used=retries_used,
            )

        # Check expression length
        max_len = getattr(_worker_config, "max_expression_length", 100000)
        if len(child_code) > max_len:
            return SerializableResult(
                error=f"Generated expression exceeds maximum length ({len(child_code)} > {max_len})",
                iteration=iteration,
                target_island=sampling_island,
                parent_island=parent_island,
                worker_pid=worker_pid,
                worker_name=worker_name,
                inspiration_count=len(inspirations),
                prompt_chars=prompt_chars,
                response_chars=len(llm_response) if llm_response else 0,
                llm_generation_time=llm_generation_time,
                mutation_type=mutation_type,
                retries_used=retries_used,
            )

        # Evaluate the child program
        import uuid

        child_id = str(uuid.uuid4())
        evaluation_start = time.time()
        child_metrics = asyncio.run(_worker_evaluator.evaluate_program(child_code, child_id))
        evaluation_time = time.time() - evaluation_start

        # Get artifacts
        artifacts = _worker_evaluator.get_pending_artifacts(child_id)

        # Create child program
        child_program = Program(
            id=child_id,
            code=child_code,
            changes_description=changes_summary,
            language=_worker_config.language,
            parent_id=parent.id,
            generation=parent.generation + 1,
            metrics=child_metrics,
            iteration_found=iteration,
            metadata={
                "changes": changes_summary,
                "parent_metrics": parent.metrics,
                "island": parent_island,
                "mutation_type": mutation_type,
                "retries_used": retries_used,
            },
        )

        iteration_time = time.time() - worker_start
        target_island = sampling_island

        logger.info(
            "Worker iteration complete | iteration=%d worker=%s(pid=%d) parent=%s parent_island=%s target_island=%s child=%s mutation=%s retries=%d metrics_keys=%d llm_time=%.2fs eval_time=%.2fs total_time=%.2fs",
            iteration, worker_name, worker_pid, parent.id, parent_island, target_island,
            child_id, mutation_type, retries_used, len(child_metrics) if child_metrics else 0,
            llm_generation_time, evaluation_time, iteration_time,
        )

        return SerializableResult(
            child_program_dict=child_program.to_dict(),
            parent_id=parent.id,
            iteration_time=iteration_time,
            prompt=prompt,
            llm_response=llm_response,
            artifacts=artifacts,
            iteration=iteration,
            target_island=target_island,
            parent_island=parent_island,
            worker_pid=worker_pid,
            worker_name=worker_name,
            inspiration_count=len(inspirations),
            llm_seed=llm_seed,
            prompt_chars=prompt_chars,
            response_chars=len(llm_response) if llm_response else 0,
            llm_generation_time=llm_generation_time,
            evaluation_time=evaluation_time,
            mutation_type=mutation_type,
            retries_used=retries_used,
            model_used=getattr(_worker_llm_ensemble, "last_model_used", None),
        )

    except Exception as e:
        logger.exception("Error in worker iteration %s", iteration)
        return SerializableResult(
            error=str(e),
            iteration=iteration,
            target_island=db_snapshot.get("sampling_island"),
            worker_pid=os.getpid(),
            worker_name=mp.current_process().name,
        )


class ProcessParallelController:
    """Controller for process-based parallel evolution"""

    def __init__(
        self,
        config: Config,
        evaluation_file: str,
        database: ProgramDatabase,
        evolution_tracer=None,
        file_suffix: str = ".vec",
    ):
        self.config = config
        self.evaluation_file = evaluation_file
        self.database = database
        self.evolution_tracer = evolution_tracer
        self.file_suffix = file_suffix

        self.executor: Optional[ProcessPoolExecutor] = None
        self.shutdown_event = mp.Event()
        self.early_stopping_triggered = False

        # Number of worker processes
        self.num_workers = config.evaluator.parallel_evaluations
        self.num_islands = config.database.num_islands
        self._iteration_context: Dict[int, Dict[str, Any]] = {}

        # Initialize reflection engine (LLM-based mutation analysis)
        self.reflection_engine = None

        # Initialize adaptive controller (AdaEvolve + ShinkaEvolve mechanisms)
        self.adaptive_controller = None
        if getattr(config, "adaptive", None) and config.adaptive.enabled:
            from fhe_evolve.adaptive import AdaptiveConfig, AdaptiveController

            adaptive_cfg = AdaptiveConfig(
                i_min=config.adaptive.i_min,
                i_max=config.adaptive.i_max,
                rho=config.adaptive.rho,
                epsilon=getattr(config.adaptive, "epsilon", 1e-8),
                ucb_c=config.adaptive.ucb_c,
                stagnation_spawn_threshold=config.adaptive.stagnation_spawn_threshold,
                max_islands=config.adaptive.max_islands,
                meta_stagnation_threshold=config.adaptive.meta_stagnation_threshold,
                meta_pattern_window=config.adaptive.meta_pattern_window,
                max_meta_hints=config.adaptive.max_meta_hints,
                crossover_probability=config.adaptive.crossover_probability,
                max_retries_on_parse_fail=config.adaptive.max_retries_on_parse_fail,
                temp_min=config.adaptive.temp_min,
                temp_max=config.adaptive.temp_max,
                base_temperature=config.llm.temperature or 0.7,
                offspring_penalty_enabled=config.adaptive.offspring_penalty_enabled,
                sigmoid_lambda=config.adaptive.sigmoid_lambda,
            )
            # Phase 2: propagate stagnation-diagnosis fields (default OFF).
            adaptive_cfg.stagnation_diagnosis_enabled = getattr(
                config.adaptive, "stagnation_diagnosis_enabled", False
            )
            adaptive_cfg.stagnation_threshold = getattr(
                config.adaptive, "stagnation_threshold", 30
            )
            adaptive_cfg.break_basin_window = getattr(
                config.adaptive, "break_basin_window", 20
            )
            adaptive_cfg.stagnation_diagnosis_cooldown = getattr(
                config.adaptive, "stagnation_diagnosis_cooldown", 40
            )

            self.adaptive_controller = AdaptiveController(adaptive_cfg, self.num_islands)
            logger.info(
                "Adaptive evolution enabled | i_range=[%.2f,%.2f] ucb_c=%.3f crossover=%.0f%% retries=%d stagnation_diag=%s",
                adaptive_cfg.i_min, adaptive_cfg.i_max, adaptive_cfg.ucb_c,
                adaptive_cfg.crossover_probability * 100, adaptive_cfg.max_retries_on_parse_fail,
                adaptive_cfg.stagnation_diagnosis_enabled,
            )
        else:
            logger.info("Adaptive evolution disabled (using static ratios)")

        # Phase 2: per-island ring buffer of recent mutation deltas (parent_ops,
        # child_ops, delta_score, iteration) — populated on EVERY completed
        # iteration, not only improvements, because the point of stagnation
        # diagnosis is to show the LLM what's stuck, not what worked.
        # Ring size is deliberately generous so the diagnosis prompt window
        # (StagnationDiagnosisConfig.mutation_window) is always satisfied.
        self._recent_mutations_per_island: List[List[Dict[str, Any]]] = [
            [] for _ in range(self.num_islands)
        ]
        self._recent_mutations_ring_size: int = 60

        # Phase 2: per-island best-score trajectory for the diagnosis prompt.
        self._score_trajectory_per_island: List[List[float]] = [
            [] for _ in range(self.num_islands)
        ]
        self._trajectory_ring_size: int = 60

        # Phase 2: stagnation diagnosis engine (evaluator_models ensemble).
        self.stagnation_engine = None
        if (
            self.adaptive_controller
            and getattr(config.adaptive, "stagnation_diagnosis_enabled", False)
            and config.llm.evaluator_models
        ):
            from fhe_evolve.reflection_stagnation import (
                StagnationDiagnosisConfig,
                StagnationDiagnosisEngine,
            )
            from fhe_evolve.llm.ensemble import LLMEnsemble

            stagnation_cfg = StagnationDiagnosisConfig(
                enabled=True,
                timeout=getattr(config.adaptive, "stagnation_diagnosis_timeout", 30.0),
                max_tokens=getattr(config.adaptive, "stagnation_diagnosis_max_tokens", 600),
            )
            stagnation_llm = LLMEnsemble(config.llm.evaluator_models)
            self.stagnation_engine = StagnationDiagnosisEngine(stagnation_llm, stagnation_cfg)
            logger.info(
                "Stagnation diagnosis enabled | threshold=%d window=%d cooldown=%d timeout=%.1fs",
                self.adaptive_controller.config.stagnation_threshold,
                self.adaptive_controller.config.break_basin_window,
                self.adaptive_controller.config.stagnation_diagnosis_cooldown,
                stagnation_cfg.timeout,
            )
        else:
            logger.info("Stagnation diagnosis disabled")

        # Phase 3: pattern memory / agentic KB.
        # - KB load is cheap and happens even when extraction is OFF, because
        #   mutation-time retrieval only needs read access.
        # - Extractor uses evaluator_models and is gated separately by
        #   memory.extraction_enabled.
        self.pattern_kb = None
        self.pattern_matcher = None
        self.pattern_extractor = None
        mem_cfg = getattr(config, "memory", None)
        if mem_cfg and mem_cfg.enabled:
            from fhe_evolve.memory import PatternKB, PatternMatcher

            try:
                self.pattern_kb = PatternKB(Path(mem_cfg.kb_path))
            except Exception as exc:
                logger.warning(
                    "Pattern KB load failed | path=%s err=%s (pattern memory disabled)",
                    mem_cfg.kb_path, exc,
                )
                self.pattern_kb = None

            if self.pattern_kb is not None:
                self.pattern_matcher = PatternMatcher(
                    kb=self.pattern_kb,
                    top_k=mem_cfg.match_top_k,
                    threshold=mem_cfg.match_threshold,
                    keyword_weight=mem_cfg.match_keyword_weight,
                    regex_weight=mem_cfg.match_regex_weight,
                )
                logger.info(
                    "Pattern memory enabled | patterns=%d top_k=%d threshold=%.2f",
                    len(self.pattern_kb), mem_cfg.match_top_k, mem_cfg.match_threshold,
                )

            if (
                self.pattern_kb is not None
                and mem_cfg.extraction_enabled
                and config.llm.evaluator_models
            ):
                from fhe_evolve.memory import PatternExtractor, PatternExtractorConfig
                from fhe_evolve.llm.ensemble import LLMEnsemble

                extractor_cfg = PatternExtractorConfig(
                    enabled=True,
                    timeout=mem_cfg.extraction_timeout,
                    max_tokens=mem_cfg.extraction_max_tokens,
                    min_score_for_extraction=mem_cfg.extraction_min_score,
                    max_extractions_per_window=mem_cfg.extraction_max_per_window,
                )
                self.pattern_extractor = PatternExtractor(
                    LLMEnsemble(config.llm.evaluator_models), extractor_cfg
                )
                logger.info(
                    "Pattern extraction enabled | min_score=%.1f max_per_window=%d",
                    extractor_cfg.min_score_for_extraction,
                    extractor_cfg.max_extractions_per_window,
                )
        else:
            logger.info("Pattern memory disabled")

        # Phase 4: fitness reflection / reward alignment.
        # Uses evaluator_models (cheap model) for the Eureka-style weight
        # proposal. Gated by fitness_reflection.enabled (default OFF).
        self.fitness_reflection_engine = None
        fr_cfg = getattr(config, "fitness_reflection", None)
        if fr_cfg and fr_cfg.enabled and config.llm.evaluator_models:
            from fhe_evolve.fitness_reflection import (
                FitnessReflectionConfig as _FRC,
                FitnessReflectionEngine,
                FitnessWeights,
            )
            from fhe_evolve.llm.ensemble import LLMEnsemble

            engine_cfg = _FRC(
                enabled=True,
                interval=fr_cfg.interval,
                min_programs=fr_cfg.min_programs,
                validation_fraction=fr_cfg.validation_fraction,
                max_weight_change_fraction=fr_cfg.max_weight_change_fraction,
                min_correlation_gain=fr_cfg.min_correlation_gain,
                apply_mid_run=fr_cfg.apply_mid_run,
                timeout=fr_cfg.timeout,
                max_tokens=fr_cfg.max_tokens,
            )
            initial_weights = FitnessWeights(
                mul_depth_alpha=fr_cfg.initial_mul_depth_alpha,
                structural_weight=fr_cfg.initial_structural_weight,
                time_weight=fr_cfg.initial_time_weight,
                time_relative_scale=fr_cfg.initial_time_relative_scale,
                time_cv_scale=fr_cfg.initial_time_cv_scale,
            )
            self.fitness_reflection_engine = FitnessReflectionEngine(
                LLMEnsemble(config.llm.evaluator_models),
                engine_cfg,
                initial_weights=initial_weights,
            )
            logger.info(
                "Fitness reflection enabled | interval=%d min_programs=%d apply_mid_run=%s",
                engine_cfg.interval, engine_cfg.min_programs, engine_cfg.apply_mid_run,
            )
        else:
            logger.info("Fitness reflection disabled")

        # Initialize LLM reflection engine (uses evaluator_models for cheap analysis)
        if (
            getattr(config, "adaptive", None)
            and getattr(config.adaptive, "reflection_enabled", False)
            and config.llm.evaluator_models
        ):
            from fhe_evolve.reflection import ReflectionConfig, ReflectionEngine
            from fhe_evolve.llm.ensemble import LLMEnsemble

            reflection_cfg = ReflectionConfig(
                enabled=True,
                timeout=getattr(config.adaptive, "reflection_timeout", 15.0),
                min_delta_for_reflection=getattr(config.adaptive, "reflection_min_delta", 0.5),
                max_reflections_per_window=getattr(config.adaptive, "reflection_max_per_window", 10),
            )
            reflection_llm = LLMEnsemble(config.llm.evaluator_models)
            self.reflection_engine = ReflectionEngine(reflection_llm, reflection_cfg)
            logger.info(
                "LLM reflection enabled | timeout=%.1fs min_delta=%.1f max_per_window=%d model=%s",
                reflection_cfg.timeout, reflection_cfg.min_delta_for_reflection,
                reflection_cfg.max_reflections_per_window,
                config.llm.evaluator_models[0].name if config.llm.evaluator_models else "?",
            )
        else:
            logger.info("LLM reflection disabled")

        # Breakthrough guidance infrastructure (uses evaluator LLM when stagnant)
        self._guidance_llm = None
        self._guidance_templates = None
        self._cached_guidance: Optional[str] = None
        self._guidance_iteration: int = -1  # iteration when guidance was last generated
        if (
            self.adaptive_controller
            and config.llm.evaluator_models
        ):
            from fhe_evolve.llm.ensemble import LLMEnsemble
            from fhe_evolve.prompt.templates import TemplateManager

            self._guidance_llm = LLMEnsemble(config.llm.evaluator_models)
            self._guidance_templates = TemplateManager(
                custom_template_dir=config.prompt.template_dir
            )
            logger.info("Breakthrough guidance enabled")

        logger.info(f"Initialized process parallel controller with {self.num_workers} workers")

    def _serialize_config(self, config: Config) -> dict:
        """Serialize config object to a dictionary that can be pickled"""

        result = {
            "llm": {
                "models": [asdict(m) for m in config.llm.models],
                "evaluator_models": [asdict(m) for m in config.llm.evaluator_models],
                "api_base": config.llm.api_base,
                "api_key": config.llm.api_key,
                "temperature": config.llm.temperature,
                "top_p": config.llm.top_p,
                "max_tokens": config.llm.max_tokens,
                "timeout": config.llm.timeout,
                "retries": config.llm.retries,
                "retry_delay": config.llm.retry_delay,
                "tools": asdict(config.llm.tools) if hasattr(config.llm, "tools") else {},
            },
            "prompt": asdict(config.prompt),
            "database": asdict(config.database),
            "evaluator": asdict(config.evaluator),
            "max_iterations": config.max_iterations,
            "checkpoint_interval": config.checkpoint_interval,
            "log_level": config.log_level,
            "log_dir": config.log_dir,
            "random_seed": config.random_seed,
            "max_expression_length": config.max_expression_length,
            "language": config.language,
            "file_suffix": self.file_suffix,
        }
        # Adaptive config is not needed in workers (adaptive decisions are made in main process)
        # but we include it to avoid KeyError when reconstructing Config
        if hasattr(config, "adaptive"):
            result["adaptive"] = asdict(config.adaptive)
        return result

    def start(self) -> None:
        """Start the process pool"""
        # Convert config to dict for pickling
        # We need to be careful with nested dataclasses
        config_dict = self._serialize_config(self.config)

        # Pass current environment to worker processes
        import os
        import sys

        current_env = dict(os.environ)

        executor_kwargs = {
            "max_workers": self.num_workers,
            "initializer": _worker_init,
            "initargs": (config_dict, self.evaluation_file, current_env),
        }
        if sys.version_info >= (3, 11):
            logger.info(f"Set max {self.config.max_tasks_per_child} tasks per child")
            executor_kwargs["max_tasks_per_child"] = self.config.max_tasks_per_child
        elif self.config.max_tasks_per_child is not None:
            logger.warning(
                "max_tasks_per_child is only supported in Python 3.11+. "
                "Ignoring max_tasks_per_child and using spawn start method."
            )
            executor_kwargs["mp_context"] = mp.get_context("spawn")

        # Create process pool with initializer
        self.executor = ProcessPoolExecutor(**executor_kwargs)
        logger.info(f"Started process pool with {self.num_workers} processes")

    def stop(self) -> None:
        """Stop the process pool"""
        self.shutdown_event.set()

        if self.executor:
            self.executor.shutdown(wait=True)
            self.executor = None

        logger.info("Stopped process pool")

    def request_shutdown(self) -> None:
        """Request graceful shutdown"""
        logger.info("Graceful shutdown requested...")
        self.shutdown_event.set()

    def _create_database_snapshot(self) -> Dict[str, Any]:
        """Create a serializable snapshot of the database state"""
        # Only include necessary data for workers
        snapshot = {
            "programs": {pid: prog.to_dict() for pid, prog in self.database.programs.items()},
            "islands": [list(island) for island in self.database.islands],
            "current_island": self.database.current_island,
            "feature_dimensions": self.database.config.feature_dimensions,
            "artifacts": {},  # Will be populated selectively
        }

        # Include artifacts for programs that might be selected
        # This limits artifacts (execution outputs/errors) to avoid large snapshot sizes.
        # This does NOT affect program code - all programs are fully serialized above.
        # With max_artifact_bytes=20KB and population_size=1000, artifacts could be 20MB total,
        # which would significantly slow worker process initialization. The default limit of 100
        # keeps artifact data under 2MB while still providing execution context for recent programs.
        # Workers can still evolve properly as they have access to ALL program code.
        # Configure via database.max_snapshot_artifacts (None for unlimited).
        max_artifacts = self.database.config.max_snapshot_artifacts
        program_ids = list(self.database.programs.keys())
        if max_artifacts is not None:
            program_ids = program_ids[:max_artifacts]
        for pid in program_ids:
            artifacts = self.database.get_artifacts(pid)
            if artifacts:
                snapshot["artifacts"][pid] = artifacts

        logger.debug(
            "Database snapshot created | programs=%d islands=%d artifacts=%d feature_dimensions=%s",
            len(snapshot["programs"]),
            len(snapshot["islands"]),
            len(snapshot["artifacts"]),
            snapshot["feature_dimensions"],
        )

        return snapshot

    async def run_evolution(
        self,
        start_iteration: int,
        max_iterations: int,
        target_score: Optional[float] = None,
        checkpoint_callback=None,
    ):
        """Run evolution with process-based parallelism"""
        if not self.executor:
            raise RuntimeError("Process pool not started")

        total_iterations = start_iteration + max_iterations

        logger.info(
            f"Starting process-based evolution from iteration {start_iteration} "
            f"for {max_iterations} iterations (total: {total_iterations})"
        )

        # Track pending futures by island to maintain distribution
        pending_futures: Dict[int, Future] = {}
        island_pending: Dict[int, List[int]] = {i: [] for i in range(self.num_islands)}
        batch_size = min(self.num_workers * 2, max_iterations)

        # Initialize adaptive controller state from existing database
        if self.adaptive_controller:
            best = self.database.get_best_program()
            if best:
                best_fitness = best.metrics.get("combined_score", 0.0)
                for i in range(self.num_islands):
                    self.adaptive_controller.initialize_island_fitness(i, best_fitness)
                logger.info(
                    "Adaptive controller initialized from database | global_best=%.4f islands=%d",
                    best_fitness, self.num_islands,
                )

        # Submit initial batch - distribute across islands using UCB or round-robin
        batch_per_island = max(1, batch_size // self.num_islands) if batch_size > 0 else 0
        current_iteration = start_iteration

        for island_id in range(self.num_islands):
            for _ in range(batch_per_island):
                if current_iteration < total_iterations:
                    # For initial batch, use round-robin to seed all islands
                    future = self._submit_iteration(current_iteration, island_id)
                    if future:
                        pending_futures[current_iteration] = future
                        island_pending[island_id].append(current_iteration)
                    current_iteration += 1

        next_iteration = current_iteration
        completed_iterations = 0

        # Early stopping tracking
        early_stopping_enabled = self.config.early_stopping_patience is not None
        if early_stopping_enabled:
            # Initialize best_score from the database's current best (e.g. initial program)
            # instead of -inf, so early stopping tracks improvement over the baseline.
            best_score = float("-inf")
            if self.database and self.database.programs:
                metric_name = self.config.early_stopping_metric or "combined_score"
                for p in self.database.programs.values():
                    s = p.metrics.get(metric_name)
                    if s is not None and isinstance(s, (int, float)) and s > best_score:
                        best_score = s
                if best_score > float("-inf"):
                    logger.info(f"Early stopping: initialized best_score={best_score:.4f} from existing programs")
            iterations_without_improvement = 0
            if self.config.early_stopping_patience < 0:
                logger.info(
                    f"Early stopping patience is set to a negative value, running event-based early-stopping, "
                    f"Early stop when metric '{self.config.early_stopping_metric}' reaches {self.config.convergence_threshold}"
                )
            else:
                logger.info(
                    f"Early stopping enabled: patience={self.config.early_stopping_patience}, "
                    f"threshold={self.config.convergence_threshold}, "
                    f"metric={self.config.early_stopping_metric}"
                )
        else:
            logger.info("Early stopping disabled")

        # Process results as they complete
        last_wait_log = time.time()
        while (
            pending_futures
            and completed_iterations < max_iterations
            and not self.shutdown_event.is_set()
        ):
            # Find completed futures
            completed_iteration = None
            for iteration, future in list(pending_futures.items()):
                if future.done():
                    completed_iteration = iteration
                    break

            if completed_iteration is None:
                now = time.time()
                if now - last_wait_log >= 30.0:
                    pending_by_island = {
                        island_id: len(iterations)
                        for island_id, iterations in island_pending.items()
                    }
                    oldest_iteration = min(pending_futures.keys()) if pending_futures else None
                    oldest_wait = 0.0
                    if oldest_iteration is not None:
                        oldest_meta = self._iteration_context.get(oldest_iteration, {})
                        submitted_at = oldest_meta.get("submitted_at")
                        if isinstance(submitted_at, (int, float)):
                            oldest_wait = now - submitted_at
                    logger.info(
                        "Worker heartbeat | pending_total=%d pending_by_island=%s oldest_iteration=%s oldest_wait=%.2fs completed=%d/%d",
                        len(pending_futures),
                        pending_by_island,
                        oldest_iteration,
                        oldest_wait,
                        completed_iterations,
                        max_iterations,
                    )
                    last_wait_log = now
                await asyncio.sleep(0.01)
                continue

            # Process completed result
            future = pending_futures.pop(completed_iteration)
            iteration_ctx = self._iteration_context.pop(completed_iteration, {})

            try:
                # Use evaluator timeout + buffer to gracefully handle stuck processes
                timeout_seconds = self.config.evaluator.timeout + 30
                result = future.result(timeout=timeout_seconds)

                if result.error:
                    logger.warning(
                        "Iteration failed | iteration=%d target_island=%s parent=%s parent_island=%s worker=%s(pid=%s) inspirations=%s llm_seed=%s prompt_chars=%s response_chars=%s llm_time=%.2fs eval_time=%.2fs worker_time=%.2fs error=%s",
                        completed_iteration,
                        result.target_island,
                        result.parent_id or iteration_ctx.get("parent_id"),
                        result.parent_island or iteration_ctx.get("parent_island"),
                        result.worker_name,
                        result.worker_pid,
                        result.inspiration_count or iteration_ctx.get("inspiration_count"),
                        result.llm_seed,
                        result.prompt_chars,
                        result.response_chars,
                        result.llm_generation_time,
                        result.evaluation_time,
                        result.iteration_time,
                        result.error,
                    )
                elif result.child_program_dict:
                    # Reconstruct program from dict
                    child_program = Program(**result.child_program_dict)

                    # Add to database with explicit target_island to ensure proper island placement
                    # This fixes issue #391: children should go to the target island, not inherit
                    # from the parent (which may be from a different island due to fallback sampling)
                    add_result = self.database.add_with_status(
                        child_program,
                        iteration=completed_iteration,
                        target_island=result.target_island,
                    )

                    # If the child was rejected (e.g., duplicate hash), do not perform
                    # accepted-child side effects like artifact persistence, tracing, or migration.
                    if not add_result.accepted:
                        queue_wait = 0.0
                        submitted_at = iteration_ctx.get("submitted_at")
                        if isinstance(submitted_at, (int, float)):
                            queue_wait = max(
                                0.0, time.time() - submitted_at - result.iteration_time
                            )

                        logger.info(
                            "Iteration rejected | iteration=%d worker=%s(pid=%s) target_island=%s assigned_island=%s parent=%s parent_island=%s child=%s inspirations=%d prompt_chars=%d response_chars=%d llm_seed=%s llm_time=%.2fs eval_time=%.2fs worker_time=%.2fs queue_wait=%.2fs reason=%s expr_hash=%s",
                            completed_iteration,
                            result.worker_name,
                            result.worker_pid,
                            result.target_island,
                            add_result.island_idx,
                            result.parent_id,
                            result.parent_island,
                            child_program.id,
                            result.inspiration_count,
                            result.prompt_chars,
                            result.response_chars,
                            result.llm_seed,
                            result.llm_generation_time,
                            result.evaluation_time,
                            result.iteration_time,
                            queue_wait,
                            add_result.reason,
                            add_result.expression_hash,
                        )
                        if child_program.metrics:
                            metrics_str = ", ".join(
                                [
                                    f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                                    for k, v in child_program.metrics.items()
                                ]
                            )
                            logger.info(f"Rejected child metrics: {metrics_str}")
                    if add_result.accepted:
                        # Store artifacts
                        if result.artifacts:
                            self.database.store_artifacts(child_program.id, result.artifacts)

                        # Log evolution trace
                        if self.evolution_tracer:
                            # Retrieve parent program for trace logging
                            parent_program = (
                                self.database.get(result.parent_id) if result.parent_id else None
                            )
                            if parent_program:
                                # Determine island ID
                                island_id = child_program.metadata.get(
                                    "island", self.database.current_island
                                )

                                self.evolution_tracer.log_trace(
                                    iteration=completed_iteration,
                                    parent_program=parent_program,
                                    child_program=child_program,
                                    prompt=result.prompt,
                                    llm_response=result.llm_response,
                                    artifacts=result.artifacts,
                                    island_id=island_id,
                                    metadata={
                                        "iteration_time": result.iteration_time,
                                        "changes": child_program.metadata.get("changes", ""),
                                        # Adaptive evolution params for graph generation
                                        "mutation_type": result.mutation_type,
                                        "retries_used": result.retries_used,
                                        "llm_generation_time": result.llm_generation_time,
                                        "evaluation_time": result.evaluation_time,
                                        "prompt_chars": result.prompt_chars,
                                        "response_chars": result.response_chars,
                                        "parent_code_len": len(parent_program.code) if parent_program.code else 0,
                                        "child_code_len": len(child_program.code) if child_program.code else 0,
                                        "exploration_intensity": iteration_ctx.get("exploration_intensity"),
                                        "temperature": iteration_ctx.get("temperature"),
                                        "mode_context": iteration_ctx.get("mode_context"),
                                        "target_island": result.target_island,
                                        "parent_island": result.parent_island,
                                        "accepted": True,
                                        "model_used": result.model_used,
                                    },
                                )

                        # Log prompts
                        if result.prompt:
                            self.database.log_prompt(
                                template_key="full_rewrite_user",
                                program_id=child_program.id,
                                prompt=result.prompt,
                                responses=[result.llm_response] if result.llm_response else [],
                            )

                        # Island management
                        # get current program island id
                        island_id = child_program.metadata.get("island", self.database.current_island)
                        # use this to increment island generation
                        self.database.increment_island_generation(island_idx=island_id)

                        # Check migration
                        if self.database.should_migrate():
                            logger.info(f"Performing migration at iteration {completed_iteration}")
                            self.database.migrate_programs()
                            self.database.log_island_status()

                        # Log progress
                        queue_wait = 0.0
                        submitted_at = iteration_ctx.get("submitted_at")
                        if isinstance(submitted_at, (int, float)):
                            queue_wait = max(0.0, time.time() - submitted_at - result.iteration_time)

                        novelty_passed = False
                        effective_island = add_result.island_idx
                        if isinstance(effective_island, int) and 0 <= effective_island < len(self.database.islands):
                            novelty_passed = add_result.accepted and (
                                child_program.id in self.database.islands[effective_island]
                            )

                        logger.info(
                            "Iteration completed | iteration=%d worker=%s(pid=%s) target_island=%s child_island=%s parent=%s parent_island=%s child=%s inspirations=%d prompt_chars=%d response_chars=%d llm_seed=%s llm_time=%.2fs eval_time=%.2fs worker_time=%.2fs queue_wait=%.2fs novelty_passed=%s",
                            completed_iteration,
                            result.worker_name,
                            result.worker_pid,
                            result.target_island,
                            effective_island,
                            result.parent_id,
                            result.parent_island,
                            child_program.id,
                            result.inspiration_count,
                            result.prompt_chars,
                            result.response_chars,
                            result.llm_seed,
                            result.llm_generation_time,
                            result.evaluation_time,
                            result.iteration_time,
                            queue_wait,
                            novelty_passed,
                        )

                        if child_program.metrics:
                            metrics_str = ", ".join(
                                [
                                    f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                                    for k, v in child_program.metrics.items()
                                ]
                            )
                            logger.info(f"Metrics: {metrics_str}")

                            # Check if this is the first program without combined_score
                            if not hasattr(self, "_warned_about_combined_score"):
                                self._warned_about_combined_score = False

                            if (
                                "combined_score" not in child_program.metrics
                                and not self._warned_about_combined_score
                            ):
                                fallback_score = get_fitness_score(
                                    child_program.metrics,
                                    self.database.config.feature_dimensions,
                                    self.database.config.objectives,
                                )
                                logger.warning(
                                    f"⚠️  No 'combined_score' metric found in evaluation results. "
                                    f"Using strict fitness fallback ({fallback_score:.4f}) for evolution guidance. "
                                    f"For best results, modify your evaluator to return a 'combined_score' metric; "
                                    f"the fallback hard-fails to 0.0 when no declared objectives match."
                                )
                                self._warned_about_combined_score = True

                        # Update adaptive state
                        if self.adaptive_controller and child_program.metrics:
                            child_fitness = child_program.metrics.get("combined_score", 0.0)
                            effective_island = add_result.island_idx

                            # Phase 2: snapshot parent-vs-child op-count delta
                            # for the stagnation-diagnosis prompt BEFORE updating
                            # state. We capture every completed iteration (not
                            # just improvements) so the LLM sees the current
                            # stuck neighbourhood.
                            self._record_mutation_for_diagnosis(
                                effective_island,
                                parent_id=result.parent_id,
                                child_metrics=child_program.metrics,
                                iteration=completed_iteration,
                            )

                            delta = self.adaptive_controller.update_state(
                                effective_island, child_fitness, parent_id=result.parent_id
                            )

                            # Phase 2: record island-best trajectory + tick
                            # cool-down + maybe fire a diagnosis call.
                            self._record_trajectory_point(effective_island)
                            self.adaptive_controller.tick_diagnosis_cooldown(effective_island)
                            if (
                                self.stagnation_engine
                                and self.adaptive_controller.should_trigger_stagnation_diagnosis(
                                    effective_island
                                )
                            ):
                                self._maybe_fire_stagnation_diagnosis(
                                    effective_island, completed_iteration
                                )
                            # Record improvement for meta-guidance
                            if delta > 0 and result.parent_id and result.parent_id in self.database.programs:
                                parent_prog = self.database.programs[result.parent_id]

                                # LLM reflection: structural analysis of what changed and why
                                llm_reflection = None
                                if (
                                    self.reflection_engine
                                    and self.reflection_engine.should_reflect(delta)
                                ):
                                    metric_summary = self.adaptive_controller._reflect_on_improvement(
                                        parent_prog.code, child_program.code,
                                        parent_prog.metrics, child_program.metrics,
                                        parent_prog.metrics.get("combined_score", 0.0),
                                        child_fitness,
                                    )
                                    llm_reflection = self.reflection_engine.reflect_sync(
                                        parent_code=parent_prog.code,
                                        child_code=child_program.code,
                                        parent_metrics=parent_prog.metrics,
                                        child_metrics=child_program.metrics,
                                        metric_delta_summary=metric_summary,
                                    )

                                self.adaptive_controller.record_improvement(
                                    island_idx=effective_island,
                                    parent_code=parent_prog.code,
                                    child_code=child_program.code,
                                    parent_fitness=parent_prog.metrics.get("combined_score", 0.0),
                                    child_fitness=child_fitness,
                                    changes_description=child_program.changes_description,
                                    iteration=completed_iteration,
                                    parent_metrics=parent_prog.metrics,
                                    child_metrics=child_program.metrics,
                                    llm_reflection=llm_reflection,
                                )

                        # Check for new best
                        if self.database.best_program_id == child_program.id:
                            logger.info(
                                f"🌟 New best solution found at iteration {completed_iteration}: "
                                f"{child_program.id}"
                            )

                        # Phase 3: extraction trigger. Fires only when the child
                        # crosses the configured score threshold AND the extractor
                        # is enabled. Never fails the loop on LLM / save errors.
                        if (
                            self.pattern_extractor is not None
                            and self.pattern_kb is not None
                            and child_program.metrics
                        ):
                            try:
                                combined = float(
                                    child_program.metrics.get("combined_score", 0.0) or 0.0
                                )
                            except (TypeError, ValueError):
                                combined = 0.0
                            if self.pattern_extractor.should_extract(combined):
                                try:
                                    pattern = self.pattern_extractor.extract_sync(
                                        code=child_program.code,
                                        metrics=child_program.metrics,
                                        benchmark=os.environ.get(
                                            "REFERENCE_EXPRESSION_PATH", ""
                                        ),
                                    )
                                except Exception as exc:
                                    logger.warning("Pattern extraction threw: %s", exc)
                                    pattern = None
                                if pattern is not None:
                                    try:
                                        self.pattern_kb.save_extraction(pattern)
                                    except Exception as exc:
                                        logger.warning(
                                            "Pattern extraction save failed: %s", exc
                                        )

                        # Reset reflection window periodically
                        if (
                            self.reflection_engine
                            and self.adaptive_controller
                            and completed_iteration > 0
                            and completed_iteration % self.adaptive_controller.config.meta_pattern_window == 0
                        ):
                            self.reflection_engine.reset_window(completed_iteration)

                        # Phase 3: align extractor rate-limit window with the
                        # same meta-pattern cadence used for reflection. Prevents
                        # either engine from monopolising evaluator LLM budget
                        # inside a single window.
                        if (
                            self.pattern_extractor
                            and self.adaptive_controller
                            and completed_iteration > 0
                            and completed_iteration % self.adaptive_controller.config.meta_pattern_window == 0
                        ):
                            self.pattern_extractor.reset_window(completed_iteration)

                        # Phase 4: periodic fitness reflection. Fires at its
                        # own interval (independent of meta_pattern_window).
                        # Eligible programs = top-K of the live archive with a
                        # measured execution_time_ms and correct==1.
                        if self.fitness_reflection_engine is not None:
                            self._maybe_fire_fitness_reflection(completed_iteration)

                        # Checkpoint callback
                        # Don't checkpoint at iteration 0 (that's just the initial program)
                        if (
                            completed_iteration > 0
                            and completed_iteration % self.config.checkpoint_interval == 0
                        ):
                            logger.info(
                                f"Checkpoint interval reached at iteration {completed_iteration}"
                            )
                            self.database.log_island_status()
                            if checkpoint_callback:
                                checkpoint_callback(completed_iteration)

                        # Check target score
                        if target_score is not None and child_program.metrics:
                            if (
                                "combined_score" in child_program.metrics
                                and child_program.metrics["combined_score"] >= target_score
                            ):
                                logger.info(
                                    f"Target score {target_score} reached at iteration {completed_iteration}"
                                )
                                break

                        # Check early stopping. Fallback uses
                        # ``get_fitness_score`` instead of the old numeric
                        # average so an absent ``combined_score`` does not
                        # trigger (or suppress) early stopping based on a
                        # mixed-direction blend of unrelated diagnostics.
                        if early_stopping_enabled and child_program.metrics:
                            current_score = None
                            if self.config.early_stopping_metric in child_program.metrics:
                                current_score = child_program.metrics[self.config.early_stopping_metric]
                            elif self.config.early_stopping_metric == "combined_score":
                                current_score = get_fitness_score(
                                    child_program.metrics,
                                    self.database.config.feature_dimensions,
                                    self.database.config.objectives,
                                )
                            else:
                                logger.warning(
                                    f"Early stopping metric '{self.config.early_stopping_metric}' not found, using strict fitness fallback"
                                )
                                current_score = get_fitness_score(
                                    child_program.metrics,
                                    self.database.config.feature_dimensions,
                                    self.database.config.objectives,
                                )

                            if current_score is not None and isinstance(current_score, (int, float)):
                                # Check for improvement
                                if self.config.early_stopping_patience > 0:
                                    improvement = current_score - best_score
                                    if improvement >= self.config.convergence_threshold:
                                        best_score = current_score
                                        iterations_without_improvement = 0
                                        logger.debug(
                                            f"New best score: {best_score:.4f} (improvement: {improvement:+.4f})"
                                        )
                                    else:
                                        iterations_without_improvement += 1
                                        logger.debug(
                                            f"No improvement: {iterations_without_improvement}/{self.config.early_stopping_patience}"
                                        )

                                    # Check if we should stop
                                    if (
                                        iterations_without_improvement
                                        >= self.config.early_stopping_patience
                                    ):
                                        self.early_stopping_triggered = True
                                        logger.info(
                                            f"🛑 Early stopping triggered at iteration {completed_iteration}: "
                                            f"No improvement for {iterations_without_improvement} iterations "
                                            f"(best score: {best_score:.4f})"
                                        )
                                        break

                                else:
                                    # Event-based early stopping with a small
                                    # floating-point tolerance. Exact equality
                                    # on floats is brittle and often
                                    # unreachable in practice; combined_score
                                    # is blended from multiple components so
                                    # it never lands on an integer threshold
                                    # exactly. We treat "higher-is-better"
                                    # here because combined_score maximises.
                                    _CONVERGENCE_EPS = 1e-6
                                    if current_score >= self.config.convergence_threshold - _CONVERGENCE_EPS:
                                        best_score = current_score
                                        logger.info(
                                            f"🛑 Early stopping (event-based) triggered at iteration {completed_iteration}: "
                                            f"Task successfully solved with score {best_score:.4f}."
                                        )
                                        self.early_stopping_triggered = True
                                        break

            except FutureTimeoutError:
                logger.error(
                    "⏰ Iteration timeout | iteration=%d timeout=%.2fs evaluator_timeout=%ss target_island=%s parent=%s worker_hint=%s",
                    completed_iteration,
                    timeout_seconds,
                    self.config.evaluator.timeout,
                    iteration_ctx.get("target_island"),
                    iteration_ctx.get("parent_id"),
                    iteration_ctx.get("worker_hint"),
                )
                # Cancel the future to clean up the process
                future.cancel()
            except Exception as e:
                logger.error(
                    "Error processing result | iteration=%d target_island=%s parent=%s error=%s",
                    completed_iteration,
                    iteration_ctx.get("target_island"),
                    iteration_ctx.get("parent_id"),
                    e,
                )

            completed_iterations += 1

            # Remove completed iteration from island tracking
            for island_id, iteration_list in island_pending.items():
                if completed_iteration in iteration_list:
                    iteration_list.remove(completed_iteration)
                    break

            # Submit next iteration — UCB island selection or round-robin fallback
            if next_iteration < total_iterations and not self.shutdown_event.is_set():
                if self.adaptive_controller:
                    # UCB-based island selection (AdaEvolve Level 2)
                    selected_island = self.adaptive_controller.select_island()

                    # Dynamic island spawning on deep stagnation
                    if self.adaptive_controller.should_spawn_island():
                        new_idx = self.adaptive_controller.spawn_island()
                        # Phase 2: extend per-island tracking buffers
                        self._ensure_island_tracking(new_idx)
                        # Add new island to database
                        if new_idx >= len(self.database.islands):
                            self.database.islands.append(set())
                            self.database.island_feature_maps.append({})
                            self.database.island_cell_objectives.append({})
                            self.database.island_best_programs.append(None)
                            self.database.island_generations.append(0)
                            self.database._expression_hashes.append(set())
                            self.num_islands = len(self.database.islands)
                            island_pending[new_idx] = []
                            # Seed with global best
                            best = self.database.get_best_program()
                            if best:
                                import uuid as _uuid
                                seed = Program(
                                    id=str(_uuid.uuid4()), code=best.code,
                                    language=best.language, parent_id=best.id,
                                    generation=best.generation,
                                    metrics=best.metrics.copy(),
                                    metadata={**best.metadata, "island": new_idx, "spawned": True},
                                )
                                self.database.add(seed, target_island=new_idx)
                                # Initialize adaptive state for new island
                                self.adaptive_controller.initialize_island_fitness(
                                    new_idx, best.metrics.get("combined_score", 0.0)
                                )
                            logger.info("Spawned new island %d in database", new_idx)
                        selected_island = new_idx

                    # Ensure island_pending exists for selected island
                    if selected_island not in island_pending:
                        island_pending[selected_island] = []

                    future = self._submit_iteration(next_iteration, selected_island)
                    if future:
                        pending_futures[next_iteration] = future
                        island_pending[selected_island].append(next_iteration)
                        next_iteration += 1
                else:
                    # Fallback: round-robin island balance
                    for island_id in range(self.num_islands):
                        if (
                            len(island_pending.get(island_id, [])) < batch_per_island
                            and next_iteration < total_iterations
                            and not self.shutdown_event.is_set()
                        ):
                            future = self._submit_iteration(next_iteration, island_id)
                            if future:
                                pending_futures[next_iteration] = future
                                island_pending[island_id].append(next_iteration)
                                next_iteration += 1
                                break

        # Handle shutdown
        if self.shutdown_event.is_set():
            logger.info("Shutdown requested, canceling remaining evaluations...")
            for future in pending_futures.values():
                future.cancel()

        # Log completion reason
        if self.early_stopping_triggered:
            logger.info("✅ Evolution completed - Early stopping triggered due to convergence")
        elif self.shutdown_event.is_set():
            logger.info("✅ Evolution completed - Shutdown requested")
        else:
            logger.info("✅ Evolution completed - Maximum iterations reached")

        return self.database.get_best_program()

    def _determine_mode(self, exploration_intensity: float) -> str:
        """Map exploration intensity to a mode name for prompt context.

        Low I_t (productive island)  → exploitation
        High I_t (stagnant island)   → exploration
        Middle range                 → random
        """
        cfg = self.adaptive_controller.config
        # Divide the [i_min, i_max] range into thirds
        low_threshold = cfg.i_min + (cfg.i_max - cfg.i_min) / 3.0
        high_threshold = cfg.i_min + 2.0 * (cfg.i_max - cfg.i_min) / 3.0
        if exploration_intensity <= low_threshold:
            return "exploitation"
        elif exploration_intensity >= high_threshold:
            return "exploration"
        return "random"

    def _generate_breakthrough_guidance(self, iteration: int) -> Optional[str]:
        """Generate LLM-based breakthrough guidance when search is stagnant.

        Calls the evaluator LLM with guidance_system_message + guidance_user
        templates, parses the JSON response, and formats each idea into the
        breakthrough_guidance template.  Result is cached until the next
        meta_pattern_window boundary.
        """
        if not self._guidance_llm or not self._guidance_templates:
            return None

        # Rate-limit: one guidance call per meta_pattern_window
        window = self.adaptive_controller.config.meta_pattern_window
        if iteration - self._guidance_iteration < window:
            return self._cached_guidance

        # Need guidance_system_message and guidance_user templates
        try:
            sys_msg = self._guidance_templates.get_template("guidance_system_message")
            user_tmpl = self._guidance_templates.get_template("guidance_user")
            bt_tmpl = self._guidance_templates.get_template("breakthrough_guidance")
        except ValueError:
            logger.debug("Guidance templates not available, skipping")
            return None

        # Build user prompt with current best and recent failures
        best = self.database.get_best_program()
        if not best:
            return None

        best_metrics_lines = []
        for k, v in best.metrics.items():
            if isinstance(v, (int, float)):
                best_metrics_lines.append(f"{k}: {v}")
        best_metrics_str = "\n".join(best_metrics_lines)

        # Gather recent failed attempts from the last meta_pattern_window iterations
        failed_strs = []
        recent = self.adaptive_controller._recent_improvements[-window:]
        for r in recent[-5:]:
            desc = r.get("description", "")
            reflection = r.get("reflection", "")
            failed_strs.append(f"- {desc}: {reflection}")
        failed_text = "\n".join(failed_strs) if failed_strs else "No recent attempts recorded."

        user_prompt = user_tmpl.format(
            language=self.config.language,
            best_program=best.code[:4000],
            best_metrics=best_metrics_str,
            failed_attempts=failed_text,
        )

        # Call evaluator LLM
        import asyncio
        import json as _json

        try:
            response = asyncio.run(
                self._guidance_llm.generate_with_context(
                    system_message=sys_msg,
                    messages=[{"role": "user", "content": user_prompt}],
                    temperature=0.4,
                    max_tokens=1000,
                )
            )
        except Exception as exc:
            logger.warning("Guidance LLM call failed: %s", exc)
            return None

        if not response:
            return None

        # Parse JSON array from response
        import re

        json_match = re.search(r"\[[\s\S]*\]", response)
        if not json_match:
            logger.warning("Guidance response did not contain a JSON array")
            return None

        try:
            ideas = _json.loads(json_match.group())
        except _json.JSONDecodeError as exc:
            logger.warning("Guidance JSON parse failed: %s", exc)
            return None

        # Format each idea into breakthrough_guidance template
        guidance_parts = []
        for idea in ideas[:3]:  # Cap at 3 ideas
            try:
                part = bt_tmpl.format(
                    idea=idea.get("idea", ""),
                    description=idea.get("description", ""),
                    target_objective=idea.get("target_objective", "both"),
                    trade_off=idea.get("trade_off", "none"),
                    cautions=idea.get("cautions", ""),
                )
                guidance_parts.append(part)
            except (KeyError, TypeError):
                continue

        if not guidance_parts:
            return None

        self._cached_guidance = "\n\n".join(guidance_parts)
        self._guidance_iteration = iteration
        logger.info(
            "Breakthrough guidance generated | iteration=%d ideas=%d",
            iteration, len(guidance_parts),
        )
        return self._cached_guidance

    # ------------------------------------------------------------------
    # Phase 2: stagnation diagnosis helpers
    # ------------------------------------------------------------------

    def _ensure_island_tracking(self, island_idx: int) -> None:
        """Extend per-island buffers to cover ``island_idx`` (used after
        ``spawn_island`` adds new islands dynamically)."""
        while len(self._recent_mutations_per_island) <= island_idx:
            self._recent_mutations_per_island.append([])
        while len(self._score_trajectory_per_island) <= island_idx:
            self._score_trajectory_per_island.append([])

    def _record_mutation_for_diagnosis(
        self,
        island_idx: int,
        parent_id: Optional[str],
        child_metrics: Dict[str, Any],
        iteration: int,
    ) -> None:
        """Append one (parent_ops, child_ops, delta_score) triple to the
        per-island ring buffer. Silently ignores missing parent or op-counts —
        the diagnosis prompt tolerates partial history.
        """
        if island_idx < 0:
            return
        self._ensure_island_tracking(island_idx)
        parent_ops: Dict[str, int] = {}
        parent_score = 0.0
        if parent_id and parent_id in self.database.programs:
            p = self.database.programs[parent_id]
            parent_ops = dict(p.metrics.get("operation_counts") or {})
            parent_score = float(p.metrics.get("combined_score", 0.0) or 0.0)
        child_ops = dict(child_metrics.get("operation_counts") or {})
        child_score = float(child_metrics.get("combined_score", 0.0) or 0.0)

        entry = {
            "iteration": iteration,
            "parent_ops": parent_ops,
            "child_ops": child_ops,
            "delta_score": child_score - parent_score,
        }
        buf = self._recent_mutations_per_island[island_idx]
        buf.append(entry)
        if len(buf) > self._recent_mutations_ring_size:
            del buf[: len(buf) - self._recent_mutations_ring_size]

    def _record_trajectory_point(self, island_idx: int) -> None:
        """Append the current island-best combined_score to the trajectory ring."""
        if island_idx < 0 or not self.adaptive_controller:
            return
        self._ensure_island_tracking(island_idx)
        state = self.adaptive_controller.islands[island_idx]
        buf = self._score_trajectory_per_island[island_idx]
        buf.append(float(state.f_best))
        if len(buf) > self._trajectory_ring_size:
            del buf[: len(buf) - self._trajectory_ring_size]

    def _get_island_best_metrics(self, island_idx: int) -> Dict[str, Any]:
        """Return the metrics dict of the current island-best program, or {}."""
        if island_idx >= len(self.database.island_best_programs):
            return {}
        best_id = self.database.island_best_programs[island_idx]
        if not best_id or best_id not in self.database.programs:
            return {}
        return dict(self.database.programs[best_id].metrics)

    def _get_island_archive_metrics(
        self, island_idx: int, k: int
    ) -> List[Dict[str, Any]]:
        """Return the top-k archive members' metrics for ``island_idx`` (best first)."""
        if island_idx >= len(self.database.islands):
            return []
        ids = list(self.database.islands[island_idx])
        programs = [
            self.database.programs[pid] for pid in ids if pid in self.database.programs
        ]
        programs.sort(
            key=lambda p: p.metrics.get("combined_score", 0.0),
            reverse=True,
        )
        return [dict(p.metrics) for p in programs[:k]]

    def _maybe_fire_stagnation_diagnosis(
        self, island_idx: int, iteration: int
    ) -> None:
        """Build the diagnosis context, fire one LLM call, and open a
        break_basin window on success. Never raises — failures are logged
        and the trigger is deferred to the next eligible iteration (the
        stagnation counter keeps rising, so a subsequent call will retry).
        """
        if not self.stagnation_engine or not self.adaptive_controller:
            return

        cfg = self.stagnation_engine.config
        best_metrics = self._get_island_best_metrics(island_idx)
        archive_metrics = self._get_island_archive_metrics(
            island_idx, cfg.top_archive_window
        )
        self._ensure_island_tracking(island_idx)
        recent_mutations = list(self._recent_mutations_per_island[island_idx])
        trajectory = list(self._score_trajectory_per_island[island_idx])

        logger.info(
            "Firing stagnation diagnosis | island=%d iter=%d archive_size=%d mutations_logged=%d",
            island_idx, iteration, len(archive_metrics), len(recent_mutations),
        )

        diagnosis = self.stagnation_engine.diagnose_sync(
            best_metrics=best_metrics,
            archive_metrics=archive_metrics,
            recent_mutations=recent_mutations,
            score_trajectory=trajectory,
        )
        if diagnosis is None:
            logger.warning(
                "Stagnation diagnosis returned None on island %d — skipping break_basin",
                island_idx,
            )
            return

        # Even an empty parsed diagnosis opens the window — the break_basin
        # prompt still hides the parent, which is itself the primary
        # anti-anchoring mechanism.
        self.adaptive_controller.begin_break_basin(island_idx, diagnosis.to_dict())

    def _select_break_basin_donor(
        self, island_idx: int
    ) -> Optional[Program]:
        """Pick a structurally distant archive donor for a break_basin mutation.

        Uses the Phase 1 ``max_min_structural_selection`` helper anchored on the
        island's current best. Searches across all archive programs (not just
        this island) — the donor is meant to be outside the stuck basin.
        Returns ``None`` if no candidate with operation_counts is available.
        """
        from fhe_evolve.utils.code_utils import max_min_structural_selection

        best_metrics = self._get_island_best_metrics(island_idx)
        if not best_metrics:
            return None

        candidates: List[Tuple[str, Dict[str, Any]]] = []
        for pid, prog in self.database.programs.items():
            ops = prog.metrics.get("operation_counts") or {}
            if not isinstance(ops, dict) or not ops:
                continue
            candidates.append((pid, dict(prog.metrics)))

        if not candidates:
            return None

        picks = max_min_structural_selection(
            candidates, n=1, anchors=[best_metrics]
        )
        if not picks:
            return None
        donor_id = picks[0]
        return self.database.programs.get(donor_id)

    # ------------------------------------------------------------------
    # Phase 4: periodic fitness reflection
    # ------------------------------------------------------------------

    def _collect_fitness_reflection_programs(
        self, top_k: int = 20
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Return (top programs as dicts, reference_metrics dict).

        Eligibility filtering is done inside the engine — here we just return
        candidates in descending score order, capped at ``top_k``. Reference
        is the global best's metrics (used for ratio baselines in the formula).
        """
        candidates: List[Dict[str, Any]] = []
        for prog in self.database.programs.values():
            if not prog.metrics:
                continue
            candidates.append(dict(prog.metrics))
        candidates.sort(
            key=lambda m: -float(m.get("combined_score", 0.0) or 0.0)
        )
        candidates = candidates[:top_k]

        reference: Dict[str, Any] = {}
        best = self.database.get_best_program()
        if best and best.metrics:
            reference = dict(best.metrics)
        return candidates, reference

    def _maybe_fire_fitness_reflection(self, iteration: int) -> None:
        """Call the reflection engine if the interval + eligibility gate pass.

        Wraps every step in a try/except so LLM or parsing failures never
        disturb the evolution loop. Proposals land in
        ``engine.history`` for persistence at checkpoint time.
        """
        engine = self.fitness_reflection_engine
        if engine is None:
            return

        from fhe_evolve.fitness_reflection import _filter_eligible_programs

        candidates, reference = self._collect_fitness_reflection_programs()
        eligible = _filter_eligible_programs(candidates)
        if not engine.should_reflect(iteration, len(eligible)):
            return

        try:
            proposal = engine.reflect_sync(iteration, eligible, reference)
        except Exception as exc:
            logger.warning("Fitness reflection threw: %s", exc)
            return
        if proposal is None:
            return
        # Persist proposal JSON next to checkpoints so the user can apply it
        # between runs without re-reading log output.
        try:
            import json as _json
            import os as _os

            out_dir = _os.path.join(
                getattr(self, "_fitness_reflection_dir", "fitness_reflection")
            )
            _os.makedirs(out_dir, exist_ok=True)
            path = _os.path.join(out_dir, f"proposal_{iteration:06d}.json")
            with open(path, "w") as f:
                _json.dump(proposal.to_dict(), f, indent=2)
            logger.info("Fitness reflection proposal saved | path=%s", path)
        except Exception as exc:
            logger.warning("Failed to persist fitness reflection proposal: %s", exc)

    def _submit_iteration(
        self, iteration: int, island_id: Optional[int] = None
    ) -> Optional[Future]:
        """Submit an iteration to the process pool, optionally pinned to a specific island"""
        try:
            # Use specified island or current island
            target_island = island_id if island_id is not None else self.database.current_island

            # Adaptive parameters for the worker
            adaptive_params = {}
            is_crossover = False
            crossover_parent2 = None

            if self.adaptive_controller:
                ac = self.adaptive_controller

                # Compute exploration intensity for this island
                exploration_intensity = ac.compute_exploration_intensity(target_island)
                temperature = ac.compute_adaptive_temperature(target_island)

                # Phase 2: break_basin suppresses the crossover coin-flip. We want
                # the entire break_basin window to use the anti-anchoring prompt,
                # not to occasionally bounce back into a parent-anchored crossover.
                in_break_basin = ac.in_break_basin(target_island)

                # Decide crossover vs rewrite (disabled during break_basin)
                is_crossover = False if in_break_basin else ac.should_crossover()

                # Get evaluation feedback from island best — include reference metrics for context
                eval_feedback = ""
                best_id = self.database.island_best_programs[target_island] if target_island < len(self.database.island_best_programs) else None
                if best_id and best_id in self.database.programs:
                    from fhe_evolve.adaptive import AdaptiveController as AC
                    best_prog = self.database.programs[best_id]
                    # Use global best as reference for relative comparison
                    ref_metrics = None
                    global_best = self.database.get_best_program()
                    if global_best and global_best.id != best_id:
                        ref_metrics = global_best.metrics
                    eval_feedback = AC.synthesize_evaluation_feedback(
                        best_prog.metrics,
                        reference_metrics=ref_metrics,
                    )

                # Get meta hints
                meta_hints_list = ac.get_meta_hints()
                meta_hints = "\n".join(f"- {h}" for h in meta_hints_list) if meta_hints_list else ""

                # Determine search mode for prompt context
                mode_name = self._determine_mode(exploration_intensity)

                # Breakthrough guidance on global stagnation
                guidance_text = ""
                if ac.check_global_stagnation():
                    guidance_text = self._generate_breakthrough_guidance(iteration) or ""

                # Phase 3: pattern-memory retrieval. Match against the CURRENT
                # island-best expression (the thing the LLM is about to
                # mutate). We pre-render the applicable_patterns section here
                # so the worker just sees a string — avoids shipping the full
                # Pattern / PatternMatch objects across the process boundary.
                applicable_patterns_text = ""
                if self.pattern_matcher is not None:
                    best_id = (
                        self.database.island_best_programs[target_island]
                        if target_island < len(self.database.island_best_programs)
                        else None
                    )
                    if best_id and best_id in self.database.programs:
                        from fhe_evolve.prompt.sampler import format_applicable_patterns

                        matches = self.pattern_matcher.match(
                            self.database.programs[best_id].code
                        )
                        applicable_patterns_text = format_applicable_patterns(matches)

                adaptive_params = {
                    "temperature_override": temperature,
                    "evaluation_feedback": eval_feedback,
                    "meta_hints": meta_hints,
                    "is_crossover": is_crossover,
                    "max_retries": ac.config.max_retries_on_parse_fail,
                    "mode_name": mode_name,
                    "guidance_text": guidance_text,
                    "applicable_patterns": applicable_patterns_text,
                }

                # Phase 2: attach break_basin context if this island is inside
                # an open window. Donor selection is deferred to just before
                # submit so the picked donor reflects the current archive.
                if in_break_basin:
                    donor = self._select_break_basin_donor(target_island)
                    if donor is None:
                        logger.warning(
                            "Break-basin window open on island %d but no donor "
                            "candidate found; falling back to standard rewrite",
                            target_island,
                        )
                        in_break_basin = False
                    else:
                        adaptive_params["mutation_mode"] = "break_basin"
                        adaptive_params["break_basin_donor_id"] = donor.id
                        adaptive_params["break_basin_diagnosis"] = (
                            ac.get_active_diagnosis(target_island) or {}
                        )
                        adaptive_params["break_basin_stagnation_threshold"] = (
                            ac.config.stagnation_threshold
                        )
            else:
                exploration_intensity = None
                mode_name = None
                in_break_basin = False

            # Sample parent (with adaptive weighting if available)
            if is_crossover:
                parent, crossover_parent2, inspirations = self.database.sample_crossover_parents(
                    island_id=target_island,
                    adaptive_controller=self.adaptive_controller,
                )
                adaptive_params["crossover_parent_id"] = crossover_parent2.id if crossover_parent2 else None
            else:
                parent, inspirations = self.database.sample_from_island(
                    island_id=target_island,
                    num_inspirations=self.config.prompt.num_top_programs,
                    exploration_intensity=exploration_intensity,
                    adaptive_controller=self.adaptive_controller,
                )

            parent_island = parent.metadata.get("island", self.database.current_island)
            inspiration_ids = [insp.id for insp in inspirations]

            # Phase 2: consume a break_basin slot once per submitted iteration.
            # Placed here (post-sample, pre-submit) so that if a donor was picked
            # and the prompt will actually be a break_basin prompt, the lifecycle
            # counter advances exactly once per break_basin submission.
            if self.adaptive_controller and adaptive_params.get("mutation_mode") == "break_basin":
                self.adaptive_controller.consume_break_basin_slot(target_island)

            mutation_type = "crossover" if is_crossover else "rewrite"
            if adaptive_params.get("mutation_mode") == "break_basin":
                mutation_type = "break_basin"
            logger.info(
                "Submitting iteration | iteration=%d target_island=%s parent=%s parent_island=%s inspirations=%d island_population=%d total_programs=%d mutation=%s",
                iteration,
                target_island,
                parent.id,
                parent_island,
                len(inspiration_ids),
                len(self.database.islands[target_island]) if target_island < len(self.database.islands) else 0,
                len(self.database.programs),
                mutation_type,
            )

            # Create database snapshot
            db_snapshot = self._create_database_snapshot()
            db_snapshot["sampling_island"] = target_island
            db_snapshot["adaptive_params"] = adaptive_params

            # Submit to process pool
            future = self.executor.submit(
                _run_iteration_worker,
                iteration,
                db_snapshot,
                parent.id,
                inspiration_ids,
            )

            self._iteration_context[iteration] = {
                "submitted_at": time.time(),
                "target_island": target_island,
                "parent_id": parent.id,
                "parent_island": parent_island,
                "inspiration_count": len(inspiration_ids),
                "worker_hint": "process-pool",
                "mutation_type": mutation_type,
                # Adaptive params for per-iteration trace logging
                "exploration_intensity": exploration_intensity,
                "temperature": adaptive_params.get("temperature_override") if adaptive_params else None,
                "mode_context": mode_name if self.adaptive_controller else None,
            }

            return future

        except Exception as e:
            logger.error("Error submitting iteration %d: %s", iteration, e)
            return None
