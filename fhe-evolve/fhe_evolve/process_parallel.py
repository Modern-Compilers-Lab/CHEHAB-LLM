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
from fhe_evolve.utils.metrics_utils import safe_numeric_average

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
    llm_config = LLMConfig(**llm_dict)

    # Create other configs
    prompt_config = PromptConfig(**config_dict["prompt"])
    database_config = DatabaseConfig(**config_dict["database"])
    evaluator_config = EvaluatorConfig(**config_dict["evaluator"])

    _worker_config = Config(
        llm=llm_config,
        prompt=prompt_config,
        database=database_config,
        evaluator=evaluator_config,
        **{
            k: v
            for k, v in config_dict.items()
            if k not in ["llm", "prompt", "database", "evaluator"]
        },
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
    """Run a single iteration in a worker process"""
    try:
        import os

        worker_pid = os.getpid()
        worker_name = mp.current_process().name
        worker_start = time.time()
        sampling_island = db_snapshot.get("sampling_island")

        # Lazy initialization
        _lazy_init_worker_components()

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

        logger.info(
            "Worker iteration start | iteration=%d worker=%s(pid=%d) sampling_island=%s parent=%s parent_island=%s inspirations=%d programs_snapshot=%d island_population=%d",
            iteration,
            worker_name,
            worker_pid,
            sampling_island,
            parent_id,
            parent_island,
            len(inspirations),
            len(programs),
            len(island_programs),
        )

        # Sort by metrics for top programs
        island_programs.sort(
            key=lambda p: p.metrics.get("combined_score", safe_numeric_average(p.metrics)),
            reverse=True,
        )

        # Use config values for limits instead of hardcoding
        # Programs for LLM display (includes both top and diverse for inspiration)
        programs_for_prompt = island_programs[
            : _worker_config.prompt.num_top_programs + _worker_config.prompt.num_diverse_programs
        ]
        # Best programs only (for previous attempts section, focused on top performers)
        best_programs_only = island_programs[: _worker_config.prompt.num_top_programs]

        # Build prompt (always full-expression mode)
        prompt_start = time.time()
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
        )
        prompt_build_time = time.time() - prompt_start
        prompt_chars = len(prompt.get("system", "")) + len(prompt.get("user", ""))
        logger.info(
            "Worker prompt built | iteration=%d worker=%s(pid=%d) parent_island=%s prompt_chars=%d build_time=%.2fs top_context=%d inspirations=%d",
            iteration,
            worker_name,
            worker_pid,
            parent_island,
            prompt_chars,
            prompt_build_time,
            len(programs_for_prompt),
            len(inspirations),
        )

        llm_generation_time = 0.0
        evaluation_time = 0.0

        # Generate code modification (sync wrapper for async)
        llm_seed = None
        llm_start = time.time()
        try:
            llm_response = asyncio.run(
                _worker_llm_ensemble.generate_with_context(
                    system_message=prompt["system"],
                    messages=[{"role": "user", "content": prompt["user"]}],
                )
            )
            llm_generation_time = time.time() - llm_start
            logger.info(
                "Worker LLM complete | iteration=%d worker=%s(pid=%d) seed=%s response_chars=%d llm_time=%.2fs",
                iteration,
                worker_name,
                worker_pid,
                llm_seed,
                len(llm_response) if llm_response else 0,
                llm_generation_time,
            )
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return SerializableResult(
                error=f"LLM generation failed: {str(e)}",
                iteration=iteration,
                target_island=sampling_island,
                parent_island=parent_island,
                worker_pid=worker_pid,
                worker_name=worker_name,
                inspiration_count=len(inspirations),
                llm_seed=llm_seed,
                prompt_chars=prompt_chars,
                llm_generation_time=time.time() - llm_start,
            )

        # Check for None response
        if llm_response is None:
            return SerializableResult(
                error="LLM returned None response",
                iteration=iteration,
                target_island=sampling_island,
                parent_island=parent_island,
                worker_pid=worker_pid,
                worker_name=worker_name,
                inspiration_count=len(inspirations),
                llm_seed=llm_seed,
                prompt_chars=prompt_chars,
                llm_generation_time=llm_generation_time,
            )

        # Parse response (always full expression mode)
        from fhe_evolve.utils.code_utils import parse_full_expression

        child_code = parse_full_expression(llm_response, _worker_config.language)
        if not child_code:
            return SerializableResult(
                error="No valid expression found in response",
                iteration=iteration,
                target_island=sampling_island,
                parent_island=parent_island,
                worker_pid=worker_pid,
                worker_name=worker_name,
                inspiration_count=len(inspirations),
                llm_seed=llm_seed,
                prompt_chars=prompt_chars,
                response_chars=len(llm_response),
                llm_generation_time=llm_generation_time,
            )

        changes_summary = "Full expression rewrite"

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
                llm_seed=llm_seed,
                prompt_chars=prompt_chars,
                response_chars=len(llm_response),
                llm_generation_time=llm_generation_time,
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
            },
        )

        iteration_time = time.time() - worker_start

        # Get target island from snapshot (where child should be placed)
        target_island = sampling_island

        logger.info(
            "Worker iteration complete | iteration=%d worker=%s(pid=%d) parent=%s parent_island=%s target_island=%s child=%s metrics_keys=%d llm_time=%.2fs eval_time=%.2fs total_time=%.2fs",
            iteration,
            worker_name,
            worker_pid,
            parent.id,
            parent_island,
            target_island,
            child_id,
            len(child_metrics) if child_metrics else 0,
            llm_generation_time,
            evaluation_time,
            iteration_time,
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
            response_chars=len(llm_response),
            llm_generation_time=llm_generation_time,
            evaluation_time=evaluation_time,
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

        logger.info(f"Initialized process parallel controller with {self.num_workers} workers")

    def _serialize_config(self, config: Config) -> dict:
        """Serialize config object to a dictionary that can be pickled"""

        return {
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

        # Submit initial batch - distribute across islands
        batch_per_island = max(1, batch_size // self.num_islands) if batch_size > 0 else 0
        current_iteration = start_iteration

        # Round-robin distribution across islands
        for island_id in range(self.num_islands):
            for _ in range(batch_per_island):
                if current_iteration < total_iterations:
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
                                avg_score = safe_numeric_average(child_program.metrics)
                                logger.warning(
                                    f"⚠️  No 'combined_score' metric found in evaluation results. "
                                    f"Using average of all numeric metrics ({avg_score:.4f}) for evolution guidance. "
                                    f"For better evolution results, please modify your evaluator to return a 'combined_score' "
                                    f"metric that properly weights different aspects of program performance."
                                )
                                self._warned_about_combined_score = True

                        # Check for new best
                        if self.database.best_program_id == child_program.id:
                            logger.info(
                                f"🌟 New best solution found at iteration {completed_iteration}: "
                                f"{child_program.id}"
                            )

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

                        # Check early stopping
                        if early_stopping_enabled and child_program.metrics:
                            # Get the metric to track for early stopping
                            current_score = None
                            if self.config.early_stopping_metric in child_program.metrics:
                                current_score = child_program.metrics[self.config.early_stopping_metric]
                            elif self.config.early_stopping_metric == "combined_score":
                                # Default metric not found, use safe average (standard pattern)
                                current_score = safe_numeric_average(child_program.metrics)
                            else:
                                # User specified a custom metric that doesn't exist
                                logger.warning(
                                    f"Early stopping metric '{self.config.early_stopping_metric}' not found, using safe numeric average"
                                )
                                current_score = safe_numeric_average(child_program.metrics)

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
                                    # Event-based early stopping
                                    if current_score == self.config.convergence_threshold:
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

            # Submit next iterations maintaining island balance
            for island_id in range(self.num_islands):
                if (
                    len(island_pending[island_id]) < batch_per_island
                    and next_iteration < total_iterations
                    and not self.shutdown_event.is_set()
                ):
                    future = self._submit_iteration(next_iteration, island_id)
                    if future:
                        pending_futures[next_iteration] = future
                        island_pending[island_id].append(next_iteration)
                        next_iteration += 1
                        break  # Only submit one iteration per completion to maintain balance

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

    def _submit_iteration(
        self, iteration: int, island_id: Optional[int] = None
    ) -> Optional[Future]:
        """Submit an iteration to the process pool, optionally pinned to a specific island"""
        try:
            # Use specified island or current island
            target_island = island_id if island_id is not None else self.database.current_island

            # Use thread-safe sampling that doesn't modify shared state
            # This fixes the race condition from GitHub issue #246
            parent, inspirations = self.database.sample_from_island(
                island_id=target_island, num_inspirations=self.config.prompt.num_top_programs
            )

            parent_island = parent.metadata.get("island", self.database.current_island)
            inspiration_ids = [insp.id for insp in inspirations]
            logger.info(
                "Submitting iteration | iteration=%d target_island=%s parent=%s parent_island=%s inspirations=%d island_population=%d total_programs=%d",
                iteration,
                target_island,
                parent.id,
                parent_island,
                len(inspiration_ids),
                len(self.database.islands[target_island]) if target_island < len(self.database.islands) else 0,
                len(self.database.programs),
            )

            # Create database snapshot
            db_snapshot = self._create_database_snapshot()
            db_snapshot["sampling_island"] = target_island  # Mark which island this is for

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
            }

            return future

        except Exception as e:
            logger.error("Error submitting iteration %d: %s", iteration, e)
            return None
