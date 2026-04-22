"""
Main controller for FHE-Evolve.

Orchestrates the evolutionary optimisation loop for veclang expressions.
Always full-expression mode (no diffs). Loads pluggable
validator via config.
"""

import logging
import os
import shutil
import signal
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fhe_evolve.config import Config
from fhe_evolve.database import Program, ProgramDatabase
from fhe_evolve.evaluator import Evaluator
from fhe_evolve.evolution_trace import EvolutionTracer
from fhe_evolve.expression_validator import load_expression_validator
from fhe_evolve.llm.ensemble import LLMEnsemble
from fhe_evolve.logging_utils import configure_root_logging
from fhe_evolve.process_parallel import ProcessParallelController
from fhe_evolve.prompt.sampler import PromptSampler
from fhe_evolve.utils.format_utils import format_metrics_safe

logger = logging.getLogger(__name__)


def _format_metrics(metrics: Dict[str, Any]) -> str:
    """Safely format metrics, handling both numeric and string values"""
    formatted_parts = []
    for name, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                formatted_parts.append(f"{name}={value:.4f}")
            except (ValueError, TypeError):
                formatted_parts.append(f"{name}={value}")
        else:
            formatted_parts.append(f"{name}={value}")
    return ", ".join(formatted_parts)


class FHEEvolve:
    """
    Main controller for FHE-Evolve.

    Orchestrates the evolution process for FHE veclang expressions.
    Always full-expression mode (no diffs). Supports pluggable
    validator via config.
    """

    def __init__(
        self,
        initial_program_path: str,
        evaluation_file: str,
        config: Config,
        output_dir: Optional[str] = None,
    ):
        self.config = config

        self.output_dir = output_dir or os.path.join(
            os.path.dirname(initial_program_path), "fhe_evolve_output"
        )
        os.makedirs(self.output_dir, exist_ok=True)

        self._setup_logging()
        self._setup_manual_mode_queue()

        # Set random seed
        if self.config.random_seed is not None:
            import hashlib
            import random
            import numpy as np

            random.seed(self.config.random_seed)
            np.random.seed(self.config.random_seed)

            base_seed = str(self.config.random_seed).encode("utf-8")
            llm_seed = int(hashlib.md5(base_seed + b"llm").hexdigest()[:8], 16) % (2**31)
            self.config.llm.random_seed = llm_seed
            for model_cfg in self.config.llm.models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed
            for model_cfg in self.config.llm.evaluator_models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed

            logger.info(f"Set random seed to {self.config.random_seed}")

        # Load initial program and set it as the evaluator's reference expression
        self.initial_program_path = initial_program_path
        self.initial_program_code = self._load_initial_program()
        os.environ["REFERENCE_EXPRESSION_PATH"] = str(Path(initial_program_path).resolve())

        # Default language is veclang; override from config
        if not self.config.language:
            self.config.language = "veclang"

        # File extension from initial program
        self.file_extension = os.path.splitext(initial_program_path)[1]
        if not self.file_extension:
            self.file_extension = self.config.file_suffix or ".vec"
        elif not self.file_extension.startswith("."):
            self.file_extension = f".{self.file_extension}"
        if not hasattr(self.config, "file_suffix") or self.config.file_suffix == ".vec":
            self.config.file_suffix = self.file_extension

        # Load pluggable components
        self.expression_validator = load_expression_validator(self.config.expression_validator_module)

        # Initialize LLM ensembles
        self.llm_ensemble = LLMEnsemble(self.config.llm.models)
        self.llm_evaluator_ensemble = LLMEnsemble(self.config.llm.evaluator_models)

        self.prompt_sampler = PromptSampler(self.config.prompt)
        self.evaluator_prompt_sampler = PromptSampler(self.config.prompt)
        self.evaluator_prompt_sampler.set_templates("evaluator_system_message")

        # Database (no embedding/novelty LLM)
        if self.config.random_seed is not None:
            self.config.database.random_seed = self.config.random_seed
        self.database = ProgramDatabase(self.config.database)

        self.evaluator = Evaluator(
            self.config.evaluator,
            evaluation_file,
            self.llm_evaluator_ensemble,
            self.evaluator_prompt_sampler,
            database=self.database,
            suffix=Path(self.initial_program_path).suffix,
        )
        self.evaluation_file = evaluation_file

        logger.info(f"Initialized FHEEvolve with {initial_program_path}")

        # Evolution tracer
        if self.config.evolution_trace.enabled:
            trace_output_path = self.config.evolution_trace.output_path
            if not trace_output_path:
                trace_output_path = os.path.join(
                    self.output_dir, f"evolution_trace.{self.config.evolution_trace.format}"
                )
            self.evolution_tracer = EvolutionTracer(
                output_path=trace_output_path,
                format=self.config.evolution_trace.format,
                include_code=self.config.evolution_trace.include_code,
                include_prompts=self.config.evolution_trace.include_prompts,
                enabled=True,
                buffer_size=self.config.evolution_trace.buffer_size,
                compress=self.config.evolution_trace.compress,
            )
            logger.info(f"Evolution tracing enabled: {trace_output_path}")
        else:
            self.evolution_tracer = None

        self.parallel_controller = None

    def _setup_logging(self) -> None:
        log_dir = self.config.log_dir or os.path.join(self.output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)

        log_file = os.path.join(log_dir, f"fhe_evolve_{time.strftime('%Y%m%d_%H%M%S')}.log")
        configure_root_logging(
            level=self.config.log_level,
            log_file=log_file,
            add_console=True,
            reset_managed_handlers=True,
        )

        logger.info(f"Logging to {log_file}")

    def _setup_manual_mode_queue(self) -> None:
        if not bool(getattr(self.config.llm, "manual_mode", False)):
            return
        qdir = Path(self.output_dir).expanduser().resolve() / "manual_tasks_queue"
        if qdir.exists():
            shutil.rmtree(qdir)
        qdir.mkdir(parents=True, exist_ok=True)
        self.config.llm._manual_queue_dir = str(qdir)
        for model_cfg in self.config.llm.models:
            model_cfg._manual_queue_dir = str(qdir)
        for model_cfg in self.config.llm.evaluator_models:
            model_cfg._manual_queue_dir = str(qdir)
        logger.info(f"Manual mode enabled. Queue dir: {qdir}")

    def _load_initial_program(self) -> str:
        with open(self.initial_program_path, "r") as f:
            program = f.read()
        logger.info(
            "Loaded initial program | path=%s chars=%d",
            self.initial_program_path,
            len(program),
        )
        return program

    async def run(
        self,
        iterations: Optional[int] = None,
        target_score: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Program]:
        """Run the evolution process."""
        max_iterations = iterations or self.config.max_iterations
        logger.info(
            "Run configuration | requested_iterations=%s resolved_iterations=%s target_score=%s workers=%s islands=%s checkpoint_interval=%s",
            iterations,
            max_iterations,
            target_score,
            self.config.evaluator.parallel_evaluations,
            self.config.database.num_islands,
            self.config.checkpoint_interval,
        )

        start_iteration = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            self._load_checkpoint(checkpoint_path)
            start_iteration = self.database.last_iteration + 1
            logger.info(f"Resuming from checkpoint at iteration {start_iteration}")
        else:
            start_iteration = self.database.last_iteration

        should_add_initial = (
            start_iteration == 0
            and len(self.database.programs) == 0
            and not any(p.code == self.initial_program_code for p in self.database.programs.values())
        )

        if should_add_initial:
            logger.info("Adding initial expression to database")
            initial_program_id = str(uuid.uuid4())

            initial_eval_start = time.time()
            initial_metrics = await self.evaluator.evaluate_program(
                self.initial_program_code, initial_program_id
            )
            logger.info(
                "Initial expression evaluation complete | program_id=%s elapsed=%.2fs metrics=%s",
                initial_program_id,
                time.time() - initial_eval_start,
                format_metrics_safe(initial_metrics),
            )

            initial_program = Program(
                id=initial_program_id,
                code=self.initial_program_code,
                language=self.config.language,
                metrics=initial_metrics,
                iteration_found=start_iteration,
            )
            self.database.add(initial_program)

            # Seed every island with the initial program so no island starts empty.
            # Empty islands get contaminated by the first (often bad) mutation.
            for island_idx in range(1, self.config.database.num_islands):
                seed_id = str(uuid.uuid4())
                seed_program = Program(
                    id=seed_id,
                    code=self.initial_program_code,
                    language=self.config.language,
                    metrics=dict(initial_metrics),  # copy
                    iteration_found=start_iteration,
                )
                self.database.add_with_status(
                    seed_program, iteration=start_iteration, target_island=island_idx
                )

            # Phase 3: pattern-memory pre-search seeding. If any patterns match
            # the reference expression, their optimal_structure_template is
            # added to the initial population as an additional generation-0
            # program (one per matched pattern, evaluated through the normal
            # evaluator so invalid templates are filtered out).
            await self._seed_initial_population_with_patterns(
                iteration=start_iteration
            )

            if "combined_score" not in initial_metrics:
                numeric_metrics = [
                    v for v in initial_metrics.values()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                if numeric_metrics:
                    avg_score = sum(numeric_metrics) / len(numeric_metrics)
                    logger.warning(
                        f"No 'combined_score' metric found. Using average ({avg_score:.4f})."
                    )
        else:
            logger.info(
                f"Skipping initial expression (resuming from iteration {start_iteration} "
                f"with {len(self.database.programs)} existing programs)"
            )

        try:
            self.parallel_controller = ProcessParallelController(
                self.config,
                self.evaluation_file,
                self.database,
                self.evolution_tracer,
                file_suffix=self.config.file_suffix,
            )

            def signal_handler(signum, frame):
                logger.info(f"Received signal {signum}, initiating graceful shutdown...")
                self.parallel_controller.request_shutdown()
                def force_exit_handler(signum, frame):
                    logger.info("Force exit requested - terminating immediately")
                    import sys
                    sys.exit(0)
                signal.signal(signal.SIGINT, force_exit_handler)

            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)

            self.parallel_controller.start()

            evolution_start = start_iteration
            evolution_iterations = max_iterations
            if should_add_initial and start_iteration == 0:
                evolution_start = 1

            await self._run_evolution_with_checkpoints(
                evolution_start, evolution_iterations, target_score
            )

        finally:
            if self.parallel_controller:
                self.parallel_controller.stop()
                self.parallel_controller = None
            if self.evolution_tracer:
                self.evolution_tracer.close()
                logger.info("Evolution tracer closed")

        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)

        if best_program is None:
            best_program = self.database.get_best_program()

        if best_program:
            if (
                hasattr(self, "parallel_controller")
                and self.parallel_controller
                and self.parallel_controller.early_stopping_triggered
            ):
                logger.info(
                    f"Evolution complete via early stopping. Best metrics: "
                    f"{format_metrics_safe(best_program.metrics)}"
                )
            else:
                logger.info(
                    f"Evolution complete. Best metrics: "
                    f"{format_metrics_safe(best_program.metrics)}"
                )
            self._save_best_program(best_program)
            self._save_evolution_summary(best_program)
            return best_program
        else:
            logger.warning("No valid programs found during evolution")
            return None

    async def _seed_initial_population_with_patterns(self, iteration: int) -> None:
        """Phase 3: seed generation-0 with pattern-template programs.

        Disabled by default — activated by ``config.memory.enabled`` +
        ``config.memory.seed_initial_population``. Templates that fail
        evaluation (bad syntax, type errors) are silently dropped. Each
        accepted template is added to island 0 marked with
        ``metadata["seeded_from_pattern"] = pattern_name`` for downstream
        analysis.
        """
        mem_cfg = getattr(self.config, "memory", None)
        if not mem_cfg or not mem_cfg.enabled or not mem_cfg.seed_initial_population:
            return

        try:
            from fhe_evolve.memory import PatternKB, PatternMatcher
        except Exception as exc:
            logger.warning(
                "Pattern-memory module unavailable — skipping seeding: %s", exc
            )
            return

        try:
            kb = PatternKB(Path(mem_cfg.kb_path))
        except Exception as exc:
            logger.warning(
                "Pattern KB load failed at seeding | path=%s err=%s",
                mem_cfg.kb_path, exc,
            )
            return

        if kb.is_empty():
            logger.info("Pattern-memory seeding skipped (KB empty)")
            return

        matcher = PatternMatcher(
            kb=kb,
            top_k=mem_cfg.match_top_k,
            threshold=mem_cfg.match_threshold,
            keyword_weight=mem_cfg.match_keyword_weight,
            regex_weight=mem_cfg.match_regex_weight,
        )
        matches = matcher.match(self.initial_program_code)
        if not matches:
            logger.info("Pattern-memory seeding | no patterns matched reference")
            return

        logger.info(
            "Pattern-memory seeding | matches=%s",
            ", ".join(f"{m.pattern.pattern_name}({m.score:.2f})" for m in matches),
        )

        from fhe_evolve.expression_validator import default_validate_expression

        seeded = 0
        for match in matches:
            template = match.pattern.optimal_structure_template.strip()
            if not template:
                continue
            # Templates with placeholder braces (`{input}`, `{rot}`, …) are
            # illustrative — do NOT inject them as live programs.
            if "{" in template and "}" in template:
                logger.info(
                    "Skipping placeholder template for pattern %s "
                    "(needs manual instantiation)",
                    match.pattern.pattern_name,
                )
                continue

            valid, err = default_validate_expression(template)
            if not valid:
                logger.info(
                    "Pattern template failed validation | pattern=%s err=%s",
                    match.pattern.pattern_name, err,
                )
                continue

            pattern_id = str(uuid.uuid4())
            try:
                metrics = await self.evaluator.evaluate_program(template, pattern_id)
            except Exception as exc:
                logger.warning(
                    "Pattern template evaluation threw | pattern=%s err=%s",
                    match.pattern.pattern_name, exc,
                )
                continue

            prog = Program(
                id=pattern_id,
                code=template,
                language=self.config.language,
                metrics=metrics,
                iteration_found=iteration,
                metadata={
                    "island": 0,
                    "seeded_from_pattern": match.pattern.pattern_name,
                    "pattern_match_score": match.score,
                },
            )
            self.database.add_with_status(
                prog, iteration=iteration, target_island=0
            )
            seeded += 1

        logger.info("Pattern-memory seeding complete | seeded=%d", seeded)

    def _save_checkpoint(self, iteration: int) -> None:
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_path, exist_ok=True)

        self.database.save(checkpoint_path, iteration)

        # Save adaptive controller state if active
        if hasattr(self, "parallel_controller") and self.parallel_controller.adaptive_controller:
            import json
            adaptive_path = os.path.join(checkpoint_path, "adaptive_state.json")
            with open(adaptive_path, "w") as f:
                json.dump(self.parallel_controller.adaptive_controller.to_dict(), f, indent=2)

        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)
        else:
            best_program = self.database.get_best_program()

        if best_program:
            best_path = os.path.join(checkpoint_path, f"best_program{self.file_extension}")
            with open(best_path, "w") as f:
                f.write(best_program.code)

            info_path = os.path.join(checkpoint_path, "best_program_info.json")
            with open(info_path, "w") as f:
                import json
                json.dump({
                    "id": best_program.id,
                    "generation": best_program.generation,
                    "iteration": best_program.iteration_found,
                    "current_iteration": iteration,
                    "metrics": best_program.metrics,
                    "language": best_program.language,
                    "timestamp": best_program.timestamp,
                    "saved_at": time.time(),
                }, f, indent=2)

            logger.info(
                f"Saved best at checkpoint {iteration}: {format_metrics_safe(best_program.metrics)}"
            )

        logger.info(f"Saved checkpoint at iteration {iteration} to {checkpoint_path}")

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint directory {checkpoint_path} not found")
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        self.database.load(checkpoint_path)

        # Restore adaptive controller state if available
        adaptive_state_path = os.path.join(checkpoint_path, "adaptive_state.json")
        if os.path.exists(adaptive_state_path) and hasattr(self, "parallel_controller") and self.parallel_controller.adaptive_controller:
            import json
            with open(adaptive_state_path, "r") as f:
                adaptive_data = json.load(f)
            self.parallel_controller.adaptive_controller.load_dict(adaptive_data)
            logger.info("Restored adaptive controller state from checkpoint")

        logger.info(f"Checkpoint loaded (iteration {self.database.last_iteration})")

    async def _run_evolution_with_checkpoints(
        self, start_iteration: int, max_iterations: int, target_score: Optional[float]
    ) -> None:
        logger.info(f"Using island-based evolution with {self.config.database.num_islands} islands")
        self.database.log_island_status()

        await self.parallel_controller.run_evolution(
            start_iteration, max_iterations, target_score, checkpoint_callback=self._save_checkpoint
        )

        if self.parallel_controller.shutdown_event.is_set():
            logger.info("Evolution stopped due to shutdown request")
            return
        elif self.parallel_controller.early_stopping_triggered:
            logger.info("Evolution stopped due to early stopping")

        # Always save a final checkpoint to capture the complete run state,
        # regardless of whether the iteration aligns with the checkpoint interval.
        final_iteration = self.database.last_iteration or (start_iteration + max_iterations - 1)
        if final_iteration > 0:
            self._save_checkpoint(final_iteration)

    def _save_best_program(self, program: Optional[Program] = None) -> None:
        if program is None:
            if self.database.best_program_id:
                program = self.database.get(self.database.best_program_id)
            else:
                program = self.database.get_best_program()

        if not program:
            logger.warning("No best program found to save")
            return

        best_dir = os.path.join(self.output_dir, "best")
        os.makedirs(best_dir, exist_ok=True)

        filename = f"best_program{self.file_extension}"
        code_path = os.path.join(best_dir, filename)
        with open(code_path, "w") as f:
            f.write(program.code)

        info_path = os.path.join(best_dir, "best_program_info.json")
        with open(info_path, "w") as f:
            import json
            json.dump({
                "id": program.id,
                "generation": program.generation,
                "iteration": program.iteration_found,
                "timestamp": program.timestamp,
                "parent_id": program.parent_id,
                "metrics": program.metrics,
                "language": program.language,
                "saved_at": time.time(),
            }, f, indent=2)

        logger.info(f"Saved best program to {code_path}")

    def _save_evolution_summary(self, best_program: Optional[Program] = None) -> None:
        """Save a run-level evolution summary JSON for downstream analysis and graph generation."""
        import json as _json

        summary: dict = {
            "saved_at": time.time(),
            "max_iterations": self.config.max_iterations,
            "checkpoint_interval": self.config.checkpoint_interval,
        }

        if best_program:
            summary["best_code"] = best_program.code
            summary["best_metrics"] = best_program.metrics
            summary["best_program_id"] = best_program.id
            summary["best_iteration"] = best_program.iteration_found
            summary["best_generation"] = best_program.generation

        # Database stats
        summary["total_programs"] = len(self.database.programs)
        summary["archive_size"] = len(self.database.archive)
        summary["num_islands"] = len(self.database.islands)
        summary["island_sizes"] = [len(island) for island in self.database.islands]

        # Adaptive controller state
        pc = getattr(self, "parallel_controller", None)
        if pc and pc.adaptive_controller:
            ac = pc.adaptive_controller
            summary["adaptive_state"] = ac.to_dict()
            # Extract improvements timeline for convergence graphs
            summary["improvements"] = ac._recent_improvements
            summary["num_improvements"] = len(ac._recent_improvements)
            summary["f_global_best"] = ac.f_global_best

        # Phase 4: fitness reflection proposal history
        if pc and getattr(pc, "fitness_reflection_engine", None) is not None:
            summary["fitness_reflection"] = pc.fitness_reflection_engine.to_dict()

        # Early stopping info
        if pc and hasattr(pc, "early_stopping_triggered"):
            summary["early_stopping_triggered"] = pc.early_stopping_triggered

        summary_path = os.path.join(self.output_dir, "evolution_summary.json")
        try:
            with open(summary_path, "w") as f:
                _json.dump(summary, f, indent=2, default=str)
            logger.info(f"Saved evolution summary to {summary_path}")
        except Exception as e:
            logger.warning(f"Failed to save evolution summary: {e}")
