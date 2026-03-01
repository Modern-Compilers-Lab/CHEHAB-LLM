"""
High-level API for using FHE-Evolve as a library.
"""

import asyncio
import inspect
import logging
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from fhe_evolve.controller import FHEEvolve
from fhe_evolve.config import Config, load_config, LLMModelConfig
from fhe_evolve.database import Program

logger = logging.getLogger(__name__)


@dataclass
class EvolutionResult:
    """Result of an evolution run"""

    best_program: Optional[Program]
    best_score: float
    best_code: str
    metrics: Dict[str, Any]
    output_dir: Optional[str]

    def __repr__(self):
        return f"EvolutionResult(best_score={self.best_score:.4f})"


def run_evolution(
    initial_program: Union[str, Path, List[str]],
    evaluator: Union[str, Path, Callable],
    config: Union[str, Path, Config, None] = None,
    iterations: Optional[int] = None,
    output_dir: Optional[str] = None,
    cleanup: bool = True,
) -> EvolutionResult:
    """
    Run evolution with flexible inputs.

    Args:
        initial_program: Path to expression file, expression string, or list of lines
        evaluator: Path to evaluator file or callable returning metrics dict
        config: Path to config YAML, Config object, or None for defaults
        iterations: Number of iterations (overrides config)
        output_dir: Output directory (None for temp)
        cleanup: Clean up temp files after evolution

    Returns:
        EvolutionResult with best expression and metrics
    """
    logger.info(
        "run_evolution invoked | initial_program_type=%s evaluator_type=%s config_type=%s iterations=%s output_dir=%s cleanup=%s",
        type(initial_program).__name__,
        type(evaluator).__name__,
        type(config).__name__ if config is not None else None,
        iterations,
        output_dir,
        cleanup,
    )
    return asyncio.run(
        _run_evolution_async(initial_program, evaluator, config, iterations, output_dir, cleanup)
    )


async def _run_evolution_async(
    initial_program: Union[str, Path, List[str]],
    evaluator: Union[str, Path, Callable],
    config: Union[str, Path, Config, None],
    iterations: Optional[int],
    output_dir: Optional[str],
    cleanup: bool,
) -> EvolutionResult:
    temp_dir = None
    temp_files = []

    try:
        if config is None:
            config_obj = Config()
        elif isinstance(config, Config):
            config_obj = config
        else:
            config_obj = load_config(str(config))
        logger.info(
            "Resolved evolution config | source=%s model_count=%d evaluator_model_count=%d",
            "default" if config is None else type(config).__name__,
            len(config_obj.llm.models),
            len(config_obj.llm.evaluator_models),
        )

        if not config_obj.llm.models:
            logger.error("Evolution aborted: no LLM models configured")
            raise ValueError(
                "No LLM models configured. Please provide a config with LLM models."
            )

        if output_dir is None and cleanup:
            temp_dir = tempfile.mkdtemp(prefix="fhe_evolve_")
            actual_output_dir = temp_dir
            logger.info("Created temporary output directory | path=%s", actual_output_dir)
        else:
            actual_output_dir = output_dir or "fhe_evolve_output"
            os.makedirs(actual_output_dir, exist_ok=True)
            logger.info("Using persistent output directory | path=%s", actual_output_dir)

        program_path = _prepare_program(initial_program, temp_dir, temp_files)
        evaluator_path = _prepare_evaluator(evaluator, temp_dir, temp_files)
        logger.info(
            "Prepared evolution inputs | program_path=%s evaluator_path=%s temp_files=%d",
            program_path,
            evaluator_path,
            len(temp_files),
        )

        controller = FHEEvolve(
            initial_program_path=program_path,
            evaluation_file=evaluator_path,
            config=config_obj,
            output_dir=actual_output_dir,
        )

        best_program = await controller.run(iterations=iterations)

        best_score = 0.0
        metrics = {}
        best_code = ""
        if best_program:
            best_code = best_program.code
            metrics = best_program.metrics or {}
            if "combined_score" in metrics:
                best_score = metrics["combined_score"]
            elif metrics:
                numeric_metrics = [v for v in metrics.values() if isinstance(v, (int, float))]
                if numeric_metrics:
                    best_score = sum(numeric_metrics) / len(numeric_metrics)

        logger.info(
            "Evolution finished | best_program_id=%s best_score=%.6f metrics_count=%d",
            best_program.id if best_program else None,
            best_score,
            len(metrics),
        )

        return EvolutionResult(
            best_program=best_program,
            best_score=best_score,
            best_code=best_code,
            metrics=metrics,
            output_dir=actual_output_dir if not cleanup else None,
        )

    finally:
        if cleanup:
            logger.info(
                "Cleaning temporary evolution resources | temp_file_count=%d temp_dir=%s",
                len(temp_files),
                temp_dir,
            )
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except Exception as exc:
                    logger.warning("Failed to remove temp file | path=%s error=%s", temp_file, exc)
            if temp_dir and os.path.exists(temp_dir):
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except Exception as exc:
                    logger.warning("Failed to remove temp directory | path=%s error=%s", temp_dir, exc)


def _prepare_program(
    initial_program: Union[str, Path, List[str]], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    if isinstance(initial_program, (str, Path)):
        if os.path.exists(str(initial_program)):
            logger.debug("Initial program provided as file path | path=%s", initial_program)
            return str(initial_program)

    if isinstance(initial_program, list):
        code = "\n".join(initial_program)
    else:
        code = str(initial_program)

    if temp_dir is None:
        temp_dir = tempfile.gettempdir()

    program_file = os.path.join(temp_dir, f"expression_{uuid.uuid4().hex[:8]}.vec")
    with open(program_file, "w") as f:
        f.write(code)
    temp_files.append(program_file)
    logger.debug("Wrote temporary initial program file | path=%s chars=%d", program_file, len(code))
    return program_file


def _prepare_evaluator(
    evaluator: Union[str, Path, Callable], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    if isinstance(evaluator, (str, Path)):
        if os.path.exists(str(evaluator)):
            logger.debug("Evaluator provided as file path | path=%s", evaluator)
            return str(evaluator)

    if callable(evaluator):
        evaluator_id = f"_fhe_evolve_evaluator_{uuid.uuid4().hex[:8]}"
        globals()[evaluator_id] = evaluator

        evaluator_code = f"""
# Wrapper for user-provided evaluator function
import {__name__} as api_module

def evaluate(program_path):
    user_evaluator = getattr(api_module, '{evaluator_id}')
    return user_evaluator(program_path)
"""
    else:
        evaluator_code = str(evaluator)
        if "def evaluate" not in evaluator_code:
            raise ValueError("Evaluator code must contain an 'evaluate(program_path)' function")

    if temp_dir is None:
        temp_dir = tempfile.gettempdir()

    eval_file = os.path.join(temp_dir, f"evaluator_{uuid.uuid4().hex[:8]}.py")
    with open(eval_file, "w") as f:
        f.write(evaluator_code)
    temp_files.append(eval_file)
    logger.debug("Wrote temporary evaluator file | path=%s chars=%d", eval_file, len(evaluator_code))
    return eval_file


def evolve_expression(
    initial_expression: str,
    evaluator: Callable[[str], Dict[str, Any]],
    iterations: int = 100,
    **kwargs,
) -> EvolutionResult:
    """
    Evolve an FHE veclang expression with a custom evaluator.

    Args:
        initial_expression: The starting veclang expression
        evaluator: Function taking expression file path -> metrics dict
        iterations: Number of evolution iterations
        **kwargs: Additional arguments for run_evolution

    Returns:
        EvolutionResult with optimized expression
    """
    return run_evolution(
        initial_program=initial_expression,
        evaluator=evaluator,
        iterations=iterations,
        **kwargs,
    )
