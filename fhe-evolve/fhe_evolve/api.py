"""
High-level API for using FHE-Evolve as a library.
"""

import asyncio
import inspect
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from fhe_evolve.controller import FHEEvolve
from fhe_evolve.config import Config, load_config, LLMModelConfig
from fhe_evolve.database import Program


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

        if not config_obj.llm.models:
            raise ValueError(
                "No LLM models configured. Please provide a config with LLM models."
            )

        if output_dir is None and cleanup:
            temp_dir = tempfile.mkdtemp(prefix="fhe_evolve_")
            actual_output_dir = temp_dir
        else:
            actual_output_dir = output_dir or "fhe_evolve_output"
            os.makedirs(actual_output_dir, exist_ok=True)

        program_path = _prepare_program(initial_program, temp_dir, temp_files)
        evaluator_path = _prepare_evaluator(evaluator, temp_dir, temp_files)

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

        return EvolutionResult(
            best_program=best_program,
            best_score=best_score,
            best_code=best_code,
            metrics=metrics,
            output_dir=actual_output_dir if not cleanup else None,
        )

    finally:
        if cleanup:
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except Exception:
                    pass
            if temp_dir and os.path.exists(temp_dir):
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except Exception:
                    pass


def _prepare_program(
    initial_program: Union[str, Path, List[str]], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    if isinstance(initial_program, (str, Path)):
        if os.path.exists(str(initial_program)):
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
    return program_file


def _prepare_evaluator(
    evaluator: Union[str, Path, Callable], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    if isinstance(evaluator, (str, Path)):
        if os.path.exists(str(evaluator)):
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
