"""High-level API for using FHE-Evolve as a library.

In-process counterpart to the CLI. Exposes ergonomic helpers
(:func:`run_evolution`, :func:`evolve_expression`) that accept *flexible*
inputs — a path, a raw expression string, a Python callable evaluator —
materialise them to disk where required, and drive the same
:class:`fhe_evolve.controller.FHEEvolve` controller the CLI uses. The
return type, :class:`EvolutionResult`, exposes the best program found,
the multi-objective MOQD score (Σ HV(cell) across the archive), and the
output directory containing logs / checkpoints.

Where it fits in the algorithm:
    Library-level entry point. Notebooks, integration tests, and other
    Python tooling reach for these helpers instead of shelling out to
    the CLI. They handle the boilerplate of writing tempfiles, choosing
    output directories, building the ``Config``, and bridging
    sync-call-into-async (``asyncio.run``) so the user never sees an
    event loop.

Talks to:
    - ``fhe_evolve.controller.FHEEvolve``: the actual evolution
      orchestrator.
    - ``fhe_evolve.config``: ``Config`` / ``load_config`` /
      ``LLMModelConfig`` for typed configuration.
    - ``fhe_evolve.database.Program``: the program record returned via
      ``EvolutionResult.best_program``.

Called by:
    - ``tests/test_api.py`` and ``tests/integration/test_library_api.py``
      (library entry-point regression tests).
    - ``tests/integration/test_smoke.py`` (smoke run via the API).
    - ``tests/test_process_parallel.py``,
      ``tests/test_island_isolation.py``,
      ``tests/test_checkpoint_resume.py`` (controller-driven scenarios
      that share the API plumbing).
    - User Python code embedding FHE-Evolve as a library.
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
    """Result of an evolution run.

    Returned by :func:`run_evolution` (and therefore
    :func:`evolve_expression`). Carries the best program found, the
    overall MOQD quality scalar for the run, and a pointer to the
    persistent output directory (or ``None`` when the run was cleaned
    up).

    Role:
        Boundary value between the controller and the library caller.
        The controller's database is set-valued (Pareto front per cell);
        this dataclass surfaces a *single* representative program for
        ergonomic library use, while ``moqd_score`` summarises run-wide
        quality.

    Lifecycle:
        Constructed once at the end of ``_run_evolution_async``, then
        returned to the caller. Immutable in practice.

    Under the Pareto-MOQD pipeline ``moqd_score`` (Σ HV(cell) across the
    archive) is the single scalar that summarises run quality. The
    ``best_program`` carries its full multi-objective metric dict; there
    is no scalar fitness to pick "the best" by — the archive is set-valued.

    Fields:
        best_program: The "best" :class:`Program` from the archive (the
            controller's heuristic pick — typically the highest-scoring
            elite). ``None`` if no program ever survived evaluation.
        moqd_score: Sum of hyper-volume contributions across all
            occupied MAP-Elites cells. The single scalar most callers
            optimise / monitor.
        best_code: Raw VecLang source of ``best_program`` (or ``""``
            when no program survived). Convenience field — equivalent to
            ``best_program.code``.
        metrics: Metric dict of ``best_program`` (or ``{}``). Convenience
            mirror of ``best_program.metrics``.
        output_dir: Absolute path to the run's output directory if it
            was kept on disk (``cleanup=False``); ``None`` if the run
            ran in a temp dir that has since been deleted.
    """

    best_program: Optional[Program]
    moqd_score: float
    best_code: str
    metrics: Dict[str, Any]
    output_dir: Optional[str]

    def __repr__(self):
        """Compact human-readable representation showing the MOQD score.

        Returns:
            ``"EvolutionResult(moqd_score=<x.xxxx>)"`` — kept short so
            REPL prints stay readable when ``best_program`` carries a
            large metric dict.
        """
        return f"EvolutionResult(moqd_score={self.moqd_score:.4f})"


def run_evolution(
    initial_program: Union[str, Path, List[str]],
    evaluator: Union[str, Path, Callable],
    config: Union[str, Path, Config, None] = None,
    iterations: Optional[int] = None,
    output_dir: Optional[str] = None,
    cleanup: bool = True,
) -> EvolutionResult:
    """Run evolution with flexible inputs.

    Sync wrapper around :func:`_run_evolution_async`. Materialises
    string/list inputs to disk, prepares an evaluator file from a path or
    callable, builds a :class:`Config`, then drives the controller.

    Args:
        initial_program: Path to expression file, expression string, or
            list of lines (joined with newlines into a single program).
        evaluator: Either a path to an evaluator ``.py`` file (must
            expose ``evaluate(program_path) -> dict``), the source code
            of such a module as a string, or a Python callable with the
            same shape (which will be wrapped into a tempfile module).
        config: Path to a config YAML, a pre-built :class:`Config`, or
            ``None`` to use defaults.
        iterations: Maximum number of evolution iterations. Overrides
            the value in ``config`` when supplied.
        output_dir: Persistent output directory (``None`` falls back to
            a temp directory when ``cleanup`` is ``True``).
        cleanup: When ``True`` (default), tempfiles created for inputs
            and the temp output directory are removed at the end of the
            run.

    Returns:
        :class:`EvolutionResult` with the best program, MOQD score,
        metrics, and output directory.

    Raises:
        ValueError: If the resolved config has no LLM models configured,
            or if a string ``evaluator`` does not contain ``def evaluate``.

    Called by:
        - ``tests/test_api.py``, ``tests/integration/test_*``.
        - :func:`evolve_expression` (its only caller of substance).
        - User code embedding FHE-Evolve.

    Calls:
        - :func:`_run_evolution_async` via :func:`asyncio.run`.
    """
    # Log a one-line invocation summary at INFO so the call shows up in
    # any captured test logs even before the controller starts.
    logger.info(
        "run_evolution invoked | initial_program_type=%s evaluator_type=%s config_type=%s iterations=%s output_dir=%s cleanup=%s",
        type(initial_program).__name__,
        type(evaluator).__name__,
        type(config).__name__ if config is not None else None,
        iterations,
        output_dir,
        cleanup,
    )
    # Bridge sync -> async. ``asyncio.run`` creates a fresh event loop;
    # callers in async contexts should ``await _run_evolution_async``
    # directly instead of going through this entry point.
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
    """Async core of :func:`run_evolution` — does the actual work.

    Resolves config, decides on output directory (temp vs. persistent),
    materialises program/evaluator inputs to disk via the helpers below,
    constructs the :class:`FHEEvolve` controller, awaits its run, and
    packages the result. Always cleans up tempfiles in the ``finally``
    block when ``cleanup`` is set.

    Args:
        Same as :func:`run_evolution`.

    Returns:
        :class:`EvolutionResult`.

    Raises:
        ValueError: When the resolved config has no LLM models.

    Called by:
        - :func:`run_evolution` (only caller).

    Calls:
        - :func:`_prepare_program`, :func:`_prepare_evaluator`,
          :class:`FHEEvolve`, ``controller.run``.
    """
    # Track tempfiles + temp dir so the ``finally`` block can clean up
    # whether the run succeeds, fails, or raises mid-flight.
    temp_dir = None
    temp_files = []

    try:
        # Normalise the config argument to a concrete ``Config`` object.
        # Three input shapes: ``None`` -> defaults, an existing
        # ``Config`` -> use as-is, a path -> ``load_config``.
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

        # Hard requirement: at least one mutation LLM must be configured,
        # otherwise the controller has nothing to call.
        if not config_obj.llm.models:
            logger.error("Evolution aborted: no LLM models configured")
            raise ValueError(
                "No LLM models configured. Please provide a config with LLM models."
            )

        # Output directory selection.
        # - No explicit dir + cleanup=True  -> use a temp dir (auto-removed).
        # - Explicit dir OR cleanup=False   -> use a persistent path.
        if output_dir is None and cleanup:
            temp_dir = tempfile.mkdtemp(prefix="fhe_evolve_")
            actual_output_dir = temp_dir
            logger.info("Created temporary output directory | path=%s", actual_output_dir)
        else:
            actual_output_dir = output_dir or "fhe_evolve_output"
            os.makedirs(actual_output_dir, exist_ok=True)
            logger.info("Using persistent output directory | path=%s", actual_output_dir)

        # Materialise the inputs to disk because the controller speaks
        # in file paths only (it spawns subprocess workers that need to
        # ``open`` real files).
        program_path = _prepare_program(initial_program, temp_dir, temp_files)
        evaluator_path = _prepare_evaluator(evaluator, temp_dir, temp_files)
        logger.info(
            "Prepared evolution inputs | program_path=%s evaluator_path=%s temp_files=%d",
            program_path,
            evaluator_path,
            len(temp_files),
        )

        # Build the controller. ``FHEEvolve`` wires up database,
        # evaluator, sampler, LLM stack from ``config_obj``.
        controller = FHEEvolve(
            initial_program_path=program_path,
            evaluation_file=evaluator_path,
            config=config_obj,
            output_dir=actual_output_dir,
        )

        # Run the evolutionary loop. ``best_program`` is the controller's
        # post-run heuristic pick (or ``None`` if nothing survived).
        best_program = await controller.run(iterations=iterations)

        # Pack convenience fields for ``EvolutionResult``. Default to
        # empty values when no surviving program exists.
        metrics = {}
        best_code = ""
        if best_program:
            best_code = best_program.code
            metrics = best_program.metrics or {}

        # MOQD score: sum of cell hyper-volume contributions in the
        # archive. ``getattr`` + truthy fallback keeps this safe when
        # the database does not expose a score (e.g. early failure).
        moqd_score = float(getattr(controller.database, "moqd_score", 0.0) or 0.0)

        logger.info(
            "Evolution finished | best_program_id=%s moqd_score=%.6f metrics_count=%d",
            best_program.id if best_program else None,
            moqd_score,
            len(metrics),
        )

        return EvolutionResult(
            best_program=best_program,
            moqd_score=moqd_score,
            best_code=best_code,
            metrics=metrics,
            # Surface the dir only if it persists past this call;
            # otherwise ``None`` so the caller cannot accidentally read
            # files we are about to delete.
            output_dir=actual_output_dir if not cleanup else None,
        )

    finally:
        # Cleanup runs on success and failure paths. We swallow per-file
        # errors because cleanup must never escalate.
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
                # Local import: ``shutil`` is only needed on the cleanup
                # path, so we keep it out of the module top-level.
                import shutil
                try:
                    shutil.rmtree(temp_dir)
                except Exception as exc:
                    logger.warning("Failed to remove temp directory | path=%s error=%s", temp_dir, exc)


def _prepare_program(
    initial_program: Union[str, Path, List[str]], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    """Materialise the ``initial_program`` argument as a file on disk.

    Three shapes are supported: an existing file path (passed through),
    a list of strings (joined into one program), or a raw program string
    (written verbatim). Generated tempfiles are tracked in
    ``temp_files`` so :func:`_run_evolution_async`'s ``finally`` block
    can clean them up.

    Args:
        initial_program: The user-supplied program, in any of the three
            shapes above.
        temp_dir: Directory to write tempfiles into. ``None`` means use
            the OS-level temp dir.
        temp_files: Mutated in place — every newly-created tempfile is
            appended so the caller can clean up later.

    Returns:
        Absolute path to a ``.vec`` file containing the program.

    Called by:
        - :func:`_run_evolution_async` (only caller).
    """
    # Existing file path: short-circuit, do not copy.
    if isinstance(initial_program, (str, Path)):
        if os.path.exists(str(initial_program)):
            logger.debug("Initial program provided as file path | path=%s", initial_program)
            return str(initial_program)

    # List of lines -> join with newlines; otherwise stringify.
    if isinstance(initial_program, list):
        code = "\n".join(initial_program)
    else:
        code = str(initial_program)

    # Default to the OS temp dir when no explicit ``temp_dir`` is given.
    if temp_dir is None:
        temp_dir = tempfile.gettempdir()

    # UUID-suffixed filename to avoid collisions across concurrent runs.
    program_file = os.path.join(temp_dir, f"expression_{uuid.uuid4().hex[:8]}.vec")
    with open(program_file, "w") as f:
        f.write(code)
    temp_files.append(program_file)
    logger.debug("Wrote temporary initial program file | path=%s chars=%d", program_file, len(code))
    return program_file


def _prepare_evaluator(
    evaluator: Union[str, Path, Callable], temp_dir: Optional[str], temp_files: List[str]
) -> str:
    """Materialise the ``evaluator`` argument as a Python file on disk.

    Three shapes: an existing ``.py`` file path (passed through), a
    callable (wrapped in a generated module that re-imports this API
    module and looks up the callable on it), or a raw module-source
    string (written verbatim, but must contain ``def evaluate``). The
    callable path is the trickiest — Python's process-spawn workers can
    not pickle arbitrary callables, so we register the callable as a
    module-global on this :mod:`fhe_evolve.api` module under a unique
    UUID-derived name and have the generated wrapper retrieve it from
    there.

    Args:
        evaluator: The user-supplied evaluator (path, callable, or
            source string).
        temp_dir: Directory to write tempfiles into. ``None`` means use
            the OS temp dir.
        temp_files: Mutated in place with the path of any tempfile
            created.

    Returns:
        Absolute path to a Python file exposing ``evaluate(program_path)``.

    Raises:
        ValueError: If a string ``evaluator`` does not contain a
            ``def evaluate`` line.

    Called by:
        - :func:`_run_evolution_async` (only caller).
    """
    # Existing file path → use directly.
    if isinstance(evaluator, (str, Path)):
        if os.path.exists(str(evaluator)):
            logger.debug("Evaluator provided as file path | path=%s", evaluator)
            return str(evaluator)

    if callable(evaluator):
        # Stash the callable on this module under a UUID-keyed name so
        # the generated wrapper file can fetch it via ``getattr``. This
        # avoids needing to pickle the callable into the worker process.
        evaluator_id = f"_fhe_evolve_evaluator_{uuid.uuid4().hex[:8]}"
        globals()[evaluator_id] = evaluator

        # Write a tiny wrapper module that re-imports this API module
        # and delegates to the registered callable.
        evaluator_code = f"""
# Wrapper for user-provided evaluator function
import {__name__} as api_module

def evaluate(program_path):
    user_evaluator = getattr(api_module, '{evaluator_id}')
    return user_evaluator(program_path)
"""
    else:
        # Raw source string. Must contain a ``def evaluate`` definition;
        # we error early so users do not get a confusing "no such
        # function" error from the controller later.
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
    """Evolve an FHE veclang expression with a custom evaluator.

    Convenience wrapper around :func:`run_evolution` for the most common
    "I have a string + a Python function" use case. Forwards extra
    keyword arguments untouched.

    Args:
        initial_expression: The starting veclang expression as a raw
            string (no file I/O required from the caller).
        evaluator: A Python callable taking the expression file path and
            returning a metrics dict.
        iterations: Number of evolution iterations to run (default 100).
        **kwargs: Additional keyword arguments forwarded verbatim to
            :func:`run_evolution` — useful for passing ``config``,
            ``output_dir``, ``cleanup``.

    Returns:
        :class:`EvolutionResult` with the optimised expression.

    Called by:
        - User Python code / examples that want a one-liner
          string-in / result-out call.

    Calls:
        - :func:`run_evolution`.
    """
    return run_evolution(
        initial_program=initial_expression,
        evaluator=evaluator,
        iterations=iterations,
        **kwargs,
    )
