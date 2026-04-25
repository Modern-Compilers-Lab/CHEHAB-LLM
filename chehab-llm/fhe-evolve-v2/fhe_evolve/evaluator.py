"""
Evaluation system for FHE-Evolve.

Module role within the FHE-Evolve algorithm
-------------------------------------------
The ``Evaluator`` is the *fitness function* of the evolutionary loop. For
every candidate program produced by an LLM mutation, the evaluator
writes the program to a temporary file, invokes the user-supplied
``evaluate(program_path)`` Python function in a thread executor with a
timeout, and returns a metrics dict that the database uses to:

  * gate admission (``correctness > 0.0`` is required for the program to
    enter the evolutionary archive),
  * place the program in the MAP-Elites grid (using metrics such as
    multiplicative depth, rotation count, or program length as feature
    descriptors), and
  * compute a scalar fitness for ranking and best-program selection.

Pipeline step:
    Parent program -> LLMEnsemble mutation -> child program
                                              |
                                              v
                                      Evaluator.evaluate_program
                                              |
                                              v
                                      metrics dict (correctness,
                                      raw_mul_depth, raw_weighted_cost,
                                      raw_rotation_count, raw_total_ops,
                                      raw_expression_depth,
                                      execution_time_ms,
                                      remaining_noise_budget, ...)
                                              |
                                              v
                                      ProgramDatabase.add(...)

The evaluator is intentionally agnostic about the *content* of metrics —
it just plumbs the user evaluator's return value through with minimal
massaging (timeout / retry / cascade). The actual FHE-cost arithmetic
(multiplicative depth, rotation count, weighted-cost proxy) lives inside
the user's ``evaluation_file`` and inside ``fhe_evolve/veclang_tools``.

Cascade evaluation (optional)
-----------------------------
When ``config.evaluator.cascade_evaluation`` is true and the evaluation
file exposes ``evaluate_stage1`` / ``stage2`` / ``stage3``, the evaluator
runs increasingly expensive stages and short-circuits between them based
on per-stage thresholds. This lets cheap syntactic / type checks reject
broken programs before paying for full HE simulation.

Concurrency model
-----------------
``Evaluator`` itself is single-instance per run, but ``evaluate_program``
runs the user evaluator inside ``loop.run_in_executor(None, ...)`` —
i.e. the default ``ThreadPoolExecutor``. The ``TaskPool`` constructed in
``__init__`` provides asyncio-level concurrency limiting so callers like
``evaluate_multiple`` cannot oversubscribe the executor. The parallel
controller (``process_parallel.py``) calls ``evaluate_program`` from
*worker processes*, each of which has its own ``Evaluator`` instance.
"""

import asyncio
import importlib.util
import logging
import os
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple, Union

from fhe_evolve.config import EvaluatorConfig
from fhe_evolve.database import ProgramDatabase
from fhe_evolve.evaluation_result import EvaluationResult
from fhe_evolve.utils.async_utils import TaskPool
from fhe_evolve.utils.format_utils import format_metrics_safe

# Module-level logger. Note: worker processes spawned by the parallel
# controller will rebuild this logger from their own root config; do not
# rely on cross-process log correlation here.
logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluates programs and assigns scores

    The evaluator is responsible for executing programs, measuring their performance,
    and assigning scores based on the evaluation criteria.

    Role and lifecycle
    ------------------
    A single ``Evaluator`` is created per ``FHEEvolve`` run *and per
    worker process* in the parallel controller. On construction it:
      1. dynamically imports the user-supplied evaluation file as a
         Python module called ``"evaluation_module"``,
      2. resolves the ``evaluate`` callable from it, plus optional
         ``evaluate_stage1`` / ``2`` / ``3`` for cascade mode,
      3. spins up a ``TaskPool`` for asyncio-level concurrency limiting.

    The instance is then long-lived: every child program that the
    evolutionary loop produces is fed through ``evaluate_program``.

    Key state attributes:
        config (EvaluatorConfig): Evaluator-specific config — timeout,
            retries, cascade flag and thresholds, parallel evaluations.
        evaluation_file (str): Path to the user-supplied harness module.
        program_suffix (str): Extension for the temporary file we write
            each program to (matches the source language, e.g. ``.vec``).
        database (Optional[ProgramDatabase]): Reference to the shared
            archive. Stored for future hooks; not currently used inside
            the evaluator itself.
        task_pool (TaskPool): Asyncio concurrency limiter.
        evaluate_function (callable): The ``evaluate`` symbol from the
            user's module. Only set after ``_load_evaluation_function``.
        _pending_artifacts (dict[str, dict[str, str|bytes]]): Per-program
            scratch space for artifacts (stderr, traceback, custom
            failure-context blobs). Drained by ``get_pending_artifacts``.
    """

    def __init__(
        self,
        config: EvaluatorConfig,
        evaluation_file: str,
        database: Optional[ProgramDatabase] = None,
        suffix: Optional[str] = ".py",
    ):
        """Wire up an evaluator and load the user-supplied evaluate function.

        Args:
            config: ``EvaluatorConfig`` with timeout, max_retries, cascade
                settings, and parallel-evaluations cap.
            evaluation_file: Filesystem path to a Python module exporting
                an ``evaluate(program_path) -> dict | EvaluationResult``
                function. Optionally exports ``evaluate_stage1`` /
                ``evaluate_stage2`` / ``evaluate_stage3`` for cascade mode.
            database: Shared ``ProgramDatabase`` reference. Stored on the
                instance for callers that may want to reach into it
                (e.g. cross-program comparisons in custom evaluators);
                not used by ``Evaluator`` itself.
            suffix: File extension to apply to temporary files written
                during evaluation. Defaults to ``.py`` for the legacy
                Python-program case; the controller passes ``.vec`` (or
                whatever the run's language is).

        Returns:
            None.

        Raises:
            ValueError: If ``evaluation_file`` does not exist on disk.
            ImportError: If the file cannot be imported as a module.
            AttributeError: If the loaded module lacks an ``evaluate``
                function.

        Called by:
            * ``FHEEvolve.__init__`` (controller.py).
            * ``ProcessParallelController._init_worker`` indirectly via
              the worker-process bootstrap that re-instantiates an
              ``Evaluator`` per process (process_parallel.py around line 660).
            * Numerous tests under ``tests/``.

        Calls:
            ``_load_evaluation_function``, ``_validate_cascade_configuration``,
            ``TaskPool.__init__``.
        """
        self.config = config
        self.evaluation_file = evaluation_file
        self.program_suffix = suffix
        self.database = database

        # Create a task pool for parallel evaluation
        # ``max_concurrency`` caps the number of in-flight asyncio tasks
        # spawned by ``evaluate_multiple``. The actual thread pool used
        # by ``run_in_executor`` is the default unbounded one — this
        # limit is what prevents oversubscription.
        self.task_pool = TaskPool(max_concurrency=config.parallel_evaluations)

        # Set up evaluation function if file exists
        # Side effect: registers ``evaluation_module`` in ``sys.modules``
        # and sets ``self.evaluate_function``. Failures bubble up.
        self._load_evaluation_function()

        # Pending artifacts storage for programs
        # Keyed by program_id; populated when an evaluation fails or
        # times out. Drained (pop semantics) by ``get_pending_artifacts``.
        # NOT thread-safe — callers must ensure single-threaded access
        # per program_id, which is naturally true given the asyncio
        # serialization in ``evaluate_program``.
        self._pending_artifacts: Dict[str, Dict[str, Union[str, bytes]]] = {}

        logger.info(f"Initialized evaluator with {evaluation_file}")

    def _load_evaluation_function(self) -> None:
        """Load the evaluation function from the evaluation file.

        Dynamically imports ``self.evaluation_file`` as a Python module
        named ``"evaluation_module"`` (registered in ``sys.modules``),
        prepends its containing directory to ``sys.path`` so the harness
        can import sibling helpers, and binds the ``evaluate`` symbol to
        ``self.evaluate_function``. Also runs cascade-config validation.

        Args:
            None.

        Returns:
            None.

        Raises:
            ValueError: If ``self.evaluation_file`` does not exist.
            ImportError: If ``importlib`` cannot build a spec / loader.
            AttributeError: If the imported module lacks ``evaluate``.
            Any exception raised at import time inside the user module.

        Called by:
            ``Evaluator.__init__``.

        Calls:
            ``importlib.util.spec_from_file_location``,
            ``importlib.util.module_from_spec``,
            ``spec.loader.exec_module``,
            ``_validate_cascade_configuration``.
        """
        if not os.path.exists(self.evaluation_file):
            raise ValueError(f"Evaluation file {self.evaluation_file} not found")

        try:
            # Add the evaluation file's directory to Python path so it can import local modules
            # This is critical for evaluators that are split across
            # multiple files in the same directory (e.g. an ``evaluate.py``
            # that imports ``helpers.py``). We mutate ``sys.path`` only
            # if the dir isn't already there to avoid endless growth.
            eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
            if eval_dir not in sys.path:
                sys.path.insert(0, eval_dir)
                logger.debug(f"Added {eval_dir} to Python path for local imports")

            # Build an import spec from the file path. Both the spec and
            # its loader can be ``None`` for unsupported file types — we
            # treat that as an import failure.
            spec = importlib.util.spec_from_file_location("evaluation_module", self.evaluation_file)
            if spec is None or spec.loader is None:
                raise ImportError(f"Failed to load spec from {self.evaluation_file}")

            # Construct the module shell, register it in sys.modules
            # (must happen *before* exec_module so submodule imports
            # within the user file resolve correctly), then execute its
            # top-level code.
            module = importlib.util.module_from_spec(spec)
            sys.modules["evaluation_module"] = module
            spec.loader.exec_module(module)

            # The contract: every evaluator must export ``evaluate``.
            if not hasattr(module, "evaluate"):
                raise AttributeError(
                    f"Evaluation file {self.evaluation_file} does not contain an 'evaluate' function"
                )

            self.evaluate_function = module.evaluate
            logger.info(f"Successfully loaded evaluation function from {self.evaluation_file}")

            # Validate cascade configuration
            # Emits warnings when the cascade flag and the stage
            # functions disagree; never raises.
            self._validate_cascade_configuration(module)
        except Exception as e:
            # Log + re-raise so callers see the original traceback. We
            # log here so the failure is captured even if the caller
            # discards the exception.
            logger.error(f"Error loading evaluation function: {str(e)}")
            raise

    def _validate_cascade_configuration(self, module) -> None:
        """
        Validate cascade evaluation configuration and warn about potential issues

        Args:
            module: The loaded evaluation module

        Returns:
            None. Emits log warnings when the cascade flag and module
            shape disagree; never raises.

        Raises:
            Nothing.

        Called by:
            ``_load_evaluation_function``.

        Calls:
            Builtin ``hasattr``, logging only.
        """
        if self.config.cascade_evaluation:
            # Check if cascade functions exist
            # We probe each stage independently so the warning text can
            # be specific about *which* stages are missing.
            has_stage1 = hasattr(module, "evaluate_stage1")
            has_stage2 = hasattr(module, "evaluate_stage2")
            has_stage3 = hasattr(module, "evaluate_stage3")

            if not has_stage1:
                # Cascade is configured but no stage 1 means the cascade
                # path will simply delegate to ``_direct_evaluate`` —
                # functionally fine but wastes the user's intent.
                logger.warning(
                    f"Configuration has 'cascade_evaluation: true' but evaluator "
                    f"'{self.evaluation_file}' does not define 'evaluate_stage1' function. "
                    f"This will fall back to direct evaluation, making the cascade setting useless. "
                    f"Consider setting 'cascade_evaluation: false' or implementing cascade functions."
                )
            elif not (has_stage2 or has_stage3):
                # Stage 1 exists but no further stages — cascade still
                # works but provides no cost-saving benefit.
                logger.warning(
                    f"Evaluator '{self.evaluation_file}' defines 'evaluate_stage1' but no additional "
                    f"cascade stages (evaluate_stage2, evaluate_stage3). Consider implementing "
                    f"multi-stage evaluation for better cascade benefits."
                )
            else:
                # Healthy cascade configuration — debug-level only.
                logger.debug(
                    "Cascade evaluation properly configured with available stage functions"
                )

    async def evaluate_program(
        self,
        program_code: str,
        program_id: str = "",
    ) -> Dict[str, float]:
        """
        Evaluate a program and return scores

        Args:
            program_code: Code to evaluate
            program_id: Optional ID for logging

        Returns:
            Dictionary of metric name to score

        Detailed behaviour
        ------------------
        Per attempt (capped at ``config.max_retries + 1``):
            1. Write ``program_code`` to a fresh ``NamedTemporaryFile``
               with the configured suffix.
            2. Dispatch to ``_cascade_evaluate`` or ``_direct_evaluate``
               depending on ``config.cascade_evaluation``.
            3. Wrap the raw return through ``_process_evaluation_result``
               into a uniform ``EvaluationResult``.
            4. If artifacts are enabled and the result reports a timeout
               or carries artifacts, stash them in ``_pending_artifacts``
               under ``program_id`` for later retrieval.
            5. Delete the temporary file in the ``finally`` block.

        Special cases:
            * ``asyncio.TimeoutError`` is *not* retried — we return a
              canonical "timeout" metrics dict immediately
              (``correctness=0.0``, ``timeout=True``,
              ``execution_time_ms=0.0``, ``remaining_noise_budget=0``).
              Repeating a deterministic timeout would just waste time.
            * Generic exceptions ARE retried with a 1-second backoff; the
              last exception is captured for the final failure dict.
            * After all retries fail, the returned dict explicitly sets
              ``correctness=0.0`` so the database treats the program as
              incorrect rather than admitting it on a missing field.

        Args (full list):
            program_code: The full source text of the program to score.
                Written verbatim to a temp file with extension
                ``self.program_suffix``.
            program_id: Identifier used purely for logging, artifact
                indexing, and debug output. Empty string disables the
                artifact-storage branch.

        Returns:
            ``Dict[str, float]`` — the metrics field of the underlying
            ``EvaluationResult``. Exact keys depend on the user's
            evaluator but the database expects at least
            ``correctness`` and the two Pareto objectives
            ``raw_mul_depth`` / ``raw_weighted_cost``; diagnostic fields
            like ``raw_rotation_count``, ``execution_time_ms``,
            ``remaining_noise_budget`` are passed through when present.

        Raises:
            Nothing — all internal exceptions are caught and converted
            to a failure metrics dict, so this coroutine always returns.

        Async semantics:
            ``await``s once per attempt (the ``run_in_executor`` plus
            ``asyncio.sleep`` between retries). The user evaluation
            function runs in the default thread pool, so it must release
            the GIL or be I/O-bound to allow other coroutines to make
            progress.

        Called by:
            * ``FHEEvolve.run`` (initial program seeding, controller.py:229).
            * ``FHEEvolve._seed_initial_population_with_patterns``
              (controller.py:425).
            * ``ProcessParallelController._evaluate_in_worker``
              (process_parallel.py:660) — the *primary* evolutionary
              hot-path call site.
            * ``Evaluator.evaluate_multiple`` — bulk parallel wrapper.
            * Tests under ``tests/`` and ``tests/integration/``.

        Calls:
            ``_cascade_evaluate`` or ``_direct_evaluate``,
            ``_process_evaluation_result``,
            ``tempfile.NamedTemporaryFile``.
        """
        start_time = time.time()
        # ``program_id_str`` is purely cosmetic — used to interpolate
        # into log messages; leading space when an id is set, empty
        # otherwise so log lines remain grammatical.
        program_id_str = f" {program_id}" if program_id else ""
        logger.info(
            "Evaluation start | program_id=%s code_chars=%d cascade=%s timeout=%ss max_retries=%d",
            program_id if program_id else "<none>",
            len(program_code),
            self.config.cascade_evaluation,
            self.config.timeout,
            self.config.max_retries,
        )

        # Check if artifacts are enabled
        # Artifacts are heavyweight (full tracebacks, stderr buffers) so
        # they're gated behind an env var. Default ON because the
        # parallel controller relies on them for failure reflection.
        artifacts_enabled = os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"

        # Retry logic for evaluation
        # ``max_retries`` is the number of *retries*, not total attempts,
        # so the loop bound is ``max_retries + 1`` to include the first
        # try. ``last_exception`` holds the most recent failure for use
        # in the final error dict if all attempts fail.
        last_exception = None
        for attempt in range(self.config.max_retries + 1):
            logger.info(
                "Evaluation attempt | program_id=%s attempt=%d/%d",
                program_id if program_id else "<none>",
                attempt + 1,
                self.config.max_retries + 1,
            )
            # Create a temporary file for the program
            # ``delete=False`` is required because we close the file
            # (exit the with-block) before the user's evaluator opens it
            # by path. We delete manually in the ``finally`` block below.
            with tempfile.NamedTemporaryFile(suffix=self.program_suffix, delete=False) as temp_file:
                temp_file.write(program_code.encode("utf-8"))
                temp_file_path = temp_file.name

            try:
                # Run evaluation
                # Dispatch on the cascade flag. Both branches return
                # either a dict or an EvaluationResult (handled below).
                if self.config.cascade_evaluation:
                    # Run cascade evaluation
                    result = await self._cascade_evaluate(temp_file_path)
                else:
                    # Run direct evaluation
                    result = await self._direct_evaluate(temp_file_path)

                # Process the result based on type
                # Normalises raw dicts into ``EvaluationResult`` so the
                # rest of this method can use a single shape.
                eval_result = self._process_evaluation_result(result)

                # Check if this was a timeout and capture artifacts if enabled
                # Soft-timeout path: the underlying evaluator decided to
                # report a timeout via metrics rather than raising. We
                # fold the timeout details into pending artifacts so the
                # parallel controller's reflection step can act on them.
                if artifacts_enabled and program_id and eval_result.metrics.get("timeout") is True:
                    if program_id not in self._pending_artifacts:
                        self._pending_artifacts[program_id] = {}

                    self._pending_artifacts[program_id].update(
                        {
                            "timeout": True,
                            "timeout_duration": self.config.timeout,
                            "failure_stage": "evaluation",
                            "error_type": "timeout",
                        }
                    )

                # Store artifacts if enabled and present
                # Generic artifact stash — anything the user evaluator
                # attached (e.g. compiler stderr, intermediate IR) is
                # forwarded to the controller via this dict.
                if artifacts_enabled and eval_result.has_artifacts() and program_id:
                    if program_id not in self._pending_artifacts:
                        self._pending_artifacts[program_id] = {}

                    self._pending_artifacts[program_id].update(eval_result.artifacts)
                    logger.debug(
                        f"Program{program_id_str} returned artifacts: "
                        f"{eval_result.artifacts}"
                    )

                elapsed = time.time() - start_time
                logger.info(
                    f"Evaluated program{program_id_str} in {elapsed:.2f}s: "
                    f"{format_metrics_safe(eval_result.metrics)}"
                )

                # Return just metrics for backward compatibility
                # The artifact side-channel is reachable through
                # ``get_pending_artifacts``; downstream code (the
                # database) only ever sees the metrics dict.
                return eval_result.metrics

            except asyncio.TimeoutError:
                # Handle timeout specially - don't retry, just return timeout result
                # Hard-timeout path: ``asyncio.wait_for`` cancelled the
                # executor task. Retrying a deterministic timeout would
                # cost ``timeout`` more seconds for nothing, so we
                # short-circuit with a canonical failure dict.
                logger.warning(f"Evaluation timed out after {self.config.timeout}s")

                # Capture timeout artifacts if enabled
                if artifacts_enabled and program_id:
                    self._pending_artifacts[program_id] = {
                        "timeout": True,
                        "timeout_duration": self.config.timeout,
                        "failure_stage": "evaluation",
                        "error_type": "timeout",
                    }

                # Note the explicit zero values. The database admission
                # gate keys on ``correctness > 0`` — a missing key would
                # historically default to "correct"; we set it to 0.0 to
                # be unambiguous.
                return {
                    "correctness": 0.0,
                    "error": 0.0,
                    "error_type": "timeout",
                    "timeout": True,
                    "execution_time_ms": 0.0,
                    "remaining_noise_budget": 0,
                }

            except Exception as e:
                # Generic-exception path: stash, log, and (if budget
                # remains) retry. Many real-world evaluator failures are
                # transient (e.g. shared GPU contention).
                last_exception = e
                logger.warning(
                    f"Evaluation attempt {attempt + 1}/{self.config.max_retries + 1} failed for program{program_id_str}: {str(e)}"
                )
                # ``traceback.print_exc()`` writes to stderr — useful in
                # interactive sessions but also captured by parent
                # processes that pipe stderr.
                traceback.print_exc()

                # Capture failure artifacts if enabled
                # Overwriting (not updating) is intentional: each retry
                # supersedes the previous attempt's artifacts so the
                # controller sees the *latest* failure mode.
                if artifacts_enabled and program_id:
                    self._pending_artifacts[program_id] = {
                        "stderr": str(e),
                        "traceback": traceback.format_exc(),
                        "failure_stage": "evaluation",
                        "attempt": attempt + 1,
                    }

                # If this is not the last attempt, wait a bit before retrying
                # 1-second backoff is deliberately fixed (not exponential)
                # so total worst-case latency stays predictable:
                # ``timeout * (max_retries + 1) + max_retries`` seconds.
                if attempt < self.config.max_retries:
                    await asyncio.sleep(1.0)  # Wait 1 second before retry

            finally:
                # Clean up temporary file
                # Runs on both success and exception. ``os.path.exists``
                # guards against double-cleanup if the user evaluator
                # already removed the file.
                if os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)

        # All retries failed — return a strict failure dict so the database
        # treats this program as incorrect (diagnostic-only) rather than
        # admitting it to the evolutionary pool. Every failure path MUST
        # set ``correctness: 0.0`` explicitly; missing correctness used to
        # be interpreted as "correct" by the admission gate. ``error`` is
        # kept as the numeric 0.0 sentinel for backward compatibility —
        # the message goes into ``error_message``.
        logger.error(
            f"All evaluation attempts failed for program{program_id_str}. Last error: {str(last_exception)}"
        )
        return {
            "correctness": 0.0,
            "error": 0.0,
            "error_message": f"all_retries_failed: {last_exception}",
        }

    def _process_evaluation_result(self, result: Any) -> EvaluationResult:
        """
        Process evaluation result to handle both dict and EvaluationResult returns

        Args:
            result: Raw result from evaluation function. Accepted types:
                * ``dict`` — wrapped via ``EvaluationResult.from_dict``
                  for backward compatibility with v1 evaluators.
                * ``EvaluationResult`` — passed through unchanged.
                * Anything else — logged as a warning and replaced with
                  an error sentinel ``EvaluationResult(metrics={"error": 0.0})``.

        Returns:
            EvaluationResult instance — never ``None``.

        Raises:
            Nothing — unexpected types are downgraded to a warning + error
            metric.

        Called by:
            ``evaluate_program``, ``_cascade_evaluate``.

        Calls:
            ``EvaluationResult.from_dict``, ``EvaluationResult.__init__``.
        """
        if isinstance(result, dict):
            # Backward compatibility - wrap dict in EvaluationResult
            return EvaluationResult.from_dict(result)
        elif isinstance(result, EvaluationResult):
            # New format - use directly
            return result
        else:
            # Error case - return error metrics
            # We deliberately don't raise — a malformed return from a
            # user evaluator should kill the program, not the run.
            logger.warning(f"Unexpected evaluation result type: {type(result)}")
            return EvaluationResult(metrics={"error": 0.0})

    def get_pending_artifacts(self, program_id: str) -> Optional[Dict[str, Union[str, bytes]]]:
        """
        Get and clear pending artifacts for a program

        Pop semantics: each program_id's artifacts are only retrievable
        once. This is by design — artifacts are large and we want to
        free memory as soon as the controller has consumed them.

        Args:
            program_id: Program ID whose artifacts to retrieve. Must
                match the ``program_id`` passed to ``evaluate_program``.

        Returns:
            Artifacts dictionary or None if not found.

        Raises:
            Nothing.

        Called by:
            * ``ProcessParallelController._evaluate_in_worker``
              (process_parallel.py:664) — invoked immediately after
              ``evaluate_program`` returns to drain the side-channel.
            * Tests under ``tests/test_artifacts*.py``,
              ``tests/test_evaluator_timeout.py``.

        Calls:
            ``dict.pop``.
        """
        return self._pending_artifacts.pop(program_id, None)

    async def _direct_evaluate(
        self, program_path: str
    ) -> Union[Dict[str, float], EvaluationResult]:
        """
        Directly evaluate a program using the evaluation function with timeout

        Single-stage evaluation: just runs the user's ``evaluate``
        function against the program file with the configured timeout.
        Used when ``cascade_evaluation`` is false, or as a fallback when
        cascade is on but ``evaluate_stage1`` is missing.

        Args:
            program_path: Path to the program file

        Returns:
            Dictionary of metrics or EvaluationResult with metrics and artifacts

        Raises:
            asyncio.TimeoutError: If evaluation exceeds timeout
            Exception: If evaluation function raises an exception

        Async semantics:
            ``run_in_executor(None, ...)`` schedules the user's blocking
            ``evaluate`` function on the default thread-pool executor;
            ``asyncio.wait_for`` adds the timeout. Cancellation through
            ``wait_for`` does NOT stop the underlying thread — Python
            cannot interrupt arbitrary native code. The thread will
            continue running until it returns; we just stop awaiting it.
            For deterministic shutdown the user evaluator must support
            cooperative cancellation (e.g. by checking a stop flag).

        Called by:
            ``evaluate_program`` (when cascade disabled),
            ``_cascade_evaluate`` (when cascade stages are missing).

        Calls:
            ``self.evaluate_function`` (user-supplied),
            ``asyncio.wait_for``.
        """

        # Create a coroutine that runs the evaluation function in an executor
        # Inner coroutine isolates the executor invocation so the
        # outer ``wait_for`` only sees one awaitable.
        async def run_evaluation():
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self.evaluate_function, program_path)

        # Run the evaluation with timeout - let exceptions bubble up for retry handling
        # ``wait_for`` raises ``asyncio.TimeoutError`` if the timeout
        # elapses; the caller (``evaluate_program``) catches and handles it.
        result = await asyncio.wait_for(run_evaluation(), timeout=self.config.timeout)

        # Return result as-is to be processed by _process_evaluation_result
        # This supports both dict and EvaluationResult returns, just like _cascade_evaluate
        return result

    async def _cascade_evaluate(
        self, program_path: str
    ) -> Union[Dict[str, float], EvaluationResult]:
        """
        Run cascade evaluation with increasingly challenging test cases

        The cascade lets cheap/fast stages reject obviously broken
        programs before paying for expensive HE simulation. Each stage
        produces metrics; advancement to the next stage is gated on
        ``_passes_threshold`` against ``config.cascade_thresholds``.

        Stage layout:
            stage1 -> threshold[0] -> stage2 -> threshold[1] -> stage3
        Each stage's metrics are merged into a running result; if any
        stage times out or raises, we keep prior results and annotate
        the failure stage in the artifacts.

        Args:
            program_path: Path to the program file written by
                ``evaluate_program``.

        Returns:
            Dictionary of metrics or EvaluationResult with metrics and artifacts.
            Always returns — internal failures are captured into metrics +
            artifacts rather than raised.

        Raises:
            Nothing — the *outer* try/except catches setup errors, and
            each stage has its own try/except. Timeouts within stages
            are caught here so the caller's retry loop does NOT retry
            the cascade on a stage timeout (unlike a top-level timeout).

        Async semantics:
            Each stage is run via its own inner async helper that wraps
            ``loop.run_in_executor``. Stages run sequentially, never in
            parallel — the cascade depends on early-exit semantics.

        Called by:
            ``evaluate_program`` (when ``config.cascade_evaluation``).

        Calls:
            ``importlib.util`` to dynamically reload the evaluation
            module (so users can hot-edit between calls in dev),
            ``module.evaluate_stage1`` / ``2`` / ``3``,
            ``_passes_threshold``,
            ``_process_evaluation_result``,
            ``_create_cascade_error_context``,
            ``_direct_evaluate`` (fallback).
        """
        # Import the evaluation module to get cascade functions if they exist
        try:
            # Add the evaluation file's directory to Python path so it can import local modules
            # Same logic as ``_load_evaluation_function``; duplicated
            # because this method re-imports the module on each cascade
            # call for fresh state.
            eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
            if eval_dir not in sys.path:
                sys.path.insert(0, eval_dir)
                logger.debug(f"Added {eval_dir} to Python path for cascade evaluation")

            spec = importlib.util.spec_from_file_location("evaluation_module", self.evaluation_file)
            if spec is None or spec.loader is None:
                # Fallback to direct evaluation if the spec can't be
                # built — better than failing the whole evaluation.
                return await self._direct_evaluate(program_path)

            # NOTE: this re-execs the user's module on every cascade call.
            # That's intentional — it lets long-running runs pick up
            # evaluator hot-fixes — but means top-level state in the
            # user evaluator is reset per cascade call.
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Check if cascade functions exist
            # Without stage1 there's nothing for the cascade to do —
            # gracefully fall back to direct evaluation.
            if not hasattr(module, "evaluate_stage1"):
                return await self._direct_evaluate(program_path)

            # ----- Stage 1 ---------------------------------------------
            # Run first stage with timeout
            try:

                async def run_stage1():
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, module.evaluate_stage1, program_path)

                stage1_result = await asyncio.wait_for(run_stage1(), timeout=self.config.timeout)
                stage1_eval_result = self._process_evaluation_result(stage1_result)
            except asyncio.TimeoutError:
                # Stage timeouts are *trapped here* (not propagated) —
                # we encode timeout-as-data so the controller's retry
                # loop doesn't see a TimeoutError and skip retries
                # globally. Returning here exits the cascade entirely.
                logger.warning(f"Stage 1 evaluation timed out after {self.config.timeout}s")
                return EvaluationResult(
                    metrics={"stage1_passed": 0.0, "error": 0.0, "timeout": True},
                    artifacts={
                        "failure_stage": "stage1",
                        "timeout": True,
                    },
                )
            except Exception as e:
                logger.error(f"Error in stage 1 evaluation: {str(e)}")
                # Capture stage 1 failure with enhanced context
                # Rich context (timestamp, error type, cascade config)
                # helps the reflection step root-cause failures.
                error_context = self._create_cascade_error_context("stage1", e)
                return EvaluationResult(
                    metrics={"stage1_passed": 0.0, "error": 0.0},
                    artifacts={
                        "stderr": str(e),
                        "traceback": traceback.format_exc(),
                        **error_context,
                    },
                )

            # Check threshold
            # If stage 1 didn't clear the bar, return early with stage 1
            # results — no point spending CPU on stage 2.
            if not self._passes_threshold(
                stage1_eval_result.metrics, self.config.cascade_thresholds[0]
            ):
                return stage1_eval_result

            # Check if second stage exists
            # Stage 1 alone is a valid configuration; if no stage 2 the
            # cascade simply terminates with whatever stage 1 produced.
            if not hasattr(module, "evaluate_stage2"):
                return stage1_eval_result

            # ----- Stage 2 ---------------------------------------------
            # Run second stage with timeout
            try:

                async def run_stage2():
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, module.evaluate_stage2, program_path)

                stage2_result = await asyncio.wait_for(run_stage2(), timeout=self.config.timeout)
                stage2_eval_result = self._process_evaluation_result(stage2_result)
            except asyncio.TimeoutError:
                logger.warning(f"Stage 2 evaluation timed out after {self.config.timeout}s")
                # Capture stage 2 failure, but keep stage 1 results
                # Critical invariant: when a later stage fails we
                # *retain* the earlier stage's metrics/artifacts —
                # losing them would penalise programs that passed stage 1
                # cleanly just because stage 2 was flaky.
                stage1_eval_result.artifacts.update(
                    {
                        "stage2_timeout": True,
                        "failure_stage": "stage2",
                    }
                )
                stage1_eval_result.metrics["stage2_passed"] = 0.0
                stage1_eval_result.metrics["timeout"] = True
                return stage1_eval_result
            except Exception as e:
                logger.error(f"Error in stage 2 evaluation: {str(e)}")
                # Capture stage 2 failure, but keep stage 1 results
                stage1_eval_result.artifacts.update(
                    {
                        "stage2_stderr": str(e),
                        "stage2_traceback": traceback.format_exc(),
                        "failure_stage": "stage2",
                    }
                )
                stage1_eval_result.metrics["stage2_passed"] = 0.0
                return stage1_eval_result

            # Merge results from stage 1 and 2
            # ----- Merge stage 1 + 2 metrics ---------------------------
            merged_metrics = {}
            # Convert all values to float to avoid type errors
            # Filter out the ``error`` sentinel — it's a string-bearing
            # field used elsewhere as a 0.0 numeric placeholder; mixing
            # it into per-metric sums confuses downstream scoring.
            # Stage-2 keys *overwrite* stage-1 keys when they collide,
            # which lets later stages refine earlier estimates.
            for name, value in stage1_eval_result.metrics.items():
                if isinstance(value, (int, float)) and name != "error":
                    merged_metrics[name] = float(value)

            for name, value in stage2_eval_result.metrics.items():
                if isinstance(value, (int, float)) and name != "error":
                    merged_metrics[name] = float(value)

            # Merge artifacts
            # Same overwrite semantics: stage-2 wins on key collision.
            merged_artifacts = {}
            merged_artifacts.update(stage1_eval_result.artifacts)
            merged_artifacts.update(stage2_eval_result.artifacts)

            merged_result = EvaluationResult(metrics=merged_metrics, artifacts=merged_artifacts)

            # Check threshold for stage 3
            # Two gates:
            #   1. ``cascade_thresholds`` must have at least 2 entries,
            #   2. The merged stage-1+2 metrics must clear threshold[1].
            # The length check guards against misconfigurations.
            if len(self.config.cascade_thresholds) < 2 or not self._passes_threshold(
                merged_result.metrics, self.config.cascade_thresholds[1]
            ):
                return merged_result

            # Check if third stage exists
            if not hasattr(module, "evaluate_stage3"):
                return merged_result

            # ----- Stage 3 ---------------------------------------------
            # Run third stage with timeout
            try:

                async def run_stage3():
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, module.evaluate_stage3, program_path)

                stage3_result = await asyncio.wait_for(run_stage3(), timeout=self.config.timeout)
                stage3_eval_result = self._process_evaluation_result(stage3_result)
            except asyncio.TimeoutError:
                logger.warning(f"Stage 3 evaluation timed out after {self.config.timeout}s")
                # Capture stage 3 failure, but keep previous results
                # Same retain-prior-stages invariant as stage 2.
                merged_result.artifacts.update(
                    {
                        "stage3_timeout": True,
                        "failure_stage": "stage3",
                    }
                )
                merged_result.metrics["stage3_passed"] = 0.0
                merged_result.metrics["timeout"] = True
                return merged_result
            except Exception as e:
                logger.error(f"Error in stage 3 evaluation: {str(e)}")
                # Capture stage 3 failure, but keep previous results
                merged_result.artifacts.update(
                    {
                        "stage3_stderr": str(e),
                        "stage3_traceback": traceback.format_exc(),
                        "failure_stage": "stage3",
                    }
                )
                merged_result.metrics["stage3_passed"] = 0.0
                return merged_result

            # Merge stage 3 results
            # Stage 3 metrics overwrite the merged stage-1+2 dict on
            # key collision — final-stage values are the most
            # authoritative measurements.
            for name, value in stage3_eval_result.metrics.items():
                if isinstance(value, (int, float)) and name != "error":
                    merged_result.metrics[name] = float(value)

            merged_result.artifacts.update(stage3_eval_result.artifacts)

            return merged_result

        except Exception as e:
            # Outer catch: setup errors (sys.path, importlib) before any
            # stage even runs. The error context tags this as
            # ``cascade_setup`` so reflection knows it's not a program
            # bug but an infrastructure failure.
            logger.error(f"Error in cascade evaluation: {str(e)}")
            # Return proper cascade failure result with enhanced context
            error_context = self._create_cascade_error_context("cascade_setup", e)
            return EvaluationResult(
                metrics={"stage1_passed": 0.0, "error": 0.0},
                artifacts={
                    "stderr": str(e),
                    "traceback": traceback.format_exc(),
                    **error_context,
                },
            )

    def _create_cascade_error_context(self, stage: str, error: Exception) -> dict:
        """
        Create rich error context for cascade failures

        The returned dict is merged into the artifacts side-channel and
        consumed by the parallel controller's reflection step (which
        prompts the LLM to learn from past failures). Including the
        cascade config + timeout makes those reflections grounded in the
        actual run conditions rather than abstract advice.

        Args:
            stage: The stage where the error occurred. One of
                ``"stage1"`` / ``"stage2"`` / ``"stage3"`` /
                ``"cascade_setup"``.
            error: The exception that was raised. Only its ``type`` name
                and ``str()`` are recorded; the full traceback is
                captured separately by the caller.

        Returns:
            Dictionary with enhanced error context. Keys:
                * ``failure_stage`` — same as the ``stage`` arg.
                * ``error_type`` — class name of ``error``.
                * ``error_message`` — ``str(error)``.
                * ``timestamp`` — Unix epoch float at error time.
                * ``cascade_config`` — bool, cascade enabled?
                * ``cascade_thresholds`` — list of threshold floats.
                * ``timeout_config`` — int seconds.
                * ``evaluation_file`` — path string.

        Raises:
            Nothing.

        Called by:
            ``_cascade_evaluate`` (stage1 and outer setup catches).

        Calls:
            ``time.time``, builtin ``type()`` / ``str()``.
        """
        # Local import keeps the module-level import surface minimal in
        # the (rare) case this method is called.
        import time

        return {
            "failure_stage": stage,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "timestamp": time.time(),
            "cascade_config": self.config.cascade_evaluation,
            "cascade_thresholds": getattr(self.config, "cascade_thresholds", []),
            "timeout_config": self.config.timeout,
            "evaluation_file": self.evaluation_file,
        }

    def _passes_threshold(self, metrics: Dict[str, float], threshold: float) -> bool:
        """Check if metrics pass a threshold for cascade stage gating.

        Cascade stages are gated on per-stage quality-like signals
        (``stage1_score``, etc.) the caller exposes — we average the
        remaining numeric metrics. This is intentional here: cascade
        stages run BEFORE the program enters the Pareto-MOQD archive, so
        no archive-level signal exists yet.

        Algorithm:
            1. If ``metrics`` is empty -> ``False``.
            2. Drop the ``error`` sentinel and any non-numeric values.
            3. Cast survivors to float; if none survive -> ``False``.
            4. Return ``mean(survivors) >= threshold``.

        Args:
            metrics: The current stage's metrics dict.
            threshold: Cutoff against which the *mean* of valid metrics
                is compared. Pulled from
                ``config.cascade_thresholds[stage_idx]`` by the caller.

        Returns:
            ``True`` if the metrics' mean clears the threshold, else
            ``False``.

        Raises:
            Nothing — invalid values are silently filtered.

        Called by:
            ``_cascade_evaluate`` (between stages 1->2 and 2->3).

        Calls:
            Builtin ``isinstance``, ``sum``, ``len``, ``float``.
        """
        if not metrics:
            return False

        valid_metrics = []
        for name, value in metrics.items():
            # Skip the ``error`` sentinel and non-numeric entries
            # (strings like ``error_type``, dicts, etc.).
            if name == "error" or not isinstance(value, (int, float)):
                continue
            try:
                valid_metrics.append(float(value))
            except (TypeError, ValueError):
                # Defensive: numpy NaN / Inf can sometimes refuse the
                # float() cast. Skip rather than fail.
                continue
        if not valid_metrics:
            return False
        # Simple arithmetic mean — appropriate when stage signals are
        # already on a comparable [0, 1] scale.
        return sum(valid_metrics) / len(valid_metrics) >= threshold

    async def evaluate_multiple(
        self,
        programs: List[Tuple[str, str]],
    ) -> List[Dict[str, float]]:
        """
        Evaluate multiple programs in parallel

        Convenience batched wrapper around ``evaluate_program``. Each
        program is dispatched through the ``TaskPool`` so concurrency
        is capped at ``config.parallel_evaluations`` regardless of the
        input length.

        Args:
            programs: List of (program_code, program_id) tuples. Order
                is preserved in the output.

        Returns:
            List of metric dictionaries — one per input tuple, in the
            same order.

        Raises:
            Anything that escapes ``evaluate_program`` (which itself
            never raises in practice — see its docstring).

        Async semantics:
            ``asyncio.gather`` waits for *all* tasks; if any single
            evaluation raises, the others are still awaited (but their
            results are not visible until all complete). The TaskPool
            limits in-flight work; gather just collects results.

        Called by:
            Currently no in-tree callers — kept as a public API for
            external batch-mode usage and future migration paths.

        Calls:
            ``TaskPool.create_task``, ``asyncio.gather``,
            ``evaluate_program``.
        """
        # One task per program, all funnelled through the same pool.
        tasks = [
            self.task_pool.create_task(self.evaluate_program, program_code, program_id)
            for program_code, program_id in programs
        ]

        return await asyncio.gather(*tasks)
