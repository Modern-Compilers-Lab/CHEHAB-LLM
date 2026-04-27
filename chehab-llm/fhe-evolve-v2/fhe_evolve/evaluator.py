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
massaging (timeout / retry). The actual FHE-cost arithmetic
(multiplicative depth, rotation count, weighted-cost proxy) lives inside
the user's ``evaluation_file`` and inside ``fhe_evolve/veclang_tools``.

Concurrency model
-----------------
``Evaluator`` itself is single-instance per run; ``evaluate_program``
runs the user evaluator inside ``loop.run_in_executor(None, ...)`` —
i.e. the default ``ThreadPoolExecutor``. Per-iteration parallelism is
provided by the worker-process pool in ``process_parallel.py`` and by
the in-worker ``asyncio.gather`` over the N candidates per iteration.
The evaluator does not run its own asyncio-level concurrency limiter.
"""

import asyncio
import importlib.util
import logging
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Union

from fhe_evolve.config import EvaluatorConfig
from fhe_evolve.evaluation_result import EvaluationResult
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
      2. resolves the ``evaluate`` callable from it.

    The instance is then long-lived: every child program that the
    evolutionary loop produces is fed through ``evaluate_program``.

    Key state attributes:
        config (EvaluatorConfig): Evaluator-specific config — timeout,
            retries, parallel evaluations, artifact storage cap.
        evaluation_file (str): Path to the user-supplied harness module.
        program_suffix (str): Extension for the temporary file we write
            each program to (matches the source language, e.g. ``.vec``).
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
        suffix: Optional[str] = ".py",
    ):
        """Wire up an evaluator and load the user-supplied evaluate function.

        Args:
            config: ``EvaluatorConfig`` with timeout, max_retries, and
                parallel-evaluations cap.
            evaluation_file: Filesystem path to a Python module exporting
                an ``evaluate(program_path) -> dict | EvaluationResult``
                function.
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
            ``_load_evaluation_function``.
        """
        self.config = config
        self.evaluation_file = evaluation_file
        self.program_suffix = suffix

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

        # Dedicated single-worker thread-pool for the user evaluator.
        # Python cannot truly interrupt a thread executing arbitrary
        # native code, so an evaluation that hangs past
        # ``config.timeout`` will continue to run inside whatever
        # thread it was scheduled on. Using the *default* event-loop
        # executor for that work would let the hung thread
        # accumulate inside a process-wide pool — the next 100
        # iterations could each contribute a leaked hung thread,
        # exhaust the pool, and stall the worker. By owning a
        # private ``ThreadPoolExecutor(max_workers=1)`` we can call
        # ``shutdown(wait=False)`` on timeout and replace it with a
        # fresh executor; the leaked thread is contained to its own
        # abandoned executor and the next evaluation gets a clean
        # slot. Process-level cleanup still requires the worker
        # process to exit eventually.
        from concurrent.futures import ThreadPoolExecutor as _TPE
        self._user_eval_executor: Optional[_TPE] = _TPE(
            max_workers=1,
            thread_name_prefix=f"user-evaluator[{Path(evaluation_file).stem}]",
        )

        logger.info(f"Initialized evaluator with {evaluation_file}")

    def _replace_user_eval_executor(self) -> None:
        """Abandon the current single-worker pool, install a fresh one.

        Called from the timeout path so a hung user evaluator thread
        does not block subsequent evaluations. ``shutdown(wait=False)``
        signals the executor to refuse new work and lets the hung
        thread complete in its own time; the next evaluation hits a
        brand-new executor with an empty work queue.
        """
        from concurrent.futures import ThreadPoolExecutor as _TPE
        old = self._user_eval_executor
        self._user_eval_executor = _TPE(
            max_workers=1,
            thread_name_prefix=f"user-evaluator[{Path(self.evaluation_file).stem}]",
        )
        if old is not None:
            try:
                old.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                # ``cancel_futures`` only exists on Python 3.9+; the
                # codebase targets 3.12 but be defensive in case a
                # downstream subclass overrides ``shutdown``.
                old.shutdown(wait=False)

    def _load_evaluation_function(self) -> None:
        """Load the evaluation function from the evaluation file.

        Dynamically imports ``self.evaluation_file`` as a Python module
        named ``"evaluation_module"`` (registered in ``sys.modules``),
        prepends its containing directory to ``sys.path`` so the harness
        can import sibling helpers, and binds the ``evaluate`` symbol to
        ``self.evaluate_function``.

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
            ``spec.loader.exec_module``.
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
        except Exception as e:
            # Log + re-raise so callers see the original traceback. We
            # log here so the failure is captured even if the caller
            # discards the exception.
            logger.error(f"Error loading evaluation function: {str(e)}")
            raise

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
            2. Run the user evaluator via ``_direct_evaluate``.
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
            * ``ProcessParallelController._evaluate_in_worker``
              (process_parallel.py:660) — the *primary* evolutionary
              hot-path call site.
            * Tests under ``tests/`` and ``tests/integration/``.

        Calls:
            ``_direct_evaluate``,
            ``_process_evaluation_result``,
            ``tempfile.NamedTemporaryFile``.
        """
        start_time = time.time()
        # ``program_id_str`` is purely cosmetic — used to interpolate
        # into log messages; leading space when an id is set, empty
        # otherwise so log lines remain grammatical.
        program_id_str = f" {program_id}" if program_id else ""
        logger.info(
            "Evaluation start | program_id=%s code_chars=%d timeout=%ss max_retries=%d",
            program_id if program_id else "<none>",
            len(program_code),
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
                # Run the user evaluator. Returns a dict or
                # EvaluationResult (both shapes handled below).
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

                # Unified failure schema: every failure path emits
                # ``correctness=0.0``, a human-readable ``error`` string,
                # and an ``error_category`` token. Downstream consumers
                # (sampler failed-children renderer, diagnosis prompt,
                # evaluation feedback) can rely on the same shape across
                # timeout, retry-exhaustion, and malformed-return paths.
                return {
                    "correctness": 0.0,
                    "error": f"timeout after {self.config.timeout}s",
                    "error_category": "timeout",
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

        # All retries failed — return the unified failure dict so the
        # database treats this program as incorrect (diagnostic-only)
        # rather than admitting it to the evolutionary pool. Every
        # failure path emits the same schema:
        # ``correctness=0.0`` + ``error`` (string) + ``error_category``.
        logger.error(
            f"All evaluation attempts failed for program{program_id_str}. Last error: {str(last_exception)}"
        )
        return {
            "correctness": 0.0,
            "error": f"all_retries_failed: {last_exception}",
            "error_category": "compiler",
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
            ``evaluate_program``.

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
            # Error case - return the unified failure dict.
            # We deliberately don't raise — a malformed return from a
            # user evaluator should kill the program, not the run.
            # Schema matches the timeout / retries-exhausted paths so
            # every downstream consumer sees the same shape.
            logger.warning(f"Unexpected evaluation result type: {type(result)}")
            return EvaluationResult(metrics={
                "correctness": 0.0,
                "error": f"malformed evaluator return: {type(result).__name__}",
                "error_category": "parse",
            })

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

        Single-stage evaluation: runs the user's ``evaluate`` function
        against the program file with the configured timeout. The only
        evaluation path — there is no multi-stage cascade.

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
            ``evaluate_program``.

        Calls:
            ``self.evaluate_function`` (user-supplied),
            ``asyncio.wait_for``.
        """

        # Run the user evaluator on the private single-worker pool so
        # a timeout can replace the executor without affecting the
        # event loop's default pool (see ``__init__`` for rationale).
        async def run_evaluation():
            loop = asyncio.get_event_loop()
            executor = self._user_eval_executor
            return await loop.run_in_executor(
                executor, self.evaluate_function, program_path,
            )

        try:
            result = await asyncio.wait_for(
                run_evaluation(), timeout=self.config.timeout,
            )
        except asyncio.TimeoutError:
            # Hung user thread is now isolated inside its own
            # abandoned executor. Replace the pool so the next
            # evaluation does not queue behind the hung thread.
            #
            # Containment, not termination. Python threads cannot be
            # forcibly killed, so a runaway user evaluator keeps
            # consuming CPU/memory inside the abandoned executor until
            # it returns on its own. The replacement keeps subsequent
            # evaluations responsive but a chronic hang at this layer
            # leaks resources for the rest of the worker's lifetime.
            # The full fix is multiprocessing.Process isolation
            # (subprocess that can be SIGKILL'd) — that is a much
            # larger change. For now, accept that a single-slot
            # ThreadPoolExecutor swap contains the symptom but does
            # not cure the underlying behaviour.
            self._replace_user_eval_executor()
            raise

        # Return result as-is for ``_process_evaluation_result`` to
        # normalise. Supports both raw dict and EvaluationResult returns.
        return result

