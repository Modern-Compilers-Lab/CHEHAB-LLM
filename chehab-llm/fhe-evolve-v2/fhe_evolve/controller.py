"""
Main controller for FHE-Evolve.

Orchestrates the evolutionary optimisation loop for veclang expressions.
Always full-expression mode (no diffs). Loads pluggable
validator via config.

Module role within the FHE-Evolve algorithm
-------------------------------------------
This module is the *outer* driver of the evolutionary compiler. The full
end-to-end algorithm has three layers:

    1. ``FHEEvolve`` (this file)           — top-level orchestrator. Owns
       configuration, the program ``ProgramDatabase`` (island-based
       MAP-Elites archive), the ``Evaluator``, the ``LLMEnsemble``, the
       ``PromptSampler``, and the ``EvolutionTracer``. Responsible for:
         * one-time setup (logging, RNG seeding, manual-mode queue),
         * loading the initial program and seeding all islands,
         * optional pattern-memory (Phase-3) seeding,
         * delegating the main loop to ``ProcessParallelController``,
         * checkpointing and final summary.
    2. ``ProcessParallelController`` (process_parallel.py) — multi-process
       evolutionary loop. For each iteration: samples a parent from the
       database, asks the LLM ensemble for a mutation, and evaluates the
       child via this module's ``Evaluator``.
    3. ``Evaluator`` (evaluator.py) — sandboxed correctness + FHE-cost
       scoring of each candidate program.

The evolutionary search itself is implemented in the parallel controller;
``FHEEvolve`` is intentionally thin so that initialisation, checkpointing
and shutdown are kept out of the hot path.

The controller is the entry point that the high-level ``api.py`` and
the ``cli.py`` instantiate (see ``fhe_evolve/__init__.py``).
"""

import logging
import os
import shutil
import signal
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

# Internal package imports — note we deliberately import the *classes*
# rather than the modules so the controller's namespace stays small and
# explicit. ``Config`` is the single source of truth for all run-level
# knobs; everything below derives its behaviour from it.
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

# Module-level logger. ``__name__`` is ``fhe_evolve.controller`` so the
# root configuration in ``_setup_logging`` will route messages here
# through the package-wide handlers.
logger = logging.getLogger(__name__)


def _format_metrics(metrics: Dict[str, Any]) -> str:
    """Safely format a metrics dict for human-readable logging.

    Walks every (name, value) pair and renders it as ``name=value``. Numeric
    values are formatted with four-decimal precision so logs line up
    visually; non-numeric values (strings, booleans, dicts) are rendered
    via their default ``str()`` representation. Booleans are intentionally
    excluded from the numeric-formatting branch even though ``bool`` is a
    subclass of ``int`` in Python — we want ``True`` printed as ``True``
    rather than ``1.0000``.

    Args:
        metrics: Mapping of metric name to value. Values may be ``int``,
            ``float``, ``bool``, ``str``, or any object with a sensible
            ``__str__``. The mapping order is preserved in the output.

    Returns:
        A comma-separated string such as ``"correctness=1.0000, depth=3"``.
        Returns an empty string when ``metrics`` is empty.

    Raises:
        Nothing — formatting failures are caught and degraded to ``str()``.

    Called by:
        Currently unused outside the module — kept as a fallback formatter
        adjacent to ``format_metrics_safe`` (which is the actually-imported
        helper). Retained because external scripts have historically
        imported it.

    Calls:
        ``isinstance``, builtin string formatting only.
    """
    formatted_parts = []
    # Iterate preserving insertion order so callers can rely on metric
    # ordering when the dict is constructed deliberately.
    for name, value in metrics.items():
        # Treat numeric values specially — but exclude bool, which is a
        # subclass of int in Python. ``True``/``False`` rendered as
        # ``1.0000``/``0.0000`` would be confusing in logs.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                # Four-decimal precision keeps logs aligned and readable
                # for typical scores in [0, 1] and small integer counts.
                formatted_parts.append(f"{name}={value:.4f}")
            except (ValueError, TypeError):
                # Defensive fallback: certain numpy scalar types or
                # NaN/Inf edge cases can occasionally raise during
                # format. Degrade gracefully to default repr.
                formatted_parts.append(f"{name}={value}")
        else:
            # Strings, bools, dicts, and unknown types fall through here.
            formatted_parts.append(f"{name}={value}")
    return ", ".join(formatted_parts)


class FHEEvolve:
    """
    Main controller for FHE-Evolve.

    Orchestrates the evolution process for FHE veclang expressions.
    Always full-expression mode (no diffs). Supports pluggable
    validator via config.

    Role and lifecycle
    ------------------
    A single ``FHEEvolve`` instance represents one *run* of the
    evolutionary compiler. Construction wires up every component the
    inner loop needs; ``run()`` then drives the loop until either
    ``max_iterations`` is reached, ``early_stopping`` triggers in the
    parallel controller, or a SIGINT/SIGTERM is received.

    Lifecycle:
      * ``__init__``  — load config/initial program, set RNG seeds,
        prepare logging, manual-mode queue, validator, LLM ensemble,
        prompt sampler, ``ProgramDatabase``, ``Evaluator`` and (optional)
        ``EvolutionTracer``. NOTE: ``parallel_controller`` is *None* at
        end of ``__init__`` and only built inside ``run()``.
      * ``run()``    — seed island 0 with the initial program, copy it to
        every other island so none start empty, optionally inject
        pattern-memory seeds, then hand control to the
        ``ProcessParallelController``.
      * Shutdown    — stop the parallel controller, close the tracer,
        save the best program and the run summary JSON.

    Key state attributes set by ``__init__`` / ``run``:
        config (Config): Top-level configuration for the entire run.
        output_dir (str): Directory under which checkpoints, best program,
            logs, and the evolution summary are written.
        initial_program_path (str): Filesystem path to the seed program.
        initial_program_code (str): Cached contents of the seed program.
        file_extension (str): Extension used when writing best/checkpoint
            programs back to disk (typically ``.vec``).
        expression_validator (callable): Pluggable validator used when
            seeding pattern-memory templates.
        llm_ensemble (LLMEnsemble): Pool of LLM clients used for mutation
            generation by the parallel controller.
        prompt_sampler (PromptSampler): Builds prompts from population
            samples; passed by reference to the parallel controller.
        database (ProgramDatabase): Island-based MAP-Elites archive.
        evaluator (Evaluator): Correctness + FHE-cost scorer.
        evaluation_file (str): Path to the user-provided evaluation
            harness module (must expose ``evaluate``).
        evolution_tracer (Optional[EvolutionTracer]): JSON/CSV/Parquet
            recorder of every iteration if ``config.evolution_trace``
            is enabled, else ``None``.
        parallel_controller (Optional[ProcessParallelController]):
            Inner-loop driver — set by ``run()`` and torn down in its
            ``finally`` block.
    """

    def __init__(
        self,
        initial_program_path: str,
        evaluation_file: str,
        config: Config,
        output_dir: Optional[str] = None,
    ):
        """Wire up all subsystems for a single evolutionary run.

        The constructor performs setup *only* — it never executes any
        evaluations or LLM calls. Order of operations is load-bearing:
        config first, then output dir, then logging (so subsequent
        log lines actually go to the file), then RNG seeding, then
        program loading, then the heavy components (database / evaluator
        / tracer).

        Args:
            initial_program_path: Filesystem path to the initial veclang
                expression (the "seed" program). Its directory becomes the
                default ``output_dir`` if none is supplied; its extension
                determines ``file_extension``.
            evaluation_file: Filesystem path to a Python module that
                exports an ``evaluate(program_path) -> dict|EvaluationResult``
                function. Loaded by the evaluator at construction time.
            config: Fully-populated ``Config`` instance — see
                ``fhe_evolve.config``. The same instance is mutated in
                place to inject derived seeds and the manual-mode queue
                directory.
            output_dir: Optional override for the run's output directory.
                If ``None``, defaults to ``<initial_program_dir>/fhe_evolve_output``.

        Returns:
            None.

        Raises:
            FileNotFoundError: If ``initial_program_path`` cannot be
                opened in ``_load_initial_program``.
            ValueError / ImportError / AttributeError: Bubbled up from
                ``Evaluator._load_evaluation_function`` if the
                ``evaluation_file`` is missing or malformed.

        Called by:
            * ``fhe_evolve/api.py``: ``run_evolution`` (line 127)
            * ``fhe_evolve/cli.py``: ``main_async`` (line 78)
            * ``tests/test_checkpoint_resume.py``, ``tests/test_iteration_counting.py``,
              ``tests/test_file_extension_preservation.py``,
              ``tests/integration/test_evolution_pipeline.py``,
              ``tests/integration/test_migration_with_llm.py``,
              ``tests/integration/test_checkpoint_with_llm.py``.

        Calls:
            ``_setup_logging``, ``_setup_manual_mode_queue``,
            ``_load_initial_program``, ``load_expression_validator``,
            ``LLMEnsemble.__init__``, ``PromptSampler.__init__``,
            ``ProgramDatabase.__init__``, ``Evaluator.__init__``,
            ``EvolutionTracer.__init__``.
        """
        # Persist the raw config — every helper below reads from
        # ``self.config`` rather than passing values around explicitly.
        self.config = config

        # Output directory defaults to a sibling of the initial program.
        # ``os.makedirs(..., exist_ok=True)`` is idempotent so re-running
        # against an existing run dir is safe.
        self.output_dir = output_dir or os.path.join(
            os.path.dirname(initial_program_path), "fhe_evolve_output"
        )
        os.makedirs(self.output_dir, exist_ok=True)

        # Logging must be configured *before* any further INFO calls so
        # they end up in the per-run log file. ``_setup_manual_mode_queue``
        # also logs and is therefore strictly downstream of logging setup.
        self._setup_logging()
        self._setup_manual_mode_queue()

        # ----- Reproducibility: seed every RNG we control --------------
        # We seed Python's ``random`` and NumPy's global RNG with the
        # configured seed. The LLM gets a *derived* seed so that "same
        # config, different LLM revisions" produce different sampling but
        # the rest of the pipeline (database, prompt sampler, tracer) is
        # bit-identical run-to-run.
        if self.config.random_seed is not None:
            import hashlib
            import random
            import numpy as np

            # Seed the standard library + NumPy globals.
            random.seed(self.config.random_seed)
            np.random.seed(self.config.random_seed)

            # Derive a stable but distinct seed for the LLM by hashing the
            # base seed with the literal byte tag ``b"llm"``. Truncating
            # to the first 8 hex chars and modding by 2**31 keeps the
            # value within the signed 32-bit range that most LLM SDKs
            # accept as a ``seed`` argument.
            base_seed = str(self.config.random_seed).encode("utf-8")
            llm_seed = int(hashlib.md5(base_seed + b"llm").hexdigest()[:8], 16) % (2**31)
            self.config.llm.random_seed = llm_seed
            # Inject the same LLM seed into every model config that does
            # not already carry an explicit one. This keeps user-set
            # per-model seeds intact (override-friendly).
            for model_cfg in self.config.llm.models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed
            for model_cfg in self.config.llm.evaluator_models:
                if not hasattr(model_cfg, "random_seed") or model_cfg.random_seed is None:
                    model_cfg.random_seed = llm_seed

            logger.info(f"Set random seed to {self.config.random_seed}")

        # ----- Load the initial (seed) program --------------------------
        # The reference path is exported as an environment variable so
        # the user-provided evaluator (loaded as a separate Python module)
        # can locate the original specification when computing semantic
        # equivalence — this is the canonical channel between the
        # controller and the sandboxed evaluator process.
        self.initial_program_path = initial_program_path
        self.initial_program_code = self._load_initial_program()
        os.environ["REFERENCE_EXPRESSION_PATH"] = str(Path(initial_program_path).resolve())

        # ----- Language defaulting -------------------------------------
        # FHE-Evolve targets veclang by default; ``config.language`` is
        # respected when explicitly set (e.g. "py" for unit tests).
        if not self.config.language:
            self.config.language = "veclang"

        # ----- File extension resolution -------------------------------
        # Used by ``_save_best_program`` / ``_save_checkpoint`` to write
        # children to disk with the correct suffix.
        # Resolution priority:
        #   1. Extension of the initial program path (most authoritative).
        #   2. ``config.file_suffix`` (legacy override).
        #   3. ``.vec`` (final fallback for veclang).
        self.file_extension = os.path.splitext(initial_program_path)[1]
        if not self.file_extension:
            self.file_extension = self.config.file_suffix or ".vec"
        elif not self.file_extension.startswith("."):
            # ``os.path.splitext`` always returns extensions with the
            # leading dot, so this branch only fires if ``file_suffix``
            # in config was set without the dot — normalize defensively.
            self.file_extension = f".{self.file_extension}"
        # Propagate the final extension back into the config so worker
        # processes (which receive the config, not this controller) see
        # the same value. The check ``== ".vec"`` deliberately treats the
        # default sentinel as "user did not customise" and overwrites it.
        if not hasattr(self.config, "file_suffix") or self.config.file_suffix == ".vec":
            self.config.file_suffix = self.file_extension

        # ----- Pluggable expression validator --------------------------
        # The validator is dotted-path-loaded so end-users can swap in
        # custom syntax checks without modifying this package. Used during
        # pattern-memory seeding to filter syntactically broken templates
        # before paying for a full evaluation.
        self.expression_validator = load_expression_validator(self.config.expression_validator_module)

        # ----- LLM ensemble --------------------------------------------
        # The ensemble owns the per-model HTTP clients and weighted
        # sampling logic. Mutation generation happens in worker
        # processes, which re-create the ensemble from ``config.llm.models``;
        # the instance held here is used only for the rare in-process
        # callsites (e.g. initial seeding diagnostics).
        self.llm_ensemble = LLMEnsemble(self.config.llm.models)

        # PromptSampler builds the prompt that wraps the parent program
        # plus inspiration/top samples drawn from the database.
        self.prompt_sampler = PromptSampler(self.config.prompt)

        # ----- Program database ----------------------------------------
        # Island-based MAP-Elites archive. We propagate the run-level
        # seed into the database config so its internal RNG (used for
        # parent selection, migration, etc.) is reproducible.
        if self.config.random_seed is not None:
            self.config.database.random_seed = self.config.random_seed
        self.database = ProgramDatabase(self.config.database)

        # ----- Evaluator -----------------------------------------------
        # The suffix is taken from the initial program path so the
        # temporary file written during evaluation matches the language's
        # expected extension (e.g. ``.vec`` for veclang).
        self.evaluator = Evaluator(
            self.config.evaluator,
            evaluation_file,
            database=self.database,
            suffix=Path(self.initial_program_path).suffix,
        )
        self.evaluation_file = evaluation_file

        logger.info(f"Initialized FHEEvolve with {initial_program_path}")

        # ----- Evolution tracer (optional) -----------------------------
        # The tracer streams every iteration's parent/child/metrics to
        # disk for offline analysis (convergence plots, ablations, etc.).
        # When disabled we set the attribute to ``None`` so downstream
        # ``if self.evolution_tracer:`` guards behave uniformly.
        if self.config.evolution_trace.enabled:
            trace_output_path = self.config.evolution_trace.output_path
            if not trace_output_path:
                # Default tracer file lives next to the run logs.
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

        # ``parallel_controller`` is created lazily inside ``run()`` —
        # this lets us construct ``FHEEvolve`` cheaply in tests without
        # spawning worker processes.
        self.parallel_controller = None

    def _setup_logging(self) -> None:
        """Configure root logging for the run.

        Creates a per-run timestamped log file under ``<output_dir>/logs``
        (or ``config.log_dir`` if explicitly set), at the verbosity
        specified by ``config.log_level``. Console output is also enabled
        so users see progress live. Existing managed handlers are reset
        to avoid duplicate lines when a process re-instantiates
        ``FHEEvolve`` in the same Python interpreter (common in tests).

        Args:
            None.

        Returns:
            None.

        Raises:
            OSError: If the log directory cannot be created.

        Called by:
            ``FHEEvolve.__init__``.

        Calls:
            ``configure_root_logging`` from ``fhe_evolve.logging_utils``.
        """
        log_dir = self.config.log_dir or os.path.join(self.output_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)

        # Timestamped filename so multiple runs into the same output dir
        # do not clobber earlier logs.
        log_file = os.path.join(log_dir, f"fhe_evolve_{time.strftime('%Y%m%d_%H%M%S')}.log")
        configure_root_logging(
            level=self.config.log_level,
            log_file=log_file,
            add_console=True,
            reset_managed_handlers=True,
        )

        logger.info(f"Logging to {log_file}")

    def _setup_manual_mode_queue(self) -> None:
        """Prepare the on-disk task queue used by manual-mode LLMs.

        "Manual mode" lets a human play the role of the LLM by reading
        prompts from / writing responses to a queue directory on disk.
        This is useful for debugging or for running with closed-source
        models that lack APIs. When ``config.llm.manual_mode`` is False
        (the common case), this method is a no-op.

        Side effects:
            * Wipes any pre-existing ``<output_dir>/manual_tasks_queue``
              directory so a fresh run does not pick up stale prompts.
            * Stores the queue path on ``config.llm._manual_queue_dir``
              and on every per-model config so worker processes know
              where to look.

        Args:
            None.

        Returns:
            None.

        Raises:
            OSError: If ``shutil.rmtree`` or ``mkdir`` fails on the
                queue directory.

        Called by:
            ``FHEEvolve.__init__``.

        Calls:
            ``shutil.rmtree``, ``Path.mkdir``.
        """
        # Fast exit when manual mode is disabled — the common production path.
        if not bool(getattr(self.config.llm, "manual_mode", False)):
            return
        # ``expanduser`` handles ``~`` in user-supplied output dirs;
        # ``resolve`` produces an absolute, symlink-collapsed path that
        # worker processes can use without further normalization.
        qdir = Path(self.output_dir).expanduser().resolve() / "manual_tasks_queue"
        # Wipe any leftovers from a previous run so we don't accidentally
        # consume stale "responses" attributed to old prompts.
        if qdir.exists():
            shutil.rmtree(qdir)
        qdir.mkdir(parents=True, exist_ok=True)
        # Stash the path on every config object that workers might read
        # from. The leading underscore signals "internal" — not intended
        # to be set by users in YAML.
        self.config.llm._manual_queue_dir = str(qdir)
        for model_cfg in self.config.llm.models:
            model_cfg._manual_queue_dir = str(qdir)
        for model_cfg in self.config.llm.evaluator_models:
            model_cfg._manual_queue_dir = str(qdir)
        logger.info(f"Manual mode enabled. Queue dir: {qdir}")

    def _load_initial_program(self) -> str:
        """Read the initial program file into memory.

        Args:
            None.

        Returns:
            The full file contents as a UTF-8 string. Caller stores the
            value on ``self.initial_program_code`` for later use during
            island seeding.

        Raises:
            FileNotFoundError: If ``self.initial_program_path`` does not
                exist on disk.
            UnicodeDecodeError: If the file is not valid UTF-8 text
                (veclang is text-only, so this should not happen in
                practice).

        Called by:
            ``FHEEvolve.__init__``.

        Calls:
            Builtin ``open``.
        """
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
        checkpoint_path: Optional[str] = None,
    ) -> Optional[Program]:
        """Run the evolution process end-to-end.

        This is the primary public entry point of the controller. It:
            1. Resolves how many iterations to run.
            2. Optionally restores from a checkpoint.
            3. Seeds island 0 with the initial program (and copies the
               seed to every other island) on a fresh run.
            4. Optionally injects pattern-memory templates as additional
               generation-0 individuals.
            5. Spawns the ``ProcessParallelController`` and installs
               SIGINT/SIGTERM handlers for graceful shutdown.
            6. Awaits the inner loop, then writes the best program and
               run-level summary to disk.

        Async semantics:
            ``run`` is an async coroutine because the evaluator is async
            (it offloads user-supplied evaluation functions to a thread
            executor with timeouts). Inside ``run`` the parallel
            controller has its *own* multi-process pool — async here is
            mostly used for the initial seeding awaits, not for the main
            loop concurrency.

        Args:
            iterations: Optional override for ``config.max_iterations``.
                When ``None``, the value from the config is used.
            checkpoint_path: Optional path to a previous checkpoint
                directory. If supplied and the path exists, the database
                state is restored and iteration counting resumes from
                ``last_iteration + 1``.

        Returns:
            The best ``Program`` found during the run, or ``None`` if no
            valid programs were produced (e.g. evaluator failed on every
            candidate). The best program is also written to
            ``<output_dir>/best/best_program<ext>``.

        Raises:
            FileNotFoundError: From ``_load_checkpoint`` if the path is
                set but invalid.
            Exception: Any uncaught error inside the parallel controller
                is propagated; the ``finally`` block still tears down
                workers and the tracer.

        Called by:
            * ``fhe_evolve/api.py::run_evolution`` (line 134) — wraps
              ``await controller.run(iterations=iterations)``.
            * ``fhe_evolve/cli.py::main_async`` (line 97) — same.
            * Numerous tests under ``tests/`` and ``tests/integration/``.

        Calls:
            ``Evaluator.evaluate_program``, ``ProgramDatabase.add`` /
            ``add_with_status``, ``_seed_initial_population_with_patterns``,
            ``ProcessParallelController.{start, run_evolution, stop}``,
            ``_run_evolution_with_checkpoints``, ``_save_best_program``,
            ``_save_evolution_summary``.
        """
        # Iteration budget: explicit argument wins over config default.
        max_iterations = iterations or self.config.max_iterations
        logger.info(
            "Run configuration | requested_iterations=%s resolved_iterations=%s workers=%s islands=%s checkpoint_interval=%s",
            iterations,
            max_iterations,
            self.config.evaluator.parallel_evaluations,
            self.config.database.num_islands,
            self.config.checkpoint_interval,
        )

        # ----- Checkpoint resume vs fresh start ------------------------
        start_iteration = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            # Resuming: hydrate the database from disk. ``last_iteration``
            # is the *highest* iteration recorded in the checkpoint; the
            # next iteration to produce is therefore ``+1``.
            self._load_checkpoint(checkpoint_path)
            start_iteration = self.database.last_iteration + 1
            logger.info(f"Resuming from checkpoint at iteration {start_iteration}")
        else:
            # Fresh DB: ``last_iteration`` is 0 (or whatever the empty
            # database initialises to). We do NOT add 1 here because the
            # initial-seeding block below will run at iteration 0.
            start_iteration = self.database.last_iteration

        # Decide whether to seed the initial program. We only seed when:
        #   (a) we're starting from scratch (``start_iteration == 0``),
        #   (b) the database is empty,
        #   (c) the initial code isn't somehow already present (defensive
        #       check against double-seeding).
        # All three must hold; the final ``not any(...)`` clause is
        # technically redundant under (b) but kept as an invariant guard.
        should_add_initial = (
            start_iteration == 0
            and len(self.database.programs) == 0
            and not any(p.code == self.initial_program_code for p in self.database.programs.values())
        )

        if should_add_initial:
            logger.info("Adding initial expression to database")
            initial_program_id = str(uuid.uuid4())

            # Evaluate the seed program once so all islands share the
            # same baseline metrics. This call can be expensive (it runs
            # the user's evaluator with full HE simulation) but it
            # happens exactly once per run.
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

            # Build the canonical seed Program and add it to island 0.
            # ``database.add`` (without ``add_with_status``) routes via
            # the default island-selection logic, which places the first
            # program on island 0.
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
            #
            # We start at island_idx=1 because island 0 already received
            # the initial program above. ``dict(initial_metrics)`` creates
            # a shallow copy so subsequent in-place metric mutations on
            # one island's record don't bleed across islands.
            for island_idx in range(1, self.config.database.num_islands):
                seed_id = str(uuid.uuid4())
                seed_program = Program(
                    id=seed_id,
                    code=self.initial_program_code,
                    language=self.config.language,
                    metrics=dict(initial_metrics),  # copy
                    iteration_found=start_iteration,
                )
                # ``add_with_status`` lets us pin the target island
                # explicitly, bypassing the database's default routing.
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
        else:
            logger.info(
                f"Skipping initial expression (resuming from iteration {start_iteration} "
                f"with {len(self.database.programs)} existing programs)"
            )

        # ----- Inner-loop driver block ---------------------------------
        # Wrapped in try/finally so workers are always torn down — even
        # on KeyboardInterrupt, exception, or normal completion.
        try:
            # Build the parallel controller now that the database is
            # populated with seeds. The controller will spawn worker
            # processes that re-load the evaluator file and import the
            # LLM clients in their own interpreters.
            self.parallel_controller = ProcessParallelController(
                self.config,
                self.evaluation_file,
                self.database,
                self.evolution_tracer,
                file_suffix=self.config.file_suffix,
            )

            # Two-stage signal handler:
            #   * First Ctrl-C -> request graceful shutdown (drain pending
            #     evaluations, save final checkpoint).
            #   * Second Ctrl-C -> hard exit. Re-installing the SIGINT
            #     handler from inside the first handler makes the second
            #     press a "force quit" button, which is invaluable when
            #     an external evaluator is wedged.
            def signal_handler(signum, frame):
                logger.info(f"Received signal {signum}, initiating graceful shutdown...")
                self.parallel_controller.request_shutdown()
                def force_exit_handler(signum, frame):
                    logger.info("Force exit requested - terminating immediately")
                    import sys
                    sys.exit(0)
                signal.signal(signal.SIGINT, force_exit_handler)

            # Install handlers for both interactive (SIGINT) and orchestrator
            # (SIGTERM, e.g. from systemd / Kubernetes) shutdown signals.
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)

            self.parallel_controller.start()

            # When we just seeded iteration 0, the actual *evolution*
            # (i.e. mutation iterations) begins at 1. Without this offset
            # the first iteration would re-run on the seed and waste an
            # iteration slot.
            evolution_start = start_iteration
            evolution_iterations = max_iterations
            if should_add_initial and start_iteration == 0:
                evolution_start = 1

            # Hand off to the checkpoint-aware loop wrapper. This is where
            # the actual generations happen.
            await self._run_evolution_with_checkpoints(
                evolution_start, evolution_iterations
            )

        finally:
            # Tear down workers and tracer regardless of how we exited.
            # ``stop()`` is idempotent in the parallel controller, so
            # this is safe even after a normal completion.
            if self.parallel_controller:
                self.parallel_controller.stop()
                self.parallel_controller = None
            if self.evolution_tracer:
                self.evolution_tracer.close()
                logger.info("Evolution tracer closed")

        # ----- Best-program selection ----------------------------------
        # Two retrieval paths because ``best_program_id`` is updated
        # eagerly during evolution but ``get_best_program`` recomputes
        # from scratch — we prefer the cached id but fall back to a full
        # scan if the cache is stale (can happen on early-stopping).
        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)

        if best_program is None:
            best_program = self.database.get_best_program()

        if best_program:
            # Distinguish completion vs early-stopping in the log line so
            # downstream graphs / dashboards can colour the runs.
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
            # Persist the best program both as a code file and a JSON
            # info blob, plus a separate run-level summary for plotting.
            self._save_best_program(best_program)
            self._save_evolution_summary(best_program)
            return best_program
        else:
            # All evaluations failed — nothing to report. The summary
            # writer is *not* invoked here; callers should treat ``None``
            # as a degenerate run.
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

        Algorithm:
            1. Resolve memory config; bail if disabled.
            2. Lazy-import the pattern-memory module so deployments
               without it still work.
            3. Load the pattern KB from disk; bail on empty or load
               failure.
            4. Score the initial program against every pattern via
               keyword + regex weighted match; keep the top-k that pass
               threshold.
            5. For each match, validate the optimal-structure template,
               evaluate it through the normal evaluator, and add it as a
               new generation-0 program on island 0 with provenance
               metadata.

        Args:
            iteration: The current iteration number (0 on a fresh run).
                Stored on the seeded program as ``iteration_found`` so
                later analyses can identify it as a generation-0 plant.

        Returns:
            None. Side-effect-only: programs are added to ``self.database``.

        Raises:
            Nothing — every error path is caught and converted to a
            warning log; failed templates are silently dropped to avoid
            killing the whole run.

        Called by:
            ``FHEEvolve.run`` (only when seeding initial population on a
            fresh start).

        Calls:
            ``PatternKB``, ``PatternMatcher.match``,
            ``default_validate_expression``,
            ``Evaluator.evaluate_program``,
            ``ProgramDatabase.add_with_status``.
        """
        # Memory subsystem is opt-in; both the master flag and the
        # seeding sub-flag must be true. ``getattr`` with default ``None``
        # tolerates older configs that lack the section entirely.
        mem_cfg = getattr(self.config, "memory", None)
        if not mem_cfg or not mem_cfg.enabled or not mem_cfg.seed_initial_population:
            return

        # Lazy-import: keeps the import graph small for deployments that
        # don't compile the pattern-memory subpackage.
        try:
            from fhe_evolve.memory import PatternKB, PatternMatcher
        except Exception as exc:
            logger.warning(
                "Pattern-memory module unavailable — skipping seeding: %s", exc
            )
            return

        # Load the pattern knowledge-base. The KB is a JSON-on-disk file
        # of mined patterns from prior runs; it may be missing in
        # cold-start setups.
        try:
            kb = PatternKB(Path(mem_cfg.kb_path))
        except Exception as exc:
            logger.warning(
                "Pattern KB load failed at seeding | path=%s err=%s",
                mem_cfg.kb_path, exc,
            )
            return

        if kb.is_empty():
            # Empty KB is the common case on a brand new project — log
            # at INFO so users know seeding *was* attempted.
            logger.info("Pattern-memory seeding skipped (KB empty)")
            return

        # Build the matcher with config-driven weights for keyword vs
        # regex matching, and config-driven top-k / threshold cutoffs.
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

        # Log the matched patterns with their scores so users can debug
        # surprising seeds.
        logger.info(
            "Pattern-memory seeding | matches=%s",
            ", ".join(f"{m.pattern.pattern_name}({m.score:.2f})" for m in matches),
        )

        # Default validator is fine for the seeding path — we want to
        # filter out anything that won't even parse, regardless of what
        # the run-level pluggable validator says.
        from fhe_evolve.expression_validator import default_validate_expression

        seeded = 0
        for match in matches:
            template = match.pattern.optimal_structure_template.strip()
            if not template:
                # Skip patterns that don't ship a concrete template.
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

            # Cheap syntax validation before paying for full evaluation.
            valid, err = default_validate_expression(template)
            if not valid:
                logger.info(
                    "Pattern template failed validation | pattern=%s err=%s",
                    match.pattern.pattern_name, err,
                )
                continue

            pattern_id = str(uuid.uuid4())
            try:
                # Evaluate through the same path as any other program so
                # metrics are directly comparable to non-seeded ones.
                metrics = await self.evaluator.evaluate_program(template, pattern_id)
            except Exception as exc:
                # Evaluator should normally trap its own exceptions, but
                # we belt-and-brace here because seeding failure must
                # never fail the whole run.
                logger.warning(
                    "Pattern template evaluation threw | pattern=%s err=%s",
                    match.pattern.pattern_name, exc,
                )
                continue

            # Construct the Program with provenance metadata so later
            # analyses can attribute success back to specific patterns.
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
            # Pin to island 0 — seed-quality programs go to the "main"
            # island where the bulk of evolution happens.
            self.database.add_with_status(
                prog, iteration=iteration, target_island=0
            )
            seeded += 1

        logger.info("Pattern-memory seeding complete | seeded=%d", seeded)

    def _save_checkpoint(self, iteration: int) -> None:
        """Persist the full database + adaptive state at a given iteration.

        Layout produced under ``<output_dir>/checkpoints/checkpoint_<iter>/``:
            * Database files written by ``ProgramDatabase.save``
              (typically ``programs.json``, ``islands.json``, ``archive.json``).
            * ``adaptive_state.json`` — adaptive-controller knobs so the
              meta-loop's exploration/exploitation balance survives resume.
            * ``best_program<ext>`` — the current best program's code, in
              the run's file extension.
            * ``best_program_info.json`` — metadata for the current best.

        Args:
            iteration: The iteration number to embed in the checkpoint
                directory name and the metadata blob.

        Returns:
            None.

        Raises:
            OSError: On filesystem failures (out of space, permissions).
            json.JSONEncodeError: Should not occur in practice — we feed
                only basic types — but propagated if it does.

        Called by:
            ``_run_evolution_with_checkpoints`` (passed as
            ``checkpoint_callback`` to the parallel controller, which
            invokes it every ``config.checkpoint_interval`` iterations
            and once at the end).

        Calls:
            ``ProgramDatabase.save``,
            ``AdaptiveController.to_dict``,
            ``ProgramDatabase.get`` / ``get_best_program``.
        """
        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # One subdirectory per checkpoint so users can inspect the run's
        # history rather than only the latest snapshot.
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}")
        os.makedirs(checkpoint_path, exist_ok=True)

        # Database does the heavy lifting — programs, islands, archive,
        # MOQD score, etc. ``last_iteration`` is recorded inside.
        self.database.save(checkpoint_path, iteration)

        # Save adaptive controller state if active
        # The adaptive controller tracks recent improvement history and
        # regulates LLM temperature / migration rate; saving it makes
        # resume bit-identical to a continuous run.
        if hasattr(self, "parallel_controller") and self.parallel_controller.adaptive_controller:
            import json
            adaptive_path = os.path.join(checkpoint_path, "adaptive_state.json")
            with open(adaptive_path, "w") as f:
                json.dump(self.parallel_controller.adaptive_controller.to_dict(), f, indent=2)

        # Same two-step best-program lookup as in ``run()`` — prefer the
        # cached id, fall back to a full scan.
        best_program = None
        if self.database.best_program_id:
            best_program = self.database.get(self.database.best_program_id)
        else:
            best_program = self.database.get_best_program()

        if best_program:
            # Code on disk plus a sidecar JSON makes checkpoints
            # human-inspectable without needing the full database.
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
        """Restore database (and adaptive state) from a checkpoint dir.

        Note: the parallel controller is created *after* this method
        runs in ``run()``, so the ``parallel_controller`` adaptive-restore
        branch below is normally a no-op on first resume. The parallel
        controller has its own restore path that runs once it's built.
        We keep this branch as a defensive safety net for callers that
        construct the parallel controller before calling resume.

        Args:
            checkpoint_path: Directory previously written by
                ``_save_checkpoint``.

        Returns:
            None.

        Raises:
            FileNotFoundError: If ``checkpoint_path`` does not exist.

        Called by:
            ``FHEEvolve.run`` (only when a non-empty ``checkpoint_path``
            argument is provided).

        Calls:
            ``ProgramDatabase.load``,
            ``AdaptiveController.load_dict``.
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint directory {checkpoint_path} not found")
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        self.database.load(checkpoint_path)

        # Restore adaptive controller state if available.
        # Defensive guard: parallel_controller may be None at this point
        # in the typical run() ordering — only restore if it actually
        # exists.
        adaptive_state_path = os.path.join(checkpoint_path, "adaptive_state.json")
        if os.path.exists(adaptive_state_path) and hasattr(self, "parallel_controller") and self.parallel_controller.adaptive_controller:
            import json
            with open(adaptive_state_path, "r") as f:
                adaptive_data = json.load(f)
            self.parallel_controller.adaptive_controller.load_dict(adaptive_data)
            logger.info("Restored adaptive controller state from checkpoint")

        logger.info(f"Checkpoint loaded (iteration {self.database.last_iteration})")

    async def _run_evolution_with_checkpoints(
        self, start_iteration: int, max_iterations: int
    ) -> None:
        """Run the inner evolution loop and write a final checkpoint.

        This is a thin wrapper that:
            1. Logs island layout for visibility.
            2. Awaits ``ProcessParallelController.run_evolution`` with
               ``_save_checkpoint`` as the periodic callback.
            3. Writes one *final* checkpoint regardless of where the
               iteration counter happens to land — useful for early
               stopping which can terminate mid-interval.

        Args:
            start_iteration: First iteration index to produce. May be 0
                (fresh run, no seeding) or >= 1 (resume / post-seeding).
            max_iterations: Iteration budget; forwarded as-is to the
                parallel controller.

        Returns:
            None.

        Raises:
            Anything that escapes the parallel controller's
            ``run_evolution`` is propagated; the outer ``run()`` method's
            ``finally`` block will still tear down workers.

        Called by:
            ``FHEEvolve.run``.

        Calls:
            ``ProgramDatabase.log_island_status``,
            ``ProcessParallelController.run_evolution``,
            ``_save_checkpoint``.
        """
        logger.info(f"Using island-based evolution with {self.config.database.num_islands} islands")
        self.database.log_island_status()

        # Run the inner loop — workers select parents, prompt the LLM,
        # evaluate children, and admit them to the database. The
        # ``checkpoint_callback`` lets the inner loop call back into the
        # controller for periodic snapshots.
        await self.parallel_controller.run_evolution(
            start_iteration, max_iterations, checkpoint_callback=self._save_checkpoint
        )

        # Two distinct exit reasons besides "ran to completion":
        #   * external shutdown (signal handler set the event) — do NOT
        #     save another checkpoint, the loop already did its best.
        #   * early-stopping — fall through and save one more snapshot
        #     so the user has a clean final artifact.
        if self.parallel_controller.shutdown_event.is_set():
            logger.info("Evolution stopped due to shutdown request")
            return
        elif self.parallel_controller.early_stopping_triggered:
            logger.info("Evolution stopped due to early stopping")

        # Always save a final checkpoint to capture the complete run state,
        # regardless of whether the iteration aligns with the checkpoint interval.
        # ``last_iteration`` falls back to ``start + max - 1`` when the
        # database hasn't recorded anything yet (e.g. all evals failed).
        final_iteration = self.database.last_iteration or (start_iteration + max_iterations - 1)
        if final_iteration > 0:
            self._save_checkpoint(final_iteration)

    def _save_best_program(self, program: Optional[Program] = None) -> None:
        """Write the best program (and its metadata sidecar) to disk.

        Output location: ``<output_dir>/best/best_program<ext>`` plus
        ``best_program_info.json`` next to it.

        Args:
            program: Optional ``Program`` to save. When ``None``, the
                method resolves the current best from the database using
                the same two-step lookup as ``run()`` /
                ``_save_checkpoint``.

        Returns:
            None. Logs a warning if no best program can be located.

        Raises:
            OSError: On filesystem failure.

        Called by:
            ``FHEEvolve.run`` after the inner loop completes.

        Calls:
            ``ProgramDatabase.get`` / ``get_best_program``.
        """
        # Argument-less path: caller delegated lookup to us. Use the
        # cached id first, fall back to a recompute. See ``run()`` for
        # rationale.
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

        # Code file: same extension as the input language. This file is
        # what users typically copy into production after a successful run.
        filename = f"best_program{self.file_extension}"
        code_path = os.path.join(best_dir, filename)
        with open(code_path, "w") as f:
            f.write(program.code)

        # Sidecar JSON with provenance: which iteration produced it,
        # which parent it descended from, what the metrics were, etc.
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
        """Save a run-level evolution summary JSON for downstream analysis and graph generation.

        The summary aggregates everything plotting/analytics tools need
        without forcing them to parse the full database. It includes:
            * Run config knobs (``max_iterations``, ``checkpoint_interval``).
            * Best program code + metrics.
            * Database stats (total programs, archive size, island sizes).
            * Adaptive-controller state (recent improvements, MOQD score).
            * Early-stopping flag.

        Args:
            best_program: The best program selected for this run. May be
                ``None`` if no valid program was found, in which case the
                ``best_*`` keys are simply omitted.

        Returns:
            None. Failures are logged at WARNING and otherwise swallowed —
            the summary is non-critical.

        Raises:
            Nothing — all writes are wrapped in a try/except.

        Called by:
            ``FHEEvolve.run`` after the best program is saved.

        Calls:
            ``json.dump``,
            ``AdaptiveController.to_dict``.
        """
        import json as _json

        # Top-level run knobs first so the JSON is self-describing.
        summary: dict = {
            "saved_at": time.time(),
            "max_iterations": self.config.max_iterations,
            "checkpoint_interval": self.config.checkpoint_interval,
        }

        if best_program:
            # Inline the code so the summary is fully standalone — useful
            # when the run dir is shipped to a colleague for analysis.
            summary["best_code"] = best_program.code
            summary["best_metrics"] = best_program.metrics
            summary["best_program_id"] = best_program.id
            summary["best_iteration"] = best_program.iteration_found
            summary["best_generation"] = best_program.generation

        # Database stats — coarse-grained but enough to diagnose
        # collapse (e.g. all programs on one island).
        summary["total_programs"] = len(self.database.programs)
        summary["archive_size"] = len(self.database.archive)
        summary["num_islands"] = len(self.database.islands)
        summary["island_sizes"] = [len(island) for island in self.database.islands]

        # Adaptive controller state. Pulling ``_recent_improvements``
        # directly is intentional even though it's underscore-prefixed —
        # we treat it as a stable internal contract for graph generation.
        pc = getattr(self, "parallel_controller", None)
        if pc and pc.adaptive_controller:
            ac = pc.adaptive_controller
            summary["adaptive_state"] = ac.to_dict()
            # Extract improvements timeline for convergence graphs
            summary["improvements"] = ac._recent_improvements
            summary["num_improvements"] = len(ac._recent_improvements)
            # Multi-Objective Quality-Diversity score: a single scalar
            # capturing both fitness and coverage of the archive.
            summary["moqd_score"] = self.database.moqd_score

        # Early stopping info
        if pc and hasattr(pc, "early_stopping_triggered"):
            summary["early_stopping_triggered"] = pc.early_stopping_triggered

        summary_path = os.path.join(self.output_dir, "evolution_summary.json")
        try:
            # ``default=str`` rescues exotic types (numpy scalars, paths)
            # by stringifying them. Better than dropping the summary.
            with open(summary_path, "w") as f:
                _json.dump(summary, f, indent=2, default=str)
            logger.info(f"Saved evolution summary to {summary_path}")
        except Exception as e:
            # Summary is best-effort — never fail the run because of it.
            logger.warning(f"Failed to save evolution summary: {e}")
