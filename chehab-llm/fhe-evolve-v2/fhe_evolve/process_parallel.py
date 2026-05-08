"""
Process-based parallel controller for true parallelism.

This module implements the OS-process-level parallel evolution driver that
sits beneath :mod:`fhe_evolve.controller`. It is the workhorse that turns
"run N evolution iterations" into "spawn a pool of K worker processes,
keep them fed with parent-program snapshots, gather child programs,
update the central database, and propagate adaptive feedback".

How it fits into the overall algorithm
--------------------------------------
The high-level :class:`fhe_evolve.controller.Controller` owns the
single-truth :class:`ProgramDatabase`, the evolution tracer, and the
adaptive bookkeeping that lives strictly in the main process. When the
controller wants to actually generate offspring, it instantiates
:class:`ProcessParallelController`, calls :meth:`start` to spin up a
:class:`concurrent.futures.ProcessPoolExecutor`, then awaits
:meth:`run_evolution` which scatters per-iteration tasks to workers and
gathers :class:`SerializableResult` objects as they complete.

Each worker process is a Python interpreter pre-initialised by
:func:`_worker_init` with a *deserialised copy* of the user
:class:`Config` plus a path to the evaluation harness file. Workers do
NOT share memory with the main process — every parent program, every
inspiration program, every artifact must travel via pickle through the
process pool's input queue, and every child program / LLM trace travels
back via the output queue (transparently wrapped by
:class:`concurrent.futures.Future`).

What this module owns
---------------------
* The pickle-safe :class:`SerializableResult` payload format used for
  worker→main communication. Any field added here MUST be picklable —
  no lambdas, no thread/process locks, no live LLM client objects.
* The worker-side global state (``_worker_config``, ``_worker_evaluator``,
  ``_worker_llm_ensemble``, ``_worker_prompt_sampler``) — one set per
  worker process, lazily initialised via
  :func:`_lazy_init_worker_components` to amortise the cost of building
  ML/LLM clients across many iterations on the same worker.
* The :class:`ProcessParallelController` that:
    - Serialises :class:`Config` for pickling (workers can't receive a
      live ``Config`` because of nested dataclasses with non-picklable
      members, so we round-trip via ``asdict`` / kwargs).
    - Builds a :meth:`_create_database_snapshot` for every iteration —
      a frozen view of the database that the worker can mutate without
      affecting the main process.
    - Drives the adaptive controller, stagnation diagnosis engine,
      breakthrough-guidance LLM, and reflection engine — all of which
      live in the MAIN process and feed per-iteration parameters into
      the snapshot's ``adaptive_params``.
    - Resolves migration, island spawning, checkpointing, early
      stopping, and graceful shutdown.

Concurrency model (one-paragraph summary)
-----------------------------------------
*One main process* runs the asyncio event loop in :meth:`run_evolution`
plus all database / adaptive-controller mutations (single-threaded with
respect to the database — no locks needed). *N worker processes*
(``config.evaluator.parallel_evaluations``) each carry their own LLM
client, evaluator, and prompt sampler; they receive
``(iteration, db_snapshot, parent_id, inspiration_ids)`` via the
ProcessPoolExecutor's input pipe, run :func:`_run_iteration_worker`
(which itself uses ``asyncio.run`` *inside* the worker for LLM/eval
async calls), and return a :class:`SerializableResult`. There are no
shared queues between workers — all coordination flows through the
main process. The only shared synchronization primitive is the
``mp.Event`` shutdown flag set on Ctrl-C.

IPC patterns
------------
* ``ProcessPoolExecutor`` input: pickled ``(fn, args, kwargs)`` tuple
  via internal ``multiprocessing.Queue`` — each call to
  :meth:`_submit_iteration` produces one such message.
* ``ProcessPoolExecutor`` output: pickled :class:`SerializableResult` via
  the same machinery; surfaced as a :class:`Future` in the main process.
* ``mp.Event`` (``self.shutdown_event``): single bit shared between
  main and the executor's helper threads; set by
  :meth:`request_shutdown` to stop the dispatch loop.
* Worker globals (``_worker_*``): live ONLY inside each worker
  process's address space; not shared with main or with sibling workers.

Pickling quirks (call-outs)
---------------------------
* A live :class:`Config` cannot be pickled directly because some
  nested objects carry references to LLM clients / templates with
  module-local closures. We always go through
  :meth:`ProcessParallelController._serialize_config` →
  :func:`_worker_init`'s reconstruction path.
* :class:`Program` is pickled via ``to_dict`` / ``Program(**dict)`` to
  keep schema explicit and tolerate field additions across versions.
* The reflection engine, stagnation engine, evolution tracer, and
  adaptive controller are *deliberately* not shipped to workers — they
  all live in main, and any per-iteration data they need to influence
  the worker is pre-rendered into plain strings on the
  ``adaptive_params`` dict (e.g. ``guidance_text``).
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
from fhe_evolve.utils.metrics_utils import pareto_crowding_sort
from fhe_evolve.utils.moqd import relative_moqd_delta

logger = logging.getLogger(__name__)


@dataclass
class SerializableResult:
    """Result that can be pickled and sent between processes.

    This is the single payload that travels back from a worker process to
    the main process at the end of each evolution iteration. Every field
    must be safely picklable — no live LLM clients, sockets, file
    handles, or non-trivial closures. Heavy objects (the child
    :class:`Program`, the artifacts dict, the prompt) are stored as
    plain dicts/strings so they round-trip cleanly.

    Lifecycle:
        Constructed inside :func:`_run_iteration_worker` (worker
        process) at every exit path — both success and error. The
        worker now returns a *list* of these (one per generated
        candidate; ``n_candidates`` is alpha-driven and defaults to 1)
        ferried via the
        :class:`concurrent.futures.ProcessPoolExecutor` output queue,
        unpickled in main, and consumed by
        :meth:`ProcessParallelController.run_evolution` which iterates
        the list and processes each child independently.

    Attributes:
        child_program_dict: ``Program.to_dict()`` of the freshly
            mutated/evaluated child. ``None`` when the iteration failed
            before evaluation; main reconstructs via ``Program(**dict)``.
        parent_id: ID of the program that was selected as the primary
            parent for this iteration (i.e. the one being mutated).
        crossover_partner_id: ID of the secondary parent when the
            mutation mode was crossover; ``None`` for single-parent
            mutations and break-basin.
        iteration_time: Wall-clock seconds spent inside the worker for
            the entire iteration (prompt build + LLM + parse + evaluate
            + bookkeeping). Captured as ``time.time() - worker_start``.
        prompt: ``{"system": ..., "user": ...}`` dict actually sent to
            the LLM. Logged into the database for traceability.
        llm_response: Raw text the LLM produced (pre-parsing).
        artifacts: Per-program execution artifacts (compile output,
            warnings, IR snippets, etc.) collected by the evaluator.
        iteration: Logical iteration counter passed in by main; echoed
            back so the dispatcher can correlate the result.
        error: Human-readable error string when the iteration failed.
            ``None`` on success. Inspecting this is how main decides
            whether to call ``database.add_with_status``.
        target_island: Island index the main process originally
            assigned this iteration to. The child is placed here
            regardless of which island the parent came from.
        parent_island: Island the parent program lives on (may differ
            from ``target_island`` due to fallback sampling).
        worker_pid: ``os.getpid()`` of the worker — used by main for
            logging which process produced the result.
        worker_name: ``mp.current_process().name`` of the worker.
        inspiration_count: How many inspiration programs were embedded
            into the prompt.
        llm_seed: Optional reproducibility seed (currently always
            ``None`` — left in the schema for future use).
        prompt_chars: ``len(system) + len(user)`` of the rendered
            prompt; tracked to monitor token-budget pressure.
        response_chars: Length of ``llm_response`` for the same reason.
        llm_generation_time: Seconds spent inside ``LLMEnsemble.generate``
            (sum of all retries).
        evaluation_time: Seconds spent inside ``Evaluator.evaluate_program``.
        mutation_type: One of ``"full_rewrite"``, ``"crossover"``, or
            ``"break_basin"`` — selected by the adaptive controller in
            main and confirmed by the worker's prompt-build branch.
        retries_used: Number of times the worker retried generation
            after a parse failure or tool-disabled fallback.
        model_used: Name of the LLM model the ensemble actually
            dispatched to (set from ``last_model_used`` after
            generation; useful when an ensemble has multiple models
            with different costs / quality).
    """

    child_program_dict: Optional[Dict[str, Any]] = None
    parent_id: Optional[str] = None
    crossover_partner_id: Optional[str] = None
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
    # Mode dispatch metadata used by the result handler to pass through
    # to ``AdaptiveController.update_state``. ``mode_name`` is one of
    # ``exploit`` / ``crossover_exploit`` / ``explore`` /
    # ``crossover_explore`` / ``break_basin`` (the last is set by the
    # break-basin path, not ``select_mode``). ``crossover_donor_island``
    # is set only for ``crossover_explore`` and identifies the island
    # that contributed P2; it gates the donor-accounting branch in
    # ``update_state``.
    mode_name: Optional[str] = None
    crossover_donor_island: Optional[int] = None


def _worker_init(config_dict: dict, evaluation_file: str, parent_env: dict = None) -> None:
    """Initialize worker process with necessary components.

    Runs ONCE per worker process — invoked by
    :class:`concurrent.futures.ProcessPoolExecutor` as the
    ``initializer`` callback right after the worker is spawned but
    before it processes its first task. After this returns the
    worker's module-level globals (``_worker_config``, etc.) are
    populated and subsequent tasks can read them with no setup cost.

    The function performs three responsibilities:

    1. Re-hydrate the user :class:`Config` from the dict that was
       pickled in main. We can't ship the live ``Config`` directly
       because nested dataclasses with complex contents (LLM clients,
       template managers) don't survive pickling.
    2. Inherit the parent's process environment so things like API
       keys, ``REFERENCE_EXPRESSION_PATH``, and ``CUDA_VISIBLE_DEVICES``
       are visible inside the worker.
    3. Re-establish console logging (the spawn start method on Windows
       does NOT inherit logging handlers, so without this child workers
       would silently drop their structured logs).

    Note (concurrency): runs in WORKER PROCESS. Touches only that
    worker's globals — there is no cross-worker shared state.

    Args:
        config_dict: Output of
            :meth:`ProcessParallelController._serialize_config`. Plain
            nested dict ready for ``**kwargs``-style reconstruction.
        evaluation_file: Path to the evaluation harness used by the
            worker's :class:`Evaluator`.
        parent_env: Snapshot of ``os.environ`` from the main process
            taken at executor-creation time. Pre-existing worker
            environment variables are overwritten by these values.

    Returns:
        None. Side effects only (worker globals + logging config).

    Raises:
        TypeError, KeyError: if the serialized config is missing
            required fields (would surface as a worker-init failure
            and propagate to ``executor.submit``'s next call).

    Called by:
        ``ProcessPoolExecutor`` machinery — see
        :meth:`ProcessParallelController.start` which passes this in
        via the ``initializer`` kwarg.

    Calls:
        :class:`fhe_evolve.config.Config` (and nested dataclass
        constructors), :func:`ensure_console_logging`. Does NOT call
        :func:`_lazy_init_worker_components` — heavy objects are
        deferred to first task to keep worker spawn fast.
    """
    import os

    # Set environment from parent process — propagates API keys and
    # path overrides set in main's environment. Performed BEFORE
    # importing any LLM client modules so client constructors that
    # read env vars at import time see the inherited values.
    if parent_env:
        os.environ.update(parent_env)

    # Module-level worker globals — these are per-process singletons.
    # Each worker has exactly one set; sibling workers each have their
    # own. Main process never touches these.
    global _worker_config
    global _worker_evaluation_file
    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    # Store config for later use
    # Reconstruct Config object from nested dictionaries.
    # The dict-to-dataclass dance below is what makes this whole
    # module work across the pickle boundary — a live Config has
    # references to template managers and clients that would either
    # fail to pickle or, worse, get pickled into a stale state.
    from fhe_evolve.config import (
        Config,
        DatabaseConfig,
        EvaluatorConfig,
        LLMConfig,
        LLMModelConfig,
        PromptConfig,
    )

    # Reconstruct model objects — the inner LLMModelConfig dataclasses
    # are flat enough to round-trip via plain ``**kwargs``.
    models = [LLMModelConfig(**m) for m in config_dict["llm"]["models"]]
    evaluator_models = [LLMModelConfig(**m) for m in config_dict["llm"]["evaluator_models"]]

    # Create LLM config with models — overwrite the dict-of-dicts that
    # came in with the live LLMModelConfig instances we just built.
    llm_dict = config_dict["llm"].copy()
    llm_dict["models"] = models
    llm_dict["evaluator_models"] = evaluator_models

    # Reconstruct tools config — nested two-level dataclass
    # (LLMToolsConfig contains LLMRandomSemanticsToolConfig). We pop
    # the inner dict, build it explicitly, then pass it as a kwarg to
    # the outer constructor. Empty/missing ``tools`` falls back to the
    # default-constructed tools config so legacy configs keep working.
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

    # Filter out nested dataclass configs that are handled separately.
    # We exclude the keys we've already turned into typed configs above,
    # plus ``evolution_trace`` which is a main-process-only concern (the
    # tracer writes from main; workers never trace directly).
    extra_kwargs = {
        k: v
        for k, v in config_dict.items()
        if k not in ["llm", "prompt", "database", "evaluator", "adaptive", "evolution_trace"]
    }
    # Reconstruct adaptive config if present. Workers don't run
    # adaptive logic themselves (that lives in main) but the config
    # object needs to be present so Config(...) doesn't KeyError.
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
    # On the ``spawn`` start method (the default on Windows and for
    # ``max_tasks_per_child``-using pools) the worker is a fresh
    # interpreter that does NOT inherit ``logging`` handlers from main.
    ensure_console_logging(_worker_config.log_level)

    # These will be lazily initialized on first use — the heavy
    # objects (LLM client connections, evaluator subprocess pool,
    # template manager) take noticeable time to construct, so we
    # defer them so worker startup is cheap and only the workers that
    # actually pick up tasks pay the cost.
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
    """Lazily initialize expensive components on first use.

    Constructs the worker's :class:`LLMEnsemble`, :class:`PromptSampler`
    and :class:`Evaluator` the first time the worker actually runs an
    iteration. Subsequent iterations on the same worker reuse the
    already-built singletons, which is the whole reason
    ``ProcessPoolExecutor`` recycles processes.

    Note (concurrency): runs in WORKER PROCESS, on the worker's main
    thread (``ProcessPoolExecutor`` workers are single-threaded). No
    locking needed — there's only one path that writes these globals
    and only one task runs in the worker at a time.

    Returns:
        None. Mutates ``_worker_evaluator``, ``_worker_llm_ensemble``,
        and ``_worker_prompt_sampler`` if they are still ``None``.

    Called by:
        :func:`_run_iteration_worker` at the top of every iteration.

    Calls:
        :class:`LLMEnsemble`, :class:`PromptSampler`,
        :class:`Evaluator` constructors.
    """
    import os

    global _worker_evaluator
    global _worker_llm_ensemble
    global _worker_prompt_sampler

    # Each branch is independently guarded so partial-init from a
    # crashing previous task doesn't leave a half-built component.
    if _worker_llm_ensemble is None:
        from fhe_evolve.llm.ensemble import LLMEnsemble

        logger.info(
            "Worker component init | worker=%s pid=%d component=llm_ensemble models=%d",
            mp.current_process().name,
            os.getpid(),
            len(_worker_config.llm.models),
        )
        # Mutation LLM ensemble — drives child-program generation.
        # Uses the user's primary model list (cheap+fast for most
        # iterations, possibly with a stronger fallback).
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

        # Create evaluator-specific components.
        # The evaluator gets its OWN LLMEnsemble (typically a stronger /
        # judge-style model) and its OWN PromptSampler initialised with
        # the evaluator system message. This separation lets us mix a
        logger.info(
            "Worker component init | worker=%s pid=%d component=evaluator timeout=%ss retries=%s",
            mp.current_process().name,
            os.getpid(),
            _worker_config.evaluator.timeout,
            _worker_config.evaluator.max_retries,
        )
        # The evaluator is sandboxed: it runs the user's Python harness
        # in-process and never touches the main DB or LLM ensemble. All
        # program lookups inside the worker happen against the snapshot
        # dict that arrives with the task payload.
        _worker_evaluator = Evaluator(
            _worker_config.evaluator,
            _worker_evaluation_file,
            suffix=getattr(_worker_config, "file_suffix", ".py"),
        )


def _failed_slot_budget_for_mode(prompt_config: Any, mode: Optional[str]) -> int:
    """Return the per-mode failed-children collection budget.

    Mirrors :meth:`PromptSampler._slot_counts_for_mode` but lives at the
    worker layer so we don't pull the entire renderer into the collection
    path. Falls back to 3 (the legacy hard-coded limit) when the mode is
    unknown or the slot table is missing — keeps existing behaviour for
    callers that haven't opted into mode-aware slots.

    Note (concurrency): runs in WORKER PROCESS, called by
    :func:`_run_iteration_worker` while building the prompt. Pure
    function — no side effects.

    Args:
        prompt_config: A :class:`PromptConfig` (or any object exposing
            ``mode_slot_counts``). Read-only.
        mode: Mode-name string like ``"exploit"`` /
            ``"crossover_explore"`` / ``None``.

    Returns:
        int: The maximum number of failed-children entries that should
        be collected for this mode's prompt section. Always >= 0.

    Called by:
        :func:`_run_iteration_worker`.

    Calls:
        Nothing — plain attribute / dict access.
    """
    table = getattr(prompt_config, "mode_slot_counts", None) or {}
    slots = table.get(mode) if mode else None
    if not isinstance(slots, dict):
        return 3
    failed = slots.get("failed")
    if not isinstance(failed, int) or failed < 0:
        return 3
    return failed


def _collect_recent_failed_children(
    programs: Dict[str, "Program"],
    parent_id: str,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Return up to ``limit`` most recent failed mutations of *parent_id*
    from the worker's reconstructed ``programs`` dict.

    Mirrors :meth:`ProgramDatabase.get_recent_failed_children` for use
    inside worker processes that only see the snapshot, not the live
    database. A failed child carries ``correctness != 1.0`` and an
    ``error`` field in its metrics. Output is a list of dicts with
    ``code`` / ``metrics`` so the sampler can render them without further
    program-object plumbing.

    Note (concurrency): runs in WORKER PROCESS. Pure function over the
    snapshot — does not mutate ``programs``. Safe to call from any
    iteration without locking.

    Args:
        programs: Mapping from program-id to :class:`Program`,
            reconstructed from ``db_snapshot["programs"]`` in the
            worker.
        parent_id: The parent whose failed children we want.
        limit: Maximum number of entries to return; values <= 0 yield
            an empty list.

    Returns:
        List of ``{"code": str, "metrics": dict}`` dicts in
        most-recent-first order (sorted by ``iteration_found``
        descending, then ``id`` for deterministic tie-breaking).

    Called by:
        :func:`_run_iteration_worker` when building the prompt's
        "previous failures of this parent" slot.

    Calls:
        Nothing besides attribute access and ``sort``.
    """
    if not programs or not parent_id or limit <= 0:
        return []
    candidates: List["Program"] = []
    # Walk the snapshot once. We're looking for programs whose
    # ``parent_id`` field points at the parent we're about to mutate
    # AND that did not pass correctness — those are the "failed
    # mutations" the LLM should see so it doesn't repeat them.
    for prog in programs.values():
        if getattr(prog, "parent_id", None) != parent_id:
            continue
        metrics = prog.metrics or {}
        # A program counts as "failed" if it errored OR its correctness
        # is not 1.0. The early-exit ``continue`` here is the negation:
        # no error AND correctness is exactly 1.0 ⇒ it's a successful
        # child, skip it.
        if "error" not in metrics and metrics.get("correctness") == 1.0:
            continue
        candidates.append(prog)
    # Sort by iteration descending (most-recent first); secondary key
    # ``p.id`` makes the order deterministic when iteration ties (ids
    # are random UUIDs, so "deterministic" here just means
    # "stable across pickling rounds").
    candidates.sort(key=lambda p: (-(p.iteration_found or 0), p.id))
    return [
        {"code": p.code, "metrics": dict(p.metrics or {})}
        for p in candidates[:limit]
    ]


def _run_iteration_worker(
    iteration: int, db_snapshot: Dict[str, Any], parent_id: str, inspiration_ids: List[str]
) -> List[SerializableResult]:
    """Run a single iteration in a worker process.

    This is the worker-side entry point that
    :class:`ProcessPoolExecutor` invokes once per submitted task. It
    is the heart of the parallel pipeline:

    1. Lazily constructs the worker's evaluator / LLM / sampler the
       first time it runs (via :func:`_lazy_init_worker_components`).
    2. Reconstructs all parent / inspiration programs from the
       snapshot dict (which crossed the pickle boundary).
    3. Builds the mutation prompt — branching on whether the main
       process flagged this as a break_basin, crossover, or vanilla
       full-rewrite mutation.
    4. Calls the LLM via ``asyncio.run`` (the LLM client is async but
       the worker function itself is synchronous — each call gets its
       own event loop).
    5. Parses the response, optionally retrying on parse failure.
    6. Evaluates the resulting child program with the worker's
       :class:`Evaluator` (which itself may run external compilers
       and FHE benchmarks).
    7. Packages the result into a :class:`SerializableResult` for the
       main process to consume.

    Supports adaptive features via db_snapshot keys:
    - "adaptive_params": dict with temperature_override, evaluation_feedback,
      meta_hints, is_crossover, crossover_parent_id, max_retries

    Note (concurrency): runs in WORKER PROCESS. Each call creates its
    own asyncio event loop via ``asyncio.run`` — there is no
    long-lived loop in the worker. The function is single-threaded
    with respect to the worker's globals.

    Args:
        iteration: Logical iteration number (passed through to the
            result for correlation).
        db_snapshot: Pickled database snapshot produced by
            :meth:`ProcessParallelController._create_database_snapshot`,
            with ``sampling_island`` and ``adaptive_params`` injected
            by :meth:`ProcessParallelController._submit_iteration`.
            Read-only inside the worker.
        parent_id: ID of the program to mutate.
        inspiration_ids: IDs of additional programs to embed as
            "inspirations" in the prompt context.

    Returns:
        :class:`SerializableResult` — always returned, never raises.
        On any failure the ``error`` field is set and other fields
        carry partial telemetry so main can still log the failure.

    Raises:
        Never — the outer ``try / except Exception`` swallows
        everything and converts it to ``error=str(e)``. Letting an
        exception escape would hand the error to
        ``Future.exception()`` instead, which the main loop is set up
        to log but not gracefully handle.

    Called by:
        ``self.executor.submit(_run_iteration_worker, ...)`` inside
        :meth:`ProcessParallelController._submit_iteration`. (Top-level
        function so it is picklable as the executor target.)

    Calls:
        :func:`_lazy_init_worker_components`,
        :class:`PromptSampler` (build_*), ``LLMEnsemble.generate_with_context``
        via ``asyncio.run``, ``parse_full_expression``,
        :class:`Evaluator.evaluate_program` via ``asyncio.run``.
    """
    try:
        import os

        # Process-identity bookkeeping for telemetry. ``worker_start``
        # bounds the iteration's wall-clock time below.
        worker_pid = os.getpid()
        worker_name = mp.current_process().name
        worker_start = time.time()
        sampling_island = db_snapshot.get("sampling_island")

        # Adaptive parameters (injected by main process).
        # Every per-iteration knob the adaptive controller wants the
        # worker to honour rides on this dict — it is the ONLY way
        # main influences worker behaviour for this iteration. The
        # ``.get("...", default)`` pattern below tolerates older
        # snapshots / configs that did not populate every key.
        adaptive_params = db_snapshot.get("adaptive_params", {})
        is_crossover = adaptive_params.get("is_crossover", False)
        crossover_parent_id = adaptive_params.get("crossover_parent_id")
        temperature_override = adaptive_params.get("temperature_override")
        evaluation_feedback = adaptive_params.get("evaluation_feedback", "")
        meta_hints = adaptive_params.get("meta_hints", "")
        max_retries = adaptive_params.get("max_retries", 0)
        mode_name = adaptive_params.get("mode_name", "")
        # Donor island for crossover_explore. Captured here so it can be
        # round-tripped back to the controller via SerializableResult and
        # gate the donor-accounting branch in ``update_state``.
        crossover_donor_island = adaptive_params.get("crossover_donor_island")
        # ``guidance_text`` is the controller-side key; the prompt
        # template's slot is named ``guidance_section``. We bridge the
        # naming below at the ``build_*_prompt`` call site by passing
        # ``guidance_section=guidance_text``. Both the breakthrough
        # guidance and the skill-memory context block ride this slot.
        guidance_text = adaptive_params.get("guidance_text", "")
        # Phase 2: break_basin overrides the mutation-mode branch below.
        mutation_mode = adaptive_params.get("mutation_mode", "")
        break_basin_donor_id = adaptive_params.get("break_basin_donor_id")
        break_basin_diagnosis = adaptive_params.get("break_basin_diagnosis") or {}
        break_basin_threshold = adaptive_params.get("break_basin_stagnation_threshold", 30)

        # Lazy initialization — first iteration on this worker pays
        # the LLM-client / evaluator construction cost; later ones
        # see populated globals and short-circuit.
        _lazy_init_worker_components()

        # Adaptive temperature is passed per-call as a kwarg into
        # ``generate_with_context`` / ``generate_n_with_context`` rather
        # than mutated onto the shared model object. Mutating the model
        # in-place persisted across iterations: a later iteration with
        # ``temperature_override is None`` would silently inherit the
        # previous override. Per-call kwargs make temperature a
        # truly per-iteration, per-island knob.

        # Reconstruct programs from snapshot.
        # The snapshot ships ``Program.to_dict()`` blobs; reconstituting
        # actual Program instances here lets the rest of the worker
        # use ``parent.code`` / ``parent.metrics`` ergonomically. The
        # cost is one full deep-copy of every program in the database
        # per submitted iteration — see the ``max_artifact_bytes``
        # discussion in :meth:`_create_database_snapshot` for why
        # artifacts (but not code) are size-bounded.
        programs = {pid: Program(**prog_dict) for pid, prog_dict in db_snapshot["programs"].items()}

        parent = programs[parent_id]
        inspirations = [programs[pid] for pid in inspiration_ids if pid in programs]

        # Get parent artifacts if available — artifacts are size-bounded
        # by ``max_snapshot_artifacts`` so they may legitimately be
        # missing for older programs.
        parent_artifacts = db_snapshot["artifacts"].get(parent_id)

        # Get island-specific programs for context.
        # The snapshot stores islands as a list of program-id sets; we
        # filter against ``programs`` because a runaway race COULD
        # theoretically leave dangling ids (the snapshot is taken at
        # submit-time without a database lock, but main is
        # single-threaded so this is only a defensive guard).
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

        # Rank top programs via NSGA-II: non-dominated front first, ties
        # broken by descending crowding distance. Programs without an
        # objective vector fall to the back.
        island_programs = pareto_crowding_sort(
            island_programs, _worker_config.database.objectives
        )

        # Slice the ranked list into the two prompt slots:
        #   * ``programs_for_prompt`` includes both top-N AND
        #     diverse-N picks; embedded into the prompt's
        #     "top_programs" + "inspirations" sections.
        #   * ``best_programs_only`` is the strict top-N front; goes
        #     into "previous_programs" so the LLM sees the current
        #     best frontier.
        programs_for_prompt = island_programs[
            : _worker_config.prompt.num_top_programs + _worker_config.prompt.num_diverse_programs
        ]
        best_programs_only = island_programs[: _worker_config.prompt.num_top_programs]

        # Two regimes — exploit and explore — drive both prompt slot
        # counts and the mode_context_<regime>.txt template lookup. The
        # crossover mode names share their base regime's context.
        regime = "explore" if (mode_name or "").endswith("explore") else "exploit"

        # Pre-render the mode-specific context block. It surfaces the
        # parent's metrics in human-readable form so the regime-specific
        # advice template can refer to them. Optional — if no template
        # is registered for this regime we leave the block empty.
        mode_context_str = ""
        if mode_name:
            tmpl_name = f"mode_context_{regime}"
            tm = _worker_prompt_sampler.template_manager
            if tmpl_name in tm.templates:
                metrics_lines = []
                for k, v in parent.metrics.items():
                    # Format numerics with fixed precision; pass through
                    # everything else (strings, dicts) as-is. The double
                    # try/except guards against numpy / decimal types
                    # that look numeric to ``isinstance`` but reject
                    # ``%.4f`` formatting.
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

        # Three-way prompt-build branch. Break-basin always wins when
        # main has marked the iteration as such — that branch hides
        # the parent entirely, using the donor as a structural anchor
        # so the LLM can't anchor on the stuck basin's solution.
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
        else:
            # Crossover lives inside the regime methods now — partner_*
            # kwargs flip them into the crossover branch. When not
            # crossover the partner kwargs are None and the prompt is the
            # standard single-parent full-rewrite.
            # Optional crossover partner — only populated when main
            # picked the crossover mode AND successfully sampled a
            # second parent. Defensive ``in programs`` guard handles
            # the (theoretically impossible) case where main picks an
            # id that isn't in the snapshot.
            partner_code: Optional[str] = None
            partner_metrics: Optional[Dict[str, Any]] = None
            partner_program_id: Optional[str] = None
            if is_crossover and crossover_parent_id and crossover_parent_id in programs:
                parent2 = programs[crossover_parent_id]
                partner_code = parent2.code
                partner_metrics = dict(parent2.metrics or {})
                # Stamp the program id so the sampler can dedupe
                # top_programs / inspirations against P2 (BLOCK 4).
                partner_metrics.setdefault("id", parent2.id)
                partner_program_id = parent2.id

            # Failed-children slot. Crossover-explore suppresses the
            # whole section (handled in the renderer); crossover-exploit
            # dedupes failures across BOTH parents per BLOCK 4.
            failed_slot_budget = _failed_slot_budget_for_mode(
                _worker_config.prompt, mode_name,
            )
            failed_children = _collect_recent_failed_children(
                programs, parent.id, limit=failed_slot_budget,
            )
            if is_crossover and partner_program_id:
                # Crossover-exploit: combine failures from BOTH parents
                # but dedupe by exact code string so the prompt isn't
                # padded with the same syntactic mistake twice. The
                # final hard cap of 3 keeps the prompt tight regardless
                # of how many failures each parent has.
                partner_failures = _collect_recent_failed_children(
                    programs, partner_program_id, limit=failed_slot_budget,
                )
                seen = {child["code"] for child in failed_children}
                for child in partner_failures:
                    if child["code"] in seen:
                        continue
                    failed_children.append(child)
                    seen.add(child["code"])
                failed_children = failed_children[:3]

            # Stamp parent.id onto its metrics view so the renderer can
            # also strip it from top_programs / inspirations on the
            # crossover dedup pass.
            parent_metrics = dict(parent.metrics or {})
            parent_metrics.setdefault("id", parent.id)

            # Pick the regime-specific prompt builder. Crossover and
            # single-parent both flow through the same builder — the
            # crossover partner kwargs flip the renderer's branch.
            builder = (
                _worker_prompt_sampler.build_explore_prompt
                if regime == "explore"
                else _worker_prompt_sampler.build_exploit_prompt
            )
            prompt = builder(
                current_program=parent.code,
                program_metrics=parent_metrics,
                partner_code=partner_code,
                partner_metrics=partner_metrics,
                previous_programs=[p.to_dict() for p in best_programs_only],
                top_programs=[p.to_dict() for p in programs_for_prompt],
                inspirations=[p.to_dict() for p in inspirations],
                language=_worker_config.language,
                program_artifacts=parent_artifacts,
                feature_dimensions=db_snapshot.get("feature_dimensions", []),
                evaluation_feedback=evaluation_feedback,
                meta_hints=meta_hints,
                mode_context=mode_context_str,
                guidance_section=guidance_text,
                failed_children=failed_children,
            )
            changes_summary = (
                "Crossover mutation" if is_crossover else "Full expression rewrite"
            )
            mutation_type = "crossover" if is_crossover else "full_rewrite"

        prompt_build_time = time.time() - prompt_start
        prompt_chars = len(prompt.get("system", "")) + len(prompt.get("user", ""))
        logger.info(
            "Worker prompt built | iteration=%d worker=%s(pid=%d) parent_island=%s prompt_chars=%d build_time=%.2fs mutation=%s",
            iteration, worker_name, worker_pid, parent_island, prompt_chars, prompt_build_time, mutation_type,
        )

        # Per-iteration N-candidates fan-out (driven by alpha — see
        # ``AdaptiveController.compute_n_candidates``). Each candidate
        # gets its own independent LLM draw + parse + evaluation, all
        # sharing the same prompt. Defaults to 1 when adaptive is off.
        n_candidates_raw = adaptive_params.get("n_candidates", 1)
        try:
            n_candidates = max(1, int(n_candidates_raw))
        except Exception:
            n_candidates = 1
        # Hard upper bound so a misconfigured adaptive run cannot blow
        # up the worker's LLM budget unboundedly.
        n_candidates = min(n_candidates, 16)

        from fhe_evolve.utils.code_utils import parse_full_expression

        # --- Tool-calling setup (agentic verification) ---
        # When tools are enabled the LLM gets a single merged
        # ``verify_candidate`` tool that performs syntax + (optional)
        # semantic equivalence in one round. The executor below is a
        # closure that runs the tool locally inside this worker
        # process — so tool execution does NOT cross the process
        # boundary.
        #
        # N-candidate cost gating: tool-calling forces a per-candidate
        # multi-round LLM conversation (incompatible with the batched
        # ``n=N`` API path). For low fanout (N ≤ max_n_for_tools, default
        # 2) we eat the extra round-trips because in-call self-repair
        # raises the per-candidate success rate substantially. For high
        # fanout (N=3, 4) we drop tools and use one batched call —
        # post-generation evaluator validation still catches bad
        # candidates, but at one prompt-token bill instead of N. This is
        # a deliberate quality-vs-cost trade tied to the alpha-driven
        # explore wing where extra candidates matter more than
        # per-candidate refinement.
        tools_cfg = getattr(_worker_config.llm, "tools", None)
        max_n_for_tools = int(getattr(tools_cfg, "max_n_for_tools", 2)) if tools_cfg else 2
        tools_enabled_by_config = bool(tools_cfg and tools_cfg.enabled)
        tools_enabled = tools_enabled_by_config and n_candidates <= max_n_for_tools
        if tools_enabled_by_config and not tools_enabled:
            logger.info(
                "Worker tools gated by N | iteration=%d n_candidates=%d "
                "max_n_for_tools=%d (post-generation validation only for this iter)",
                iteration, n_candidates, max_n_for_tools,
            )
        llm_kwargs: Dict[str, Any] = {}
        # Per-call temperature override. Forwarded to ``generate_with_context``
        # / ``generate_n_with_context`` as a kwarg so each iteration sees its
        # own adaptive temperature without persisting on the shared model
        # object.
        if temperature_override is not None:
            llm_kwargs["temperature"] = float(temperature_override)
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
            # Derive a per-iteration tool seed from the run-level LLM seed
            # so the semantic half of verify_candidate is reproducible
            # across re-runs of the same iteration. ``llm.random_seed``
            # was set in the controller via md5(seed + "llm"); we mix in
            # ``iteration`` so different iterations within one run still
            # see different random tests rather than re-using the same
            # seed every step.
            _llm_seed = getattr(_worker_config.llm, "random_seed", None)
            tool_seed = (
                None if _llm_seed is None
                else (int(_llm_seed) + int(iteration)) % (2 ** 31)
            )
            tool_specs, tool_executor = build_mutation_tools_and_executor(
                parent_expression=parent.code,
                runtime_cfg=runtime_cfg,
                seed=tool_seed,
                syntax_tool_enabled=bool(tools_cfg.syntax_tool_enabled),
                random_semantics_tool_enabled=bool(tools_cfg.random_semantics_tool_enabled),
            )
            llm_system_message += (
                "\n\nTool usage policy for this request:\n"
                "- Call verify_candidate ONCE on your draft to validate syntax + semantics in one round (default behaviour).\n"
                "- Pass check_semantics=false only when you want a quick syntax-only sanity check; the default true covers both.\n"
                "- Adapters default to identity/identity when omitted; supply left_adapter / right_adapter explicitly only when input_projection is needed for shape alignment.\n"
                "- If syntax fails, repair and re-call verify_candidate.\n"
                "- Do not invent or rename variables; keep candidate variables within the parent variable set.\n"
                "- Vector ops (VecAdd/VecMinus/VecMul/Vec*Rot) require vector operands; build vectors explicitly with Vec(...).\n"
                "- Never use lane-extraction/indexing syntax like (expr)_0 or (expr)[0]; VecLang does not support it.\n"
                "- If the semantic half fails, try try_all_adapter_combinations=true or fix the underlying mutation before re-checking.\n"
                "- Fix failing semantic cases before your final answer.\n"
                "- Final response must be only the final candidate expression."
            )
            llm_kwargs.update({
                "tools": tool_specs,
                "tool_executor": tool_executor,
                "tool_context": LLMToolCallContext(
                    iteration=iteration,
                    parent_expression=parent.code,
                    seed=tool_seed,
                    metadata={"language": _worker_config.language},
                ),
                "max_tool_rounds": int(tools_cfg.max_tool_rounds),
                "tool_call_timeout": tools_cfg.tool_call_timeout,
            })
            logger.info(
                "Worker tools enabled | iteration=%d syntax=%s semantics=%s max_rounds=%d n_candidates=%d",
                iteration, tools_cfg.syntax_tool_enabled,
                tools_cfg.random_semantics_tool_enabled, tools_cfg.max_tool_rounds,
                n_candidates,
            )

        # ----- Per-candidate async helper -----
        # Performs one LLM draw + optional retries + evaluation for a
        # single candidate slot. Returns a fully-populated
        # SerializableResult (success or error). All concurrent
        # candidates share the same prompt + system message + tool
        # config; the LLM ensemble's stochasticity (temperature, model
        # sampling) is what diversifies the children.
        max_len = getattr(_worker_config, "max_expression_length", 100000)
        max_retries_local = max_retries

        async def _generate_one_candidate(
            slot: int,
            prefetched_response: Optional[str] = None,
            prefetched_llm_time: float = 0.0,
        ) -> SerializableResult:
            import uuid

            llm_generation_time = 0.0
            evaluation_time = 0.0
            retries_used = 0
            llm_response: Optional[str] = None
            child_code: Optional[str] = None

            # Batched ``n=N`` path: the caller already drew this slot's
            # completion. Skip the per-candidate LLM call and only fall
            # through to retry-on-parse-fail if the prefetched text fails
            # to parse.
            if prefetched_response is not None:
                llm_response = prefetched_response
                llm_generation_time = prefetched_llm_time
                # Jump straight to parsing/eval below.
            else:
                llm_start = time.time()
                try:
                    llm_response = await _worker_llm_ensemble.generate_with_context(
                        system_message=llm_system_message,
                        messages=[{"role": "user", "content": prompt["user"]}],
                        **llm_kwargs,
                    )
                    llm_generation_time = time.time() - llm_start
                except Exception as e:
                    llm_generation_time = time.time() - llm_start
                    # fail_open: retry without tools if tool-related failure.
                    if tools_enabled and tools_cfg and tools_cfg.fail_open:
                        logger.warning(
                            "Worker tool-enabled LLM failed; retrying without tools | iteration=%d slot=%d error=%s",
                            iteration, slot, e,
                        )
                        try:
                            llm_start2 = time.time()
                            # Strip tool-related kwargs but keep the
                            # per-iteration temperature override so the
                            # retry honours the same adaptive setting.
                            retry_kwargs: Dict[str, Any] = {}
                            if temperature_override is not None:
                                retry_kwargs["temperature"] = float(temperature_override)
                            llm_response = await _worker_llm_ensemble.generate_with_context(
                                system_message=prompt["system"],
                                messages=[{"role": "user", "content": prompt["user"]}],
                                **retry_kwargs,
                            )
                            llm_generation_time += time.time() - llm_start2
                            retries_used = 1
                        except Exception as e2:
                            llm_generation_time += time.time() - llm_start2
                            return SerializableResult(
                                error=f"LLM generation failed (with and without tools): {e2}",
                                iteration=iteration, target_island=sampling_island,
                                parent_id=parent.id,
                                crossover_partner_id=crossover_parent_id if is_crossover else None,
                                parent_island=parent_island, worker_pid=worker_pid,
                                worker_name=worker_name, inspiration_count=len(inspirations),
                                prompt_chars=prompt_chars, llm_generation_time=llm_generation_time,
                                mutation_type=mutation_type, retries_used=retries_used,
                            )
                    else:
                        return SerializableResult(
                            error=f"LLM generation failed: {e}",
                            iteration=iteration, target_island=sampling_island,
                            parent_id=parent.id,
                            crossover_partner_id=crossover_parent_id if is_crossover else None,
                            parent_island=parent_island, worker_pid=worker_pid,
                            worker_name=worker_name, inspiration_count=len(inspirations),
                            prompt_chars=prompt_chars, llm_generation_time=llm_generation_time,
                            mutation_type=mutation_type, retries_used=retries_used,
                        )

            if llm_response is None:
                return SerializableResult(
                    error="LLM returned None response",
                    iteration=iteration, target_island=sampling_island,
                    parent_id=parent.id,
                    crossover_partner_id=crossover_parent_id if is_crossover else None,
                    parent_island=parent_island, worker_pid=worker_pid,
                    worker_name=worker_name, inspiration_count=len(inspirations),
                    prompt_chars=prompt_chars, llm_generation_time=llm_generation_time,
                    mutation_type=mutation_type, retries_used=retries_used,
                )

            child_code = parse_full_expression(llm_response, _worker_config.language)

            # Fallback retries on parse failure (no tools).
            if not child_code and max_retries_local > 0:
                for attempt in range(max_retries_local):
                    retries_used += 1
                    error_msg = "No valid expression could be parsed from your response. Check syntax."
                    retry_prompt = _worker_prompt_sampler.build_retry_prompt(
                        original_prompt=prompt,
                        error_message=error_msg,
                        failed_code=llm_response[:2000] if llm_response else "",
                        language=_worker_config.language,
                    )
                    logger.info(
                        "Fallback retry | iteration=%d slot=%d attempt=%d/%d worker=%s(pid=%d)",
                        iteration, slot, attempt + 1, max_retries_local, worker_name, worker_pid,
                    )
                    retry_start = time.time()
                    try:
                        # Re-pass the merged ``verify_candidate`` tool on
                        # the retry — this is exactly when it helps most:
                        # the previous attempt failed to parse, so giving
                        # the model a self-check tool makes the retry
                        # strictly better than the original attempt. The
                        # retry system message already carries the
                        # tool-policy suffix from the first attempt's
                        # ``llm_system_message`` build.
                        llm_response = await _worker_llm_ensemble.generate_with_context(
                            system_message=retry_prompt["system"],
                            messages=[{"role": "user", "content": retry_prompt["user"]}],
                            **llm_kwargs,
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
                    parent_id=parent.id,
                    crossover_partner_id=crossover_parent_id if is_crossover else None,
                    parent_island=parent_island, worker_pid=worker_pid,
                    worker_name=worker_name, inspiration_count=len(inspirations),
                    prompt_chars=prompt_chars,
                    response_chars=len(llm_response) if llm_response else 0,
                    llm_generation_time=llm_generation_time,
                    mutation_type=mutation_type, retries_used=retries_used,
                )

            if len(child_code) > max_len:
                return SerializableResult(
                    error=f"Generated expression exceeds maximum length ({len(child_code)} > {max_len})",
                    iteration=iteration,
                    target_island=sampling_island,
                    parent_id=parent.id,
                    crossover_partner_id=crossover_parent_id if is_crossover else None,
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

            child_id = str(uuid.uuid4())
            evaluation_start = time.time()
            try:
                child_metrics = await _worker_evaluator.evaluate_program(child_code, child_id)
            except Exception as eval_exc:
                evaluation_time = time.time() - evaluation_start
                return SerializableResult(
                    error=f"Evaluation failed: {eval_exc}",
                    iteration=iteration,
                    target_island=sampling_island,
                    parent_id=parent.id,
                    crossover_partner_id=crossover_parent_id if is_crossover else None,
                    parent_island=parent_island,
                    worker_pid=worker_pid,
                    worker_name=worker_name,
                    inspiration_count=len(inspirations),
                    prompt_chars=prompt_chars,
                    response_chars=len(llm_response) if llm_response else 0,
                    llm_generation_time=llm_generation_time,
                    evaluation_time=evaluation_time,
                    mutation_type=mutation_type,
                    retries_used=retries_used,
                )
            evaluation_time = time.time() - evaluation_start

            artifacts = _worker_evaluator.get_pending_artifacts(child_id)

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
                    "candidate_slot": slot,
                },
            )

            return SerializableResult(
                child_program_dict=child_program.to_dict(),
                parent_id=parent.id,
                crossover_partner_id=crossover_parent_id if is_crossover else None,
                iteration_time=0.0,  # filled in by the wrapper after gather
                prompt=prompt,
                llm_response=llm_response,
                artifacts=artifacts,
                iteration=iteration,
                target_island=sampling_island,
                parent_island=parent_island,
                worker_pid=worker_pid,
                worker_name=worker_name,
                inspiration_count=len(inspirations),
                llm_seed=None,
                prompt_chars=prompt_chars,
                response_chars=len(llm_response) if llm_response else 0,
                llm_generation_time=llm_generation_time,
                evaluation_time=evaluation_time,
                mutation_type=mutation_type,
                retries_used=retries_used,
                model_used=getattr(_worker_llm_ensemble, "last_model_used", None),
                mode_name=mode_name or None,
                crossover_donor_island=crossover_donor_island,
            )

        # ----- Run all N candidates concurrently -----
        # When N>1 and tools are not in play, draw all completions from a
        # single ``n=N`` API request (Option B-cheap) so we pay the prompt
        # tokens once instead of N times. Each prefetched completion then
        # runs the existing parse / parse-fail-retry / evaluate pipeline
        # in parallel via gather. We fall back to per-candidate calls
        # when tools are enabled (the tool-calling loop is multi-round
        # and not compatible with n=N) or when the batched draw raises.
        async def _run_all() -> List[SerializableResult]:
            use_batched = n_candidates > 1 and not tools_enabled
            if use_batched:
                batched_start = time.time()
                try:
                    completions = await _worker_llm_ensemble.generate_n_with_context(
                        system_message=llm_system_message,
                        messages=[{"role": "user", "content": prompt["user"]}],
                        n=n_candidates,
                        **llm_kwargs,
                    )
                    batched_time = time.time() - batched_start
                    # Some models / providers may return fewer than N
                    # choices on partial failures. Pad with None so each
                    # slot still runs (the missing-response path returns
                    # an error result for that slot).
                    if len(completions) < n_candidates:
                        completions = list(completions) + [None] * (n_candidates - len(completions))
                    # Amortise the single request's wall-clock evenly
                    # across slots so per-candidate ``llm_generation_time``
                    # remains a fair attribution of cost.
                    per_slot_time = batched_time / max(1, n_candidates)
                    tasks = [
                        _generate_one_candidate(
                            i,
                            prefetched_response=completions[i],
                            prefetched_llm_time=per_slot_time,
                        )
                        for i in range(n_candidates)
                    ]
                    return await asyncio.gather(*tasks, return_exceptions=False)
                except Exception as batched_exc:
                    logger.warning(
                        "Batched n=N draw failed; falling back to per-candidate calls "
                        "| iteration=%d n=%d error=%s",
                        iteration, n_candidates, batched_exc,
                    )
                    # fall through to per-candidate path
            tasks = [_generate_one_candidate(i) for i in range(n_candidates)]
            return await asyncio.gather(*tasks, return_exceptions=False)

        try:
            candidate_results = asyncio.run(_run_all())
        except Exception as gather_exc:
            # Last-ditch: surface a single error result so the controller
            # has something to log; never let an exception escape.
            iteration_time = time.time() - worker_start
            logger.exception(
                "Worker N-candidates gather failed | iteration=%d", iteration,
            )
            return [SerializableResult(
                error=f"N-candidates dispatch failed: {gather_exc}",
                iteration=iteration,
                target_island=sampling_island,
                parent_id=parent.id,
                crossover_partner_id=crossover_parent_id if is_crossover else None,
                parent_island=parent_island,
                worker_pid=worker_pid,
                worker_name=worker_name,
                inspiration_count=len(inspirations),
                prompt_chars=prompt_chars,
                iteration_time=iteration_time,
                mutation_type=mutation_type,
            )]

        iteration_time = time.time() - worker_start
        # Stamp iteration-level wall-clock on every per-candidate result
        # so the controller's logs/trace stay consistent for the whole
        # iteration even when N>1.
        for res in candidate_results:
            res.iteration_time = iteration_time

        successes = sum(
            1 for r in candidate_results if r.error is None and r.child_program_dict
        )
        logger.info(
            "Worker iteration complete | iteration=%d worker=%s(pid=%d) parent=%s parent_island=%s target_island=%s n_candidates=%d successes=%d total_time=%.2fs",
            iteration, worker_name, worker_pid, parent.id, parent_island,
            sampling_island, n_candidates, successes, iteration_time,
        )
        return candidate_results

    except Exception as e:
        # Catch-all so NO exception escapes the worker. If we let it
        # propagate, ``Future.exception()`` would surface it but the
        # main loop logs ``result.error`` rather than the exception
        # object — letting an exception escape would just drop the
        # iteration silently. Log + wrap is the safe choice.
        logger.exception("Error in worker iteration %s", iteration)
        return [SerializableResult(
            error=str(e),
            iteration=iteration,
            target_island=db_snapshot.get("sampling_island"),
            worker_pid=os.getpid(),
            worker_name=mp.current_process().name,
        )]


class ProcessParallelController:
    """Controller for process-based parallel evolution.

    Owns the :class:`ProcessPoolExecutor` and orchestrates the
    submit-result-feedback loop that drives the entire evolutionary
    search at scale. One instance per evolution run, created by
    :class:`fhe_evolve.controller.Controller` in
    ``Controller.run_evolution``.

    Role:
        The controller is the *only* component that crosses the
        process boundary. Workers know nothing about each other, the
        adaptive controller, the pattern KB, the stagnation engine,
        or the early-stopping logic — all of that is the
        ``ProcessParallelController``'s responsibility, hidden behind
        the per-iteration ``adaptive_params`` dict that ships to
        workers.

    Lifecycle:
        1. ``__init__`` — wires up adaptive controller, stagnation
           engine, reflection engine, breakthrough guidance LLM. None
           of these are shipped to workers.
        2. :meth:`start` — creates the process pool and runs
           :func:`_worker_init` once per worker.
        3. :meth:`run_evolution` — the asyncio main loop that
           submits, waits for, and processes iteration results.
        4. :meth:`stop` — drains the pool and tears down.

    Concurrency model:
        * Single async coroutine drives the dispatch loop in main —
          the database is touched only from this coroutine, so no
          locking is needed inside it.
        * ``self.num_workers`` external Python processes run iteration
          tasks. They never directly touch ``self.database`` —
          everything flows through pickled
          :class:`SerializableResult` payloads.
        * One :class:`mp.Event` (``shutdown_event``) is the sole
          shared synchronization primitive; set by
          :meth:`request_shutdown` (e.g. from a SIGINT handler) and
          polled by the dispatch loop to know when to stop submitting
          new iterations.
        * No worker-to-worker communication.

    Attributes:
        config: User config (kept as a live object in main; serialised
            once via :meth:`_serialize_config` before being sent to
            workers).
        evaluation_file: Path to the evaluation harness, passed
            through to :func:`_worker_init`.
        database: The single in-memory program database. Mutations
            happen ONLY in main, on the dispatch coroutine.
        evolution_tracer: Optional tracer that records prompt /
            response / metric pairs for every accepted child.
        file_suffix: ``".vec"`` / ``".py"`` etc., used by the worker
            evaluator when materialising programs to disk.
        executor: The :class:`ProcessPoolExecutor` instance, ``None``
            until :meth:`start` is called.
        shutdown_event: ``mp.Event`` set on graceful shutdown request.
        early_stopping_triggered: Whether the MOQD plateau detector
            fired; set ``True`` when the dispatch loop bails early.
        num_workers: ``config.evaluator.parallel_evaluations``.
        num_islands: Initial island count (may grow at runtime when
            adaptive island spawning fires).
        _iteration_context: Per-iteration metadata (submitted_at,
            parent_id, etc.) keyed by iteration number; written on
            submit, read on completion, popped on timeout / error.
        reflection_engine: LLM-driven structural-analysis engine for
            successful mutations. Lives in main.
        adaptive_controller: AdaEvolve+ShinkaEvolve adaptive
            controller. Lives in main; produces ``adaptive_params``
            for every submitted iteration.
        stagnation_engine: Optional LLM-driven stagnation diagnoser.
        _recent_mutations_per_island / _score_trajectory_per_island:
            Per-island ring buffers feeding the stagnation diagnosis
            prompt.
        _guidance_llm / _guidance_templates / _cached_guidance /
        _guidance_iteration: Breakthrough guidance state machine.
    """

    def __init__(
        self,
        config: Config,
        evaluation_file: str,
        database: ProgramDatabase,
        evolution_tracer=None,
        file_suffix: str = ".vec",
        skill_loader=None,
        benchmark_name: Optional[str] = None,
    ):
        """Wire up the parallel controller and all main-process-only engines.

        Note (concurrency): runs in MAIN PROCESS. No threads/processes
        are spawned here — that happens in :meth:`start`.

        Args:
            config: User configuration. Serialized lazily via
                :meth:`_serialize_config` when the pool starts.
            evaluation_file: Path to the evaluation harness file
                (e.g. ``benchmarks/X.vec``); ferried to each worker.
            database: Live :class:`ProgramDatabase`. The single
                authoritative store.
            evolution_tracer: Optional tracer for per-iteration
                lineage logging.
            file_suffix: Filename suffix evaluators will use when
                materialising program code (e.g. ``.vec``, ``.py``).
        """
        self.config = config
        self.evaluation_file = evaluation_file
        self.database = database
        self.evolution_tracer = evolution_tracer
        self.file_suffix = file_suffix

        self.executor: Optional[ProcessPoolExecutor] = None
        # Cross-process flag — set on graceful shutdown so worker-side
        # code (and the dispatch loop) can stop submitting new tasks.
        self.shutdown_event = mp.Event()
        self.early_stopping_triggered = False

        # Number of worker processes
        self.num_workers = config.evaluator.parallel_evaluations
        self.num_islands = config.database.num_islands
        # Per-iteration metadata captured at submit-time and consumed
        # at completion-time. Lives entirely in main; never crosses
        # the process boundary.
        self._iteration_context: Dict[int, Dict[str, Any]] = {}

        # Initialize reflection engine (LLM-based mutation analysis).
        # Created later if the user enabled it; held as ``None`` so
        # call sites can safely check truthiness.
        self.reflection_engine = None

        # Optional skill-memory subsystem. Receives the loader and
        # benchmark name from the controller; both are ``None`` when
        # ``skill_memory.enabled`` was False or startup wiring failed.
        # Both the curator hook and the context-provider call live
        # under truthiness checks so the disabled path is a clean
        # no-op.
        self._skill_loader = skill_loader
        self._benchmark_name = benchmark_name or ""
        self._skill_curator = None
        sm_cfg = getattr(config, "skill_memory", None)
        if sm_cfg is not None and sm_cfg.enabled and self._skill_loader is not None:
            from fhe_evolve.skill_memory import Curator
            self._skill_curator = Curator(sm_cfg, self._skill_loader)
            logger.info(
                "skill_memory: parallel controller wired | benchmark=%s",
                self._benchmark_name,
            )

        # Initialize adaptive controller (AdaEvolve + ShinkaEvolve mechanisms).
        # The controller lives EXCLUSIVELY in the main process — its
        # internal UCB / G_t / R_t state would be incoherent if shared
        # across workers, and consolidating it here makes the
        # update-then-decide rhythm trivially serial.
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
                max_retries_on_parse_fail=config.adaptive.max_retries_on_parse_fail,
                temp_min=config.adaptive.temp_min,
                temp_max=config.adaptive.temp_max,
                base_temperature=config.llm.temperature or 0.7,
                offspring_penalty_enabled=config.adaptive.offspring_penalty_enabled,
                # Independent bases for β_q (quality softmax), β_time
                # (log-time penalty), and β_d (diversity softmax). β_q
                # and β_time scale with α; β_d scales with (1−α) so the
                # within-cell blend is symmetric — see AdaptiveConfig
                # docstring for the full rationale.
                beta_q_base=getattr(config.adaptive, "beta_q_base", 0.5),
                beta_time_base=getattr(config.adaptive, "beta_time_base", 0.5),
                beta_d_base=getattr(config.adaptive, "beta_d_base", 0.5),
                n_candidates_max=getattr(config.adaptive, "n_candidates_max", 2),
                # Crossover-probability sigmoid knobs and donor-reward
                # discount — surfaced on AdaptiveEvolutionConfig so YAML
                # overrides reach AdaptiveController.compute_p_crossover
                # and AdaptiveController.update_state's donor branch.
                plateau_threshold=getattr(config.adaptive, "plateau_threshold", 30),
                p_crossover_w1=getattr(config.adaptive, "p_crossover_w1", 1.0),
                p_crossover_w2=getattr(config.adaptive, "p_crossover_w2", 1.0),
                p_crossover_w3=getattr(config.adaptive, "p_crossover_w3", 0.5),
                p_crossover_bias=getattr(config.adaptive, "p_crossover_bias", 3.3),
                gamma_donor=getattr(config.adaptive, "gamma_donor", 0.3),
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
            # Propagate guidance_enabled — without this, the c6 yaml's
            # ``guidance_enabled: false`` was silently ignored because
            # ``getattr(ac.config, "guidance_enabled", True)`` at the
            # call site fell back to True (AdaptiveConfig used to lack
            # the field entirely).
            adaptive_cfg.guidance_enabled = getattr(
                config.adaptive, "guidance_enabled", True
            )

            self.adaptive_controller = AdaptiveController(adaptive_cfg, self.num_islands)
            # Wire the controller into the database so its quality-weighted
            # sampler can read offspring counts and beta_base without
            # threading the controller through every API call.
            self.database.adaptive_controller = self.adaptive_controller
            # And mirror the link so the controller can read population
            # stats for ``compute_p_crossover`` / ``select_donor_island``
            # without callers threading the database through every method.
            self.adaptive_controller.database = self.database
            logger.info(
                "Adaptive evolution enabled | i_range=[%.2f,%.2f] ucb_c=%.3f retries=%d stagnation_diag=%s",
                adaptive_cfg.i_min, adaptive_cfg.i_max, adaptive_cfg.ucb_c,
                adaptive_cfg.max_retries_on_parse_fail,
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
            and (config.llm.stagnation_models or config.llm.evaluator_models)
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
                # Window sizes for the metrics-only diagnosis prompt.
                # Forwarded so YAML overrides reach
                # :func:`_build_diagnosis_user_prompt` window slicing.
                top_archive_window=getattr(
                    config.adaptive, "stagnation_top_archive_window", 20
                ),
                mutation_window=getattr(
                    config.adaptive, "stagnation_mutation_window", 20
                ),
                trajectory_window=getattr(
                    config.adaptive, "stagnation_trajectory_window", 30
                ),
            )
            # Role-specific override: ``stagnation_models`` for the
            # strategic-meta call (canonical Opus-tier task). Falls back
            # to ``evaluator_models`` so YAMLs that only set the legacy
            # field keep the previous behaviour.
            stagnation_pool = (
                config.llm.stagnation_models or config.llm.evaluator_models
            )
            stagnation_llm = LLMEnsemble(stagnation_pool)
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

        # Initialize LLM reflection engine (uses evaluator_models for cheap analysis)
        if (
            getattr(config, "adaptive", None)
            and getattr(config.adaptive, "reflection_enabled", False)
            and (config.llm.reflection_models or config.llm.evaluator_models)
        ):
            from fhe_evolve.reflection import ReflectionConfig, ReflectionEngine
            from fhe_evolve.llm.ensemble import LLMEnsemble

            reflection_cfg = ReflectionConfig(
                enabled=True,
                timeout=getattr(config.adaptive, "reflection_timeout", 15.0),
                min_delta_for_reflection=getattr(config.adaptive, "reflection_min_delta", 0.5),
                max_reflections_per_window=getattr(config.adaptive, "reflection_max_per_window", 10),
            )
            # Role-specific override: ``reflection_models`` (cheap
            # analytical model — Flash-tier is sufficient). Falls back
            # to ``evaluator_models``.
            reflection_pool = (
                config.llm.reflection_models or config.llm.evaluator_models
            )
            reflection_llm = LLMEnsemble(reflection_pool)
            self.reflection_engine = ReflectionEngine(reflection_llm, reflection_cfg)
            logger.info(
                "LLM reflection enabled | timeout=%.1fs min_delta=%.1f max_per_window=%d model=%s",
                reflection_cfg.timeout, reflection_cfg.min_delta_for_reflection,
                reflection_cfg.max_reflections_per_window,
                reflection_pool[0].name if reflection_pool else "?",
            )
        else:
            logger.info("LLM reflection disabled")

        # Breakthrough guidance infrastructure (uses evaluator LLM when stagnant)
        self._guidance_llm = None
        self._guidance_templates = None
        self._cached_guidance: Optional[str] = None
        self._guidance_iteration: int = -1  # iteration when guidance was last generated
        # Gate construction on ``guidance_enabled`` AND model availability.
        # Previously the construction was unconditional, which built a
        # functioning guidance LLM ensemble even on regimes that had
        # ``guidance_enabled: false`` — combined with the silent-config
        # bug at ``AdaptiveConfig`` level, this caused c6 (which wants
        # guidance off) to fire 100+ broken guidance calls per run.
        if (
            self.adaptive_controller
            and getattr(self.adaptive_controller.config, "guidance_enabled", True)
            and (config.llm.guidance_models or config.llm.evaluator_models)
        ):
            from fhe_evolve.llm.ensemble import LLMEnsemble
            from fhe_evolve.prompt.templates import TemplateManager

            # Role-specific override: ``guidance_models`` (rare, abstraction-
            # heavy — Sonnet-tier suits it). Falls back to evaluator_models.
            guidance_pool = (
                config.llm.guidance_models or config.llm.evaluator_models
            )
            self._guidance_llm = LLMEnsemble(guidance_pool)
            self._guidance_templates = TemplateManager(
                custom_template_dir=config.prompt.template_dir
            )
            logger.info(
                "Breakthrough guidance enabled | model=%s",
                guidance_pool[0].name if guidance_pool else "?",
            )

        logger.info(f"Initialized process parallel controller with {self.num_workers} workers")

    def _serialize_config(self, config: Config) -> dict:
        """Serialize config object to a dictionary that can be pickled.

        Mirror image of :func:`_worker_init`'s reconstruction logic.
        Any field added to :class:`Config` MUST be added here too,
        otherwise workers will see stale defaults.

        Note (concurrency): runs in MAIN PROCESS, called once by
        :meth:`start` right before the pool is created. Pure function
        — does not touch ``self``.

        Args:
            config: The live :class:`Config` instance.

        Returns:
            Plain nested dict containing only picklable primitives,
            ready to be passed to ``ProcessPoolExecutor`` as part of
            the ``initargs`` tuple.

        Called by:
            :meth:`start` (this class).

        Calls:
            :func:`dataclasses.asdict`.
        """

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
        """Start the process pool.

        Constructs the :class:`ProcessPoolExecutor`, registers
        :func:`_worker_init` as the per-worker initializer, and stores
        the executor on ``self.executor``. After this returns, workers
        are alive but idle, waiting for the first
        :meth:`_submit_iteration` call.

        Side effects:
            * Spawns ``self.num_workers`` Python processes.
            * Each worker receives the serialized config, evaluation
              file path, and a snapshot of the parent environment via
              ``initargs``.
            * Pool uses Python 3.11+ ``max_tasks_per_child`` if
              available — recycling workers periodically frees memory
              that otherwise accumulates inside long-lived LLM
              clients. Older Pythons fall back to plain ``spawn``
              context (no recycling).

        Note (concurrency): runs in MAIN PROCESS. After it returns we
        have a live cross-process pool.

        Returns:
            None.

        Called by:
            ``Controller.run_evolution`` in
            :mod:`fhe_evolve.controller`.

        Calls:
            :meth:`_serialize_config`,
            :class:`ProcessPoolExecutor`.
        """
        # Convert config to dict for pickling
        # We need to be careful with nested dataclasses
        config_dict = self._serialize_config(self.config)

        # Pass current environment to worker processes — we capture
        # the env *now* so workers see exactly the same view main has.
        # Anything main mutates after this call won't propagate.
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
        """Stop the process pool.

        Blocks until every in-flight iteration finishes, then tears
        down the executor. Called by ``Controller`` at the end of
        ``run_evolution``, also during exception cleanup.

        Note (concurrency): runs in MAIN PROCESS.
            ``executor.shutdown(wait=True)`` blocks until the
            process pool's manager threads drain. Setting
            ``shutdown_event`` first is what tells the dispatch loop
            (if still running) to stop submitting new work.

        Returns:
            None.

        Called by:
            ``Controller.run_evolution`` (cleanup), test suites.

        Calls:
            ``ProcessPoolExecutor.shutdown``.
        """
        self.shutdown_event.set()

        if self.executor:
            self.executor.shutdown(wait=True)
            self.executor = None

        logger.info("Stopped process pool")

    def request_shutdown(self) -> None:
        """Request graceful shutdown.

        Signals the dispatch loop to stop submitting new iterations.
        In-flight iterations are allowed to finish (their results
        will still be processed when they return). Idempotent — safe
        to call multiple times.

        Note (concurrency): runs in MAIN PROCESS, typically from a
        SIGINT handler. ``mp.Event.set`` is signal-safe so this is
        OK to call from a handler.

        Returns:
            None.

        Called by:
            ``Controller.signal_handler`` — see
            :mod:`fhe_evolve.controller`.

        Calls:
            ``mp.Event.set``.
        """
        logger.info("Graceful shutdown requested...")
        self.shutdown_event.set()

    def _create_database_snapshot(self) -> Dict[str, Any]:
        """Create a serializable snapshot of the database state.

        Produces the dict that ships with each task to a worker. The
        snapshot is a frozen view of the database — programs come
        through as ``to_dict()`` blobs, islands as plain id-list
        copies. The snapshot does NOT include any live references to
        the database, so a worker that mutates its local copy cannot
        affect main.

        The artifact dictionary is intentionally bounded by
        ``database.config.max_snapshot_artifacts`` to keep snapshot
        pickling fast — see the inline comment for the math.

        Note (concurrency): runs in MAIN PROCESS, called by
        :meth:`_submit_iteration` once per iteration. Reads the live
        database. Because main is single-threaded, no locking is
        needed — but the cost of building+pickling this snapshot
        scales with population size and dominates per-iteration
        latency once the database grows large.

        Returns:
            Dict[str, Any]: snapshot keys ``programs``, ``islands``,
            ``current_island``, ``feature_dimensions``, ``artifacts``.
            Caller (:meth:`_submit_iteration`) injects
            ``sampling_island`` and ``adaptive_params`` afterwards.

        Called by:
            :meth:`_submit_iteration`.

        Calls:
            ``Program.to_dict``, ``database.get_artifacts``.
        """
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
        checkpoint_callback=None,
    ):
        """Run evolution with process-based parallelism.

        This is the main dispatch loop. It:

        1. Seeds the worker pool with one batch of iterations
           (round-robin across islands).
        2. Polls completed futures (non-blocking, ``await asyncio.sleep``
           when none ready), processes each result by inserting the
           child into the database, updates adaptive state, fires
           reflection / pattern extraction / stagnation diagnosis
           where appropriate.
        3. For every iteration consumed, submits a new one (UCB
           island selection if adaptive is on, round-robin
           otherwise) until ``max_iterations`` is reached.
        4. Detects MOQD plateau for early stopping; honours
           ``shutdown_event`` for graceful termination.

        Note (concurrency): MAIN PROCESS, ASYNC COROUTINE. The body
        is single-threaded with respect to the database — every
        DB-mutating call (``add_with_status``, ``store_artifacts``,
        ``increment_island_generation``, ``migrate_programs``) runs
        in this coroutine. No locks needed.

        Pickling note: every ``self.executor.submit`` invocation in
        :meth:`_submit_iteration` pickles the snapshot as part of the
        task payload. The receive side unpickles into a fresh dict
        in the worker — no shared state escapes.

        Args:
            start_iteration: Iteration counter to start from
                (non-zero when resuming from a checkpoint).
            max_iterations: How many iterations to execute. The total
                stop-condition iteration is
                ``start_iteration + max_iterations``.
            checkpoint_callback: Optional callable
                ``f(iteration: int) -> None`` invoked at every
                checkpoint interval after database state has been
                logged.

        Returns:
            The current best :class:`Program` from the database
            (typically what the caller logs / saves at the end).

        Raises:
            RuntimeError: if :meth:`start` was never called.

        Called by:
            ``Controller.run_evolution`` in
            :mod:`fhe_evolve.controller`.

        Calls:
            :meth:`_submit_iteration`,
            :meth:`_create_database_snapshot`,
            ``database.add_with_status``, the adaptive controller,
            stagnation engine, pattern extractor, reflection engine,
            and the supplied ``checkpoint_callback``.
        """
        if not self.executor:
            raise RuntimeError("Process pool not started")

        total_iterations = start_iteration + max_iterations

        logger.info(
            f"Starting process-based evolution from iteration {start_iteration} "
            f"for {max_iterations} iterations (total: {total_iterations})"
        )

        # Track pending futures by island to maintain distribution.
        # ``pending_futures`` maps iteration -> Future; ``island_pending``
        # maps island -> list of in-flight iteration numbers. Both are
        # kept in sync so we can poll for completion AND know which
        # island each pending iteration belongs to (needed for
        # round-robin balancing on the fallback path).
        pending_futures: Dict[int, Future] = {}
        island_pending: Dict[int, List[int]] = {i: [] for i in range(self.num_islands)}
        # Initial seed batch is ``2 * num_workers`` so each worker
        # gets a primary task plus one "in queue" task — that hides
        # the pickle/dispatch latency between consecutive tasks.
        batch_size = min(self.num_workers * 2, max_iterations)

        # The adaptive controller starts with G_t=0 / R_t=0 and reads the
        # database's already-seeded ``moqd_score`` as the baseline for the
        # first ``moqd_before`` snapshot. No per-island scalar warm-up
        # needed under the Pareto-MOQD pipeline.

        # Submit initial batch - distribute across islands using UCB or round-robin.
        # We seed islands round-robin regardless of adaptive mode
        # because the UCB statistics are uninitialised at iteration 0
        # (we need at least one observation per island before UCB can
        # reasonably select).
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

        # ``next_iteration`` is the next iteration number to dispatch
        # after the initial batch is in flight; ``completed_iterations``
        # is what we count toward ``max_iterations``.
        next_iteration = current_iteration
        completed_iterations = 0

        # Early stopping tracking — MOQD-score plateau detection.
        # Stops when the relative MOQD delta stays below
        # ``convergence_threshold`` for ``early_stopping_patience`` consecutive
        # accepted-correct iterations. Patience of None or <=0 disables it.
        early_stopping_enabled = (
            self.config.early_stopping_patience is not None
            and self.config.early_stopping_patience > 0
        )
        if early_stopping_enabled:
            iterations_below_eps = 0
            logger.info(
                f"Early stopping enabled: patience={self.config.early_stopping_patience}, "
                f"moqd_delta_threshold={self.config.convergence_threshold}"
            )
        else:
            logger.info("Early stopping disabled")

        # Process results as they complete.
        # ``last_wait_log`` rate-limits the heartbeat log line so we
        # don't spam every 10ms while waiting for a slow LLM.
        last_wait_log = time.time()
        while (
            pending_futures
            and completed_iterations < max_iterations
            and not self.shutdown_event.is_set()
            and not self.early_stopping_triggered
        ):
            # Find completed futures.
            # Linear scan over ``pending_futures`` — fine because the
            # set is bounded by ``num_workers * 2`` (~ tens). We pick
            # the FIRST done future and process it; the rest will be
            # picked up on later iterations of the loop.
            completed_iteration = None
            for iteration, future in list(pending_futures.items()):
                if future.done():
                    completed_iteration = iteration
                    break

            if completed_iteration is None:
                # Nothing finished — emit a heartbeat every 30s so
                # operators can see the loop is alive even when LLMs
                # are slow.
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
                # 10ms cooperative yield back to the event loop. Keep
                # it short — too long and we add latency to result
                # processing.
                await asyncio.sleep(0.01)
                continue

            # Process completed result — pop both bookkeeping
            # structures atomically (single-threaded coroutine, so
            # this is genuinely atomic).
            future = pending_futures.pop(completed_iteration)
            iteration_ctx = self._iteration_context.pop(completed_iteration, {})

            try:
                # Use evaluator timeout + buffer to gracefully handle stuck processes.
                # ``future.result(timeout=...)`` is a hard deadline; if
                # it fires we fall through to ``except FutureTimeoutError``
                # below and cancel the future. The +30s slack lets the
                # worker finish its retry loop without main aborting first.
                timeout_seconds = self.config.evaluator.timeout + 30
                _worker_payload = future.result(timeout=timeout_seconds)
                # Backwards-compat: workers used to return a bare
                # ``SerializableResult``; the N-candidates refactor
                # returns ``List[SerializableResult]``. Normalise so the
                # per-child loop below is the single source of truth.
                if isinstance(_worker_payload, list):
                    candidate_results = _worker_payload
                else:
                    candidate_results = [_worker_payload]

                # Per-child processing — one submit-iteration may produce
                # up to ``n_candidates`` children (alpha-driven, see
                # ``AdaptiveController.compute_n_candidates``). Each child
                # is admitted to the database, traced, fed into adaptive
                # state, and counted toward the early-stopping plateau
                # detector independently.
                for result in candidate_results:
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
                        # Reconstruct program from dict — round-trips
                        # through ``Program.__init__`` so any post-init
                        # invariants (e.g. timestamp normalisation) fire.
                        child_program = Program(**result.child_program_dict)

                        # Add to database with explicit target_island to ensure proper island placement.
                        # This fixes issue #391: children should go to the target island, not inherit
                        # from the parent (which may be from a different island due to fallback sampling).
                        # ``add_with_status`` returns an ``AddProgramResult``
                        # with ``accepted`` / ``moqd_before`` / ``moqd_after`` /
                        # ``island_idx`` / ``reason`` fields — used below to
                        # drive every downstream side-effect.
                        add_result = self.database.add_with_status(
                            child_program,
                            iteration=completed_iteration,
                            target_island=result.target_island,
                        )

                        # If the child was rejected (e.g., duplicate hash), do not perform
                        # accepted-child side effects like artifact persistence, tracing, or migration.
                        # Rejection still counts as a "completed iteration"
                        # for budget purposes — the next iteration submit
                        # below will fire regardless.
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

                            # Advance the cost-plateau counter on the
                            # target island even on rejection. Without
                            # this, the counter only ticked from inside
                            # ``update_state`` (accepted children only),
                            # leaving rejected iterations invisible to
                            # the stagnation trigger. With ~10%
                            # acceptance rates that meant the counter
                            # accumulated ~10x too slowly and the
                            # 30-iter threshold was unreachable in
                            # practice — observed empirically on
                            # c45/hamming_dist_4 (148-iter cost plateau,
                            # zero stagnation diagnosis fires).
                            if self.adaptive_controller:
                                tgt = (
                                    add_result.island_idx
                                    if add_result.island_idx is not None
                                    else result.target_island
                                )
                                if isinstance(tgt, int):
                                    self.adaptive_controller.tick_cost_plateau(tgt)
                                    # Also try-trigger stagnation diagnosis on
                                    # the rejected path. Without this, the
                                    # diagnosis only ever runs on accepted
                                    # children — but the counter advances on
                                    # rejected ones too, so it could cross the
                                    # threshold during a long string of
                                    # rejections without a single accepted
                                    # child to host the trigger check.
                                    self.adaptive_controller.tick_diagnosis_cooldown(tgt)
                                    if (
                                        self.stagnation_engine
                                        and self.adaptive_controller.should_trigger_stagnation_diagnosis(tgt)
                                    ):
                                        self._maybe_fire_stagnation_diagnosis(
                                            tgt, completed_iteration
                                        )
                        if add_result.accepted:
                            # Store artifacts — small per-program payloads
                            # (compile output, runtime IR) keyed by id.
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
                                            "alpha": iteration_ctx.get("alpha"),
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

                            # Island management.
                            # get current program island id
                            island_id = child_program.metadata.get("island", self.database.current_island)
                            # use this to increment island generation —
                            # generation count drives the migration cadence
                            # check on the next line.
                            self.database.increment_island_generation(island_idx=island_id)

                            # Check migration — periodic cross-island gene
                            # flow. The decision logic is owned by the
                            # database; we just trigger when it says yes.
                            # ``migrate_programs`` returns the per-migrant
                            # AddProgramResults so the adaptive controller
                            # can take credit for any HV gain a migrant
                            # produced on the receiving island. Without
                            # this loop the controller would treat
                            # migration's MOQD jump as silent stagnation.
                            if self.database.should_migrate():
                                logger.info(f"Performing migration at iteration {completed_iteration}")
                                migrant_results = self.database.migrate_programs()
                                self.database.log_island_status()
                                if self.adaptive_controller:
                                    for mr in migrant_results:
                                        if not mr.accepted:
                                            continue
                                        # Receiving-island bookkeeping:
                                        # update G_t / R_t / V_t / n_k
                                        # AND reset
                                        # ``iterations_since_improvement``
                                        # if the migrant grew the score.
                                        # No parent_id / partner_id is
                                        # passed: migration shouldn't
                                        # charge offspring counters
                                        # (the original parent on the
                                        # source island didn't "produce"
                                        # the migrant via the LLM).
                                        self.adaptive_controller.update_state(
                                            mr.island_idx,
                                            mr.moqd_before,
                                            mr.moqd_after,
                                        )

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

                            # Update adaptive state from the global hypervolume gain
                            # produced by this child's archive insertion. ``add_result``
                            # carries the bracketing snapshot (moqd_before / moqd_after
                            # captured atomically inside add_with_status).
                            if self.adaptive_controller and child_program.metrics:
                                effective_island = add_result.island_idx

                                # Phase 2: snapshot parent-vs-child op-count delta
                                # plus the MOQD-score change for the stagnation
                                # diagnosis prompt. We capture every completed
                                # iteration (not just improvements) so the LLM
                                # sees the current stuck neighbourhood.
                                _eps = (
                                    self.adaptive_controller.config.epsilon
                                    if self.adaptive_controller else 1e-8
                                )
                                _moqd_delta = relative_moqd_delta(
                                    add_result.moqd_before,
                                    add_result.moqd_after,
                                    _eps,
                                )
                                self._record_mutation_for_diagnosis(
                                    effective_island,
                                    parent_id=result.parent_id,
                                    child_metrics=child_program.metrics,
                                    iteration=completed_iteration,
                                    moqd_delta=_moqd_delta,
                                )

                                # Pass the child's correctness + cost so the
                                # adaptive controller can maintain its
                                # cost-plateau counter (the actual stagnation
                                # diagnosis trigger). MOQD-based counters
                                # reset on archive-cell entries even with
                                # no cost progress, which is why we keep
                                # both signals.
                                _child_cost = (
                                    child_program.metrics.get("raw_weighted_cost")
                                    if child_program.metrics else None
                                )
                                _child_correctness = (
                                    child_program.metrics.get("correctness")
                                    if child_program.metrics else None
                                )
                                delta = self.adaptive_controller.update_state(
                                    effective_island,
                                    add_result.moqd_before,
                                    add_result.moqd_after,
                                    parent_id=result.parent_id,
                                    partner_id=result.crossover_partner_id,
                                    # Mode + donor passthrough for the
                                    # donor-accounting branch. Only
                                    # ``crossover_explore`` results trip
                                    # the donor's R_donor/n_donor update.
                                    mode=result.mode_name,
                                    donor_island_idx=result.crossover_donor_island,
                                    child_cost=_child_cost,
                                    child_correctness=_child_correctness,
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
                                # Record improvement for meta-guidance.
                                # ``delta`` here is the relative MOQD-score gain
                                # returned by ``update_state`` — same number the
                                # controller used to update G_t / R_t.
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
                                            delta,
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
                                        moqd_delta=delta,
                                        changes_description=child_program.changes_description,
                                        iteration=completed_iteration,
                                        parent_metrics=parent_prog.metrics,
                                        child_metrics=child_program.metrics,
                                        llm_reflection=llm_reflection,
                                    )

                                    # Skill-memory curator dispatch.
                                    # Fires only on a child that beats
                                    # the parent's execution_time_ms by
                                    # at least ``min_improvement_pct``.
                                    # Non-blocking: spawns a daemon
                                    # thread, never joins.
                                    if self._skill_curator is not None:
                                        try:
                                            parent_t = (
                                                parent_prog.metrics.get(
                                                    "robust_execution_time_ms"
                                                )
                                                or parent_prog.metrics.get(
                                                    "execution_time_ms"
                                                )
                                            )
                                            child_t = (
                                                child_program.metrics.get(
                                                    "robust_execution_time_ms"
                                                )
                                                or child_program.metrics.get(
                                                    "execution_time_ms"
                                                )
                                            )
                                            reflection_text = None
                                            if llm_reflection is not None:
                                                to_hint = getattr(llm_reflection, "to_hint", None)
                                                reflection_text = (
                                                    to_hint() if callable(to_hint)
                                                    else str(llm_reflection)
                                                )
                                            self._skill_curator.maybe_curate_async(
                                                benchmark_name=self._benchmark_name,
                                                parent_code=parent_prog.code,
                                                child_code=child_program.code,
                                                parent_execution_time_ms=float(parent_t)
                                                if parent_t is not None else 0.0,
                                                child_execution_time_ms=float(child_t)
                                                if child_t is not None else 0.0,
                                                iteration=completed_iteration,
                                                reflection_text=reflection_text,
                                            )
                                        except Exception as exc:  # noqa: BLE001
                                            logger.debug(
                                                "skill_memory: curator dispatch failed %r",
                                                exc,
                                            )

                            # Check for new best
                            if self.database.best_program_id == child_program.id:
                                logger.info(
                                    f"🌟 New best solution found at iteration {completed_iteration}: "
                                    f"{child_program.id}"
                                )

                            # Reset reflection window periodically
                            if (
                                self.reflection_engine
                                and self.adaptive_controller
                                and completed_iteration > 0
                                and completed_iteration % self.adaptive_controller.config.meta_pattern_window == 0
                            ):
                                self.reflection_engine.reset_window(completed_iteration)
                                # Curator shares the same window so
                                # rate-limiting is consistent with the
                                # rest of the meta-guidance plumbing.
                                if self._skill_curator is not None:
                                    self._skill_curator.reset_window(completed_iteration)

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

                            # Check early stopping — MOQD plateau. We use the
                            # bracketing snapshot already attached to add_result
                            # so the signal is exactly the one the controller
                            # consumes.
                            #
                            # IMPORTANT: this block is nested inside
                            # ``if add_result.accepted:`` so it ONLY runs on
                            # correct children that reached the evolutionary
                            # pool. Diagnostic-only failures and
                            # duplicate-hash rejects never touch the plateau
                            # counter — they are not "tried and failed to
                            # improve", they are "didn't get to try".
                            #
                            # ``self.early_stopping_triggered`` is checked by
                            # the outer ``while`` loop, so we just set the
                            # flag here and let the next loop iteration exit
                            # naturally — no need to break out of the
                            # per-candidate ``for`` loop.
                            if early_stopping_enabled:
                                # Same helper as the adaptive update so
                                # both signals stay in lock-step.
                                _eps_es = (
                                    self.adaptive_controller.config.epsilon
                                    if self.adaptive_controller else 1e-8
                                )
                                moqd_delta = relative_moqd_delta(
                                    add_result.moqd_before,
                                    add_result.moqd_after,
                                    _eps_es,
                                )
                                if abs(moqd_delta) < self.config.convergence_threshold:
                                    iterations_below_eps += 1
                                    logger.debug(
                                        f"MOQD plateau: {iterations_below_eps}/"
                                        f"{self.config.early_stopping_patience} "
                                        f"(delta={moqd_delta:.6f})"
                                    )
                                else:
                                    iterations_below_eps = 0
                                    logger.debug(
                                        f"MOQD gain {moqd_delta:+.6f} reset plateau counter"
                                    )

                                if iterations_below_eps >= self.config.early_stopping_patience:
                                    self.early_stopping_triggered = True
                                    logger.info(
                                        f"🛑 Early stopping triggered at iteration {completed_iteration}: "
                                        f"MOQD score plateau for {iterations_below_eps} iterations "
                                        f"(score={moqd_after:.4f}, threshold={self.config.convergence_threshold})"
                                    )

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
                # Cancel the future to clean up the process.
                # Note: ``Future.cancel`` only succeeds if the task is
                # still queued — once it's running inside a worker
                # there is no clean way to interrupt it. The worker
                # may continue burning CPU until its own timeouts
                # fire. ``max_tasks_per_child`` recycling is the
                # backstop that eventually frees stuck workers.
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

            # Remove completed iteration from island tracking — needed
            # so the round-robin fallback below can correctly count
            # how many in-flight iterations each island has.
            for island_id, iteration_list in island_pending.items():
                if completed_iteration in iteration_list:
                    iteration_list.remove(completed_iteration)
                    break

            # Submit next iteration — UCB island selection or round-robin fallback.
            # We refill the pool one task at a time (one in, one out)
            # to keep ``num_workers * 2`` futures flowing. Skipped on
            # shutdown so we drain rather than refill.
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
                            self.database.island_cell_hvs.append({})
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
                                # New island starts with zeroed adaptive state
                                # (G_t / R_t / V_t / n_k all 0); the next
                                # accepted child on this island bootstraps
                                # ``moqd_before`` from the database snapshot.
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

        # Handle shutdown.
        # Best-effort cancel on every still-pending future. As above,
        # this only stops queued tasks; running ones keep going until
        # they hit their own timeout or finish.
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

    def _generate_breakthrough_guidance(self, iteration: int) -> Optional[str]:
        """Generate LLM-based breakthrough guidance when search is stagnant.

        Calls the evaluator LLM with guidance_system_message + guidance_user
        templates, parses the JSON response, and formats each idea into the
        breakthrough_guidance template.  Result is cached until the next
        meta_pattern_window boundary.

        Note (concurrency): runs in MAIN PROCESS (this controller's
        coroutine). The LLM call itself uses ``asyncio.run`` —
        nesting an event loop inside an already-running asyncio
        context. That works here only because Python allows
        ``asyncio.run`` from a *blocking* method as long as no outer
        loop is currently running on this thread. The dispatch loop
        is awaiting at this point, but the call is synchronous, so
        the outer loop is parked.

        Args:
            iteration: Current iteration counter — used both for
                rate-limiting (one call per ``meta_pattern_window``)
                and for cache invalidation.

        Returns:
            A pre-formatted guidance string suitable for embedding
            into the worker's prompt, or ``None`` if the LLM call
            failed / templates missing / no best program yet.

        Called by:
            :meth:`_submit_iteration` when
            ``adaptive_controller.check_global_stagnation()`` fires.

        Calls:
            :class:`LLMEnsemble.generate_with_context` (sync via
            ``asyncio.run``), template manager.
        """
        if not self._guidance_llm or not self._guidance_templates:
            logger.info(
                "Breakthrough guidance skipped | iteration=%d reason=engine_or_templates_missing",
                iteration,
            )
            return None

        # Rate-limit: one guidance call per meta_pattern_window
        window = self.adaptive_controller.config.meta_pattern_window
        if iteration - self._guidance_iteration < window:
            logger.info(
                "Breakthrough guidance cache_hit | iteration=%d last_call_iter=%d window=%d cached_len=%d",
                iteration, self._guidance_iteration, window,
                len(self._cached_guidance) if self._cached_guidance else 0,
            )
            return self._cached_guidance

        # Need guidance_system_message and guidance_user templates
        try:
            sys_msg = self._guidance_templates.get_template("guidance_system_message")
            user_tmpl = self._guidance_templates.get_template("guidance_user")
            bt_tmpl = self._guidance_templates.get_template("breakthrough_guidance")
        except ValueError:
            logger.warning(
                "Breakthrough guidance skipped | iteration=%d reason=templates_unavailable",
                iteration,
            )
            return None

        # Build user prompt with current best and recent failures
        best = self.database.get_best_program()
        if not best:
            logger.info(
                "Breakthrough guidance skipped | iteration=%d reason=no_best_program",
                iteration,
            )
            return None

        logger.info(
            "Breakthrough guidance attempt | iteration=%d window=%d best_id=%s",
            iteration, window, best.id,
        )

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

        # Call evaluator LLM. ``_submit_iteration`` runs inside the
        # controller's coroutine, so a plain ``asyncio.run`` would raise
        # "asyncio.run() cannot be called from a running event loop".
        # Mirror the reflection/stagnation sync wrappers: detect a running
        # loop and, when present, dispatch the coroutine on a worker
        # thread with a fresh loop.
        import asyncio
        import json as _json

        def _coro_factory():
            return self._guidance_llm.generate_with_context(
                system_message=sys_msg,
                messages=[{"role": "user", "content": user_prompt}],
                temperature=0.4,
                max_tokens=1000,
            )

        try:
            try:
                asyncio.get_running_loop()
                running_in_loop = True
            except RuntimeError:
                running_in_loop = False

            if running_in_loop:
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(asyncio.run, _coro_factory())
                    response = future.result(timeout=120.0)
            else:
                response = asyncio.run(_coro_factory())
        except Exception as exc:
            logger.warning("Guidance LLM call failed: %s", exc)
            return None

        if not response:
            return None

        # Parse JSON array from response. Strip common LLM scaffolding
        # (markdown code fences, ```json prefixes) before searching for
        # the array brackets — the regex below is permissive but breaks
        # on responses where the model wraps the JSON in fenced code.
        import re

        cleaned = response.strip()
        # Remove leading/trailing triple-backtick fences (with or without
        # a ``json`` language tag).
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        ideas = None

        # Try 1: complete JSON array.
        json_match = re.search(r"\[[\s\S]*\]", cleaned)
        if json_match:
            try:
                ideas = _json.loads(json_match.group())
            except _json.JSONDecodeError:
                pass

        # Try 2: truncated array (response cut off before closing ]).
        # Find the opening bracket, then close after the last complete object.
        if ideas is None:
            bracket_start = cleaned.find("[")
            if bracket_start != -1:
                partial = cleaned[bracket_start:]
                last_close = partial.rfind("}")
                if last_close != -1:
                    candidate = partial[: last_close + 1] + "]"
                    try:
                        ideas = _json.loads(candidate)
                        logger.info(
                            "Guidance JSON repaired from truncated array | iteration=%d ideas=%d",
                            iteration, len(ideas),
                        )
                    except _json.JSONDecodeError:
                        pass

        if ideas is None:
            preview = response.strip().replace("\n", " | ")[:300]
            logger.warning(
                "Guidance response did not contain a parseable JSON array | preview=%r",
                preview,
            )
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
        ``spawn_island`` adds new islands dynamically).

        Note (concurrency): runs in MAIN PROCESS. List-append is
        single-threaded here.

        Args:
            island_idx: Island index to ensure exists.

        Returns:
            None.

        Called by:
            :meth:`_record_mutation_for_diagnosis`,
            :meth:`_record_trajectory_point`,
            :meth:`_maybe_fire_stagnation_diagnosis`,
            and the island-spawn branch of :meth:`run_evolution`.

        Calls:
            Nothing.
        """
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
        moqd_delta: float = 0.0,
    ) -> None:
        """Append one (parent_ops, child_ops, moqd_delta) triple to the
        per-island ring buffer. Silently ignores missing parent or op-counts —
        the diagnosis prompt tolerates partial history.

        ``moqd_delta`` is the relative MOQD-score change produced by this
        child's archive insertion (computed by the caller from the
        ``AddProgramResult`` snapshot). It is the magnitude signal the
        diagnosis LLM sees.

        Note (concurrency): runs in MAIN PROCESS, called once per
        accepted iteration. Mutates the ring-buffer in place — safe
        because the dispatch coroutine is single-threaded.

        Args:
            island_idx: Island the iteration belongs to.
            parent_id: Parent program id; ``None`` is tolerated.
            child_metrics: Metrics dict from the child program.
            iteration: Iteration counter.
            moqd_delta: Relative MOQD-score change.

        Returns:
            None. Mutates ``self._recent_mutations_per_island``.

        Called by:
            :meth:`run_evolution` after every accepted child.

        Calls:
            :meth:`_ensure_island_tracking`.
        """
        if island_idx < 0:
            return
        self._ensure_island_tracking(island_idx)
        parent_ops: Dict[str, int] = {}
        if parent_id and parent_id in self.database.programs:
            p = self.database.programs[parent_id]
            parent_ops = dict(p.metrics.get("operation_counts") or {})
        child_ops = dict(child_metrics.get("operation_counts") or {})

        entry = {
            "iteration": iteration,
            "parent_ops": parent_ops,
            "child_ops": child_ops,
            "moqd_delta": moqd_delta,
        }
        buf = self._recent_mutations_per_island[island_idx]
        buf.append(entry)
        # Trim from the front to maintain ring-buffer semantics.
        # Using ``del buf[: N]`` is O(N) but ``N`` is bounded by 60
        # so this is fine in practice.
        if len(buf) > self._recent_mutations_ring_size:
            del buf[: len(buf) - self._recent_mutations_ring_size]

    def _record_trajectory_point(self, island_idx: int) -> None:
        """Append the current global MOQD score to the trajectory ring.

        The ring is per-island for backwards compatibility with the
        stagnation-diagnosis prompt schema, but every slot stores the
        global MOQD-score snapshot at the time of that island's iteration
        tick. A flat trajectory means the score is not growing — i.e. no
        Pareto / coverage progress.

        Note (concurrency): runs in MAIN PROCESS.

        Args:
            island_idx: Island index whose trajectory ring to update.

        Returns:
            None. Mutates ``self._score_trajectory_per_island``.

        Called by:
            :meth:`run_evolution` after every accepted child.

        Calls:
            :meth:`_ensure_island_tracking`.
        """
        if island_idx < 0 or not self.adaptive_controller:
            return
        self._ensure_island_tracking(island_idx)
        buf = self._score_trajectory_per_island[island_idx]
        buf.append(float(self.database.moqd_score))
        if len(buf) > self._trajectory_ring_size:
            del buf[: len(buf) - self._trajectory_ring_size]

    def _get_island_best_metrics(self, island_idx: int) -> Dict[str, Any]:
        """Return the metrics dict of the current island-best program, or {}.

        Note (concurrency): runs in MAIN PROCESS. Returns a copy of
        the metrics dict so callers can't accidentally mutate
        database state.

        Args:
            island_idx: Island index to query.

        Returns:
            Dict[str, Any]: Metrics of the island-best program; empty
            dict when the island has no best yet or has been spawned
            but not yet seeded.

        Called by:
            :meth:`_maybe_fire_stagnation_diagnosis`,
            :meth:`_select_break_basin_donor`.

        Calls:
            Nothing.
        """
        if island_idx >= len(self.database.island_best_programs):
            return {}
        best_id = self.database.island_best_programs[island_idx]
        if not best_id or best_id not in self.database.programs:
            return {}
        return dict(self.database.programs[best_id].metrics)

    def _get_island_archive_metrics(
        self, island_idx: int, k: int
    ) -> List[Dict[str, Any]]:
        """Return the top-k archive members' metrics for ``island_idx`` (best first).

        Note (concurrency): runs in MAIN PROCESS.

        Args:
            island_idx: Island index to query.
            k: Maximum number of metrics dicts to return.

        Returns:
            List of metric dicts in Pareto+crowding-distance order
            (best front first), capped at ``k``.

        Called by:
            :meth:`_maybe_fire_stagnation_diagnosis`.

        Calls:
            :func:`pareto_crowding_sort`.
        """
        if island_idx >= len(self.database.islands):
            return []
        ids = list(self.database.islands[island_idx])
        programs = [
            self.database.programs[pid] for pid in ids if pid in self.database.programs
        ]
        programs = pareto_crowding_sort(programs, self.database.config.objectives)
        return [dict(p.metrics) for p in programs[:k]]

    def _maybe_fire_stagnation_diagnosis(
        self, island_idx: int, iteration: int
    ) -> None:
        """Build the diagnosis context, fire one LLM call, and open a
        break_basin window on success. Never raises — failures are logged
        and the trigger is deferred to the next eligible iteration (the
        stagnation counter keeps rising, so a subsequent call will retry).

        Note (concurrency): runs in MAIN PROCESS. The LLM call is
        synchronous (``diagnose_sync``) — that means it blocks the
        dispatch loop. Worker iterations already in flight continue,
        but no new ones submit until this returns.

        Args:
            island_idx: Island whose stagnation we're diagnosing.
            iteration: Current iteration counter (for logging).

        Returns:
            None. On success calls
            ``adaptive_controller.begin_break_basin`` which flips the
            island into break_basin mode for the next K iterations.

        Called by:
            :meth:`run_evolution` when
            ``adaptive_controller.should_trigger_stagnation_diagnosis``
            returns True.

        Calls:
            :meth:`_get_island_best_metrics`,
            :meth:`_get_island_archive_metrics`,
            :class:`StagnationDiagnosisEngine.diagnose_sync`,
            :meth:`AdaptiveController.begin_break_basin`.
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

        Note (concurrency): runs in MAIN PROCESS, called from
        :meth:`_submit_iteration` before each break_basin task is
        dispatched. Donor selection happens at submit-time (not at
        diagnosis-time) so the donor reflects the current archive
        state.

        Args:
            island_idx: Island for which to pick a donor.

        Returns:
            The selected donor :class:`Program`, or ``None`` if no
            suitable candidate exists. ``None`` causes the caller to
            fall back to a standard rewrite.

        Called by:
            :meth:`_submit_iteration` (break_basin branch).

        Calls:
            :func:`max_min_structural_selection`,
            :meth:`_get_island_best_metrics`.
        """
        from fhe_evolve.utils.code_utils import max_min_structural_selection

        best_metrics = self._get_island_best_metrics(island_idx)
        if not best_metrics:
            return None

        candidates: List[Tuple[str, Dict[str, Any]]] = []
        for pid, prog in self.database.programs.items():
            if pid not in self.database.archive:
                continue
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

    def _submit_iteration(
        self, iteration: int, island_id: Optional[int] = None
    ) -> Optional[Future]:
        """Submit an iteration to the process pool, optionally pinned to a specific island.

        This is the *bridge* between the main-process adaptive logic
        and the worker-process mutation pipeline. It:

        1. Asks the adaptive controller for per-iteration parameters
           (temperature, mutation mode, crossover flag, retry budget).
        2. Resolves break_basin donor selection if applicable.
        3. Samples a parent (and optional crossover partner) from the
           target island.
        4. Builds the database snapshot (the single largest piece of
           per-iteration overhead).
        5. Pickles snapshot + adaptive_params + parent_id into a
           ProcessPoolExecutor task and returns the Future.

        Note (concurrency): runs in MAIN PROCESS, on the dispatch
        coroutine. ``self.executor.submit`` is non-blocking — it
        merely enqueues the task. The pickling itself is synchronous
        and dominates the cost.

        Pickling note: the snapshot dict assembled here is what
        crosses the process boundary. It must contain only picklable
        primitives — see the ``adaptive_params`` builders below for
        the exact shape.

        Args:
            iteration: Iteration counter to attach to the result.
            island_id: Specific island to draw the parent from. When
                ``None`` we fall back to ``database.current_island``
                (legacy path).

        Returns:
            A :class:`Future` for the in-flight task, or ``None`` if
            submission failed (logged but not raised).

        Called by:
            :meth:`run_evolution` (initial seed loop AND per-completion
            refill).

        Calls:
            :class:`AdaptiveController` methods,
            :meth:`_select_break_basin_donor`,
            ``database.sample_from_island`` /
            ``database.sample_crossover_partner``,
            :meth:`_create_database_snapshot`,
            ``self.executor.submit``.
        """
        try:
            # Use specified island or current island
            target_island = island_id if island_id is not None else self.database.current_island

            # Adaptive parameters for the worker
            adaptive_params = {}
            is_crossover = False
            crossover_parent2 = None

            if self.adaptive_controller:
                ac = self.adaptive_controller

                # ``compute_adaptive_temperature`` and ``compute_alpha``
                # both internally refresh I_t from g_t before reading it,
                # so no separate ``compute_exploration_intensity`` call
                # is needed here — the values are always current.
                temperature = ac.compute_adaptive_temperature(target_island)

                # Phase 2: break_basin suppresses the crossover coin-flip. We want
                # the entire break_basin window to use the anti-anchoring prompt,
                # not to occasionally bounce back into a parent-anchored crossover.
                in_break_basin = ac.in_break_basin(target_island)

                # Single-shot mode selection: ``select_mode`` returns one of
                # ``exploit`` / ``crossover_exploit`` / ``explore`` /
                # ``crossover_explore`` weighted by α. Crossover dominates
                # the explore regime by design. Disabled during break_basin —
                # that window owns the prompt path end-to-end.
                if in_break_basin:
                    mode_name = "exploit"  # nominal — break_basin overrides everything
                    is_crossover = False
                else:
                    mode_name = ac.select_mode(target_island)
                    is_crossover = mode_name.startswith("crossover_")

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

                # Breakthrough guidance on global stagnation, gated on
                # ``adaptive.guidance_enabled`` so ablations can disable
                # the global-reframe call without touching the per-island
                # stagnation diagnosis (which has its own independent
                # ``stagnation_diagnosis_enabled`` toggle).
                guidance_text = ""
                if (
                    getattr(ac.config, "guidance_enabled", True)
                    and ac.check_global_stagnation()
                ):
                    guidance_text = self._generate_breakthrough_guidance(iteration) or ""

                # N-candidates fan-out — exploit-leaning islands collapse to
                # 1, explore-leaning fan out toward ``n_candidates_max``.
                n_candidates = ac.compute_n_candidates(target_island)

                adaptive_params = {
                    "temperature_override": temperature,
                    "evaluation_feedback": eval_feedback,
                    "meta_hints": meta_hints,
                    "is_crossover": is_crossover,
                    "max_retries": ac.config.max_retries_on_parse_fail,
                    "mode_name": mode_name,
                    "guidance_text": guidance_text,
                    "n_candidates": n_candidates,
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
                mode_name = None
                in_break_basin = False

            # Sample parent + (optional) crossover partner. Crossover
            # caps inspirations at 2 per the spec — the second parent
            # already provides structural diversity in the prompt.
            # Both branches eventually populate ``parent`` and
            # ``inspirations``; only the crossover branch additionally
            # samples a second parent. Alpha is the single control
            # signal — read by the database via the wired-in adaptive
            # controller.
            if is_crossover:
                base_n = self.config.prompt.num_top_programs
                num_inspirations = min(base_n, 2)
                parent, inspirations = self.database.sample_from_island(
                    island_id=target_island,
                    num_inspirations=num_inspirations,
                    adaptive_controller=self.adaptive_controller,
                )
                alpha = self.adaptive_controller.compute_alpha(target_island)
                basin = [
                    p for p in inspirations if p.id != parent.id
                ]
                # ``sample_crossover_partner`` now returns
                # ``(P2, donor_island_idx)`` or ``None``. ``donor_island_idx``
                # equals ``target_island`` for crossover_exploit (P2 is on
                # the same island as P1) and an actual donor for
                # crossover_explore. Captured here so it can flow through
                # the snapshot to the worker AND back into ``update_state``
                # at result-handling time for donor accounting.
                crossover_partner_result = self.database.sample_crossover_partner(
                    island_idx=target_island,
                    parent1=parent,
                    alpha=alpha,
                    basin=basin,
                )
                if crossover_partner_result is None:
                    # Defensive downgrade: ``select_mode``'s availability
                    # gating should have prevented this branch, but if a
                    # future bug lets it slip through we want a loud,
                    # actionable error rather than silent telemetry rot.
                    # Without this fix, ``mode_name`` would still flow
                    # through as ``crossover_*`` even with no P2,
                    # mislabelling traces and checkpoints.
                    if mode_name == "crossover_exploit":
                        logger.error(
                            "crossover_exploit selected but no partner available "
                            "on island %d; downgrading this iteration to exploit "
                            "(select_mode availability gating may be stale).",
                            target_island,
                        )
                        mode_name = "exploit"
                    elif mode_name == "crossover_explore":
                        logger.error(
                            "crossover_explore selected but no donor available "
                            "for island %d; downgrading this iteration to explore "
                            "(select_mode availability gating may be stale).",
                            target_island,
                        )
                        mode_name = "explore"
                    is_crossover = False
                    crossover_parent2 = None
                    crossover_donor_island = None
                    # Update params so the worker also sees the downgrade
                    # — without this the worker still sees
                    # ``is_crossover=True`` from earlier and may build a
                    # crossover-flavoured prompt with no P2 attached.
                    adaptive_params["is_crossover"] = False
                    adaptive_params["mode_name"] = mode_name
                else:
                    crossover_parent2, crossover_donor_island = crossover_partner_result
                adaptive_params["crossover_parent_id"] = (
                    crossover_parent2.id if crossover_parent2 else None
                )
                adaptive_params["crossover_donor_island"] = crossover_donor_island
            else:
                parent, inspirations = self.database.sample_from_island(
                    island_id=target_island,
                    num_inspirations=self.config.prompt.num_top_programs,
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
                "Submitting iteration | iteration=%d target_island=%s parent=%s parent_island=%s inspirations=%d island_population=%d total_programs=%d mutation=%s n_candidates=%s",
                iteration,
                target_island,
                parent.id,
                parent_island,
                len(inspiration_ids),
                len(self.database.islands[target_island]) if target_island < len(self.database.islands) else 0,
                len(self.database.programs),
                mutation_type,
                adaptive_params.get("n_candidates", 1),
            )

            # Create database snapshot — this is what gets pickled
            # and sent to the worker. We add ``sampling_island`` and
            # ``adaptive_params`` here (not inside
            # ``_create_database_snapshot``) because those are
            # Skill-memory context (post-parent so we can ask the
            # gate about the actual parent code). The helper returns
            # ``""`` whenever the subsystem is disabled, the gate
            # decides no context is needed, the gate times out, or
            # any unexpected error occurs — every failure mode is
            # fail-open at the empty-string level. We append the
            # block to the existing ``guidance_text`` so prompts pick
            # up both the breakthrough hints and the memory block via
            # the standard ``guidance_section`` slot.
            if (
                self._skill_loader is not None
                and self._skill_curator is not None
                and getattr(self.config, "skill_memory", None) is not None
                and self.config.skill_memory.enabled
            ):
                try:
                    from fhe_evolve.skill_memory import build_context_sync

                    stagn = (
                        self.adaptive_controller.islands[target_island].iterations_since_improvement
                        if (
                            self.adaptive_controller
                            and 0 <= target_island < len(self.adaptive_controller.islands)
                        )
                        else 0
                    )
                    skill_context = build_context_sync(
                        self.config.skill_memory,
                        self._skill_loader,
                        benchmark_name=self._benchmark_name,
                        parent_code=parent.code,
                        iteration=iteration,
                        stagnation_count=stagn,
                    )
                    if skill_context:
                        existing = adaptive_params.get("guidance_text", "") or ""
                        adaptive_params["guidance_text"] = (
                            f"{existing}\n\n{skill_context}".strip()
                            if existing else skill_context
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("skill_memory: context build failed %r", exc)

            # per-submission, not per-database.
            db_snapshot = self._create_database_snapshot()
            db_snapshot["sampling_island"] = target_island
            db_snapshot["adaptive_params"] = adaptive_params

            # Submit to process pool — this serialises (pickles) the
            # entire ``(_run_iteration_worker, args)`` tuple and
            # writes it to the executor's input queue. Returns
            # immediately with a Future; the worker will deserialise
            # and execute it on its own time.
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
                "alpha": (
                    self.adaptive_controller.compute_alpha(target_island)
                    if self.adaptive_controller else None
                ),
                "temperature": adaptive_params.get("temperature_override") if adaptive_params else None,
                "mode_context": mode_name if self.adaptive_controller else None,
            }

            return future

        except Exception as e:
            # Submission failures (pickling errors, sampling errors,
            # database access errors) are logged-and-swallowed so a
            # single bad iteration doesn't kill the whole run. The
            # caller treats ``None`` as "skip this iteration".
            logger.error("Error submitting iteration %d: %s", iteration, e)
            return None
