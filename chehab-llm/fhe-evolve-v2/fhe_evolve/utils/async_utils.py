"""
Async utilities for FHE-Evolve.

Module purpose
==============
This module is a small, focused toolkit of asyncio helpers that the rest of
FHE-Evolve uses to keep the evolutionary loop responsive while talking to slow
or unreliable external resources — namely:

* The LLM API (``fhe_evolve.llm.openai``) — high-latency, occasionally rate-
  limited or transient-erroring HTTP calls. We wrap these in retry/timeout
  logic so a single bad response does not stall the whole generation.
* The veclang / FHE evaluator scripts (``fhe_evolve.evaluator``) — *synchronous*
  Python (and sometimes subprocess) work that we want to fan out across many
  programs concurrently without blocking the event loop. We push them into a
  thread executor via :func:`run_in_executor` / :func:`run_sync_with_timeout`
  and bound the parallelism with :class:`TaskPool` /
  :func:`gather_with_concurrency`.

Algorithmic role
----------------
FHE-Evolve runs a population-based evolutionary loop where every iteration
spawns N child evaluations and M LLM mutations. The throughput of the whole
system is dominated by these two I/O-bound steps. The helpers here are how the
controller turns "do all of these in parallel" into a bounded, timeout-safe,
retry-aware operation that never deadlocks the event loop and never silently
hangs on a stuck network call.

Public API
----------
* :func:`run_in_executor` — decorator that promotes a sync function to async
  via the default thread executor.
* :func:`run_with_timeout` — run a coroutine with a hard wall-clock cap.
* :func:`run_sync_with_timeout` — run a sync function in a thread executor
  with a hard wall-clock cap.
* :func:`gather_with_concurrency` — :func:`asyncio.gather` with a semaphore.
* :func:`retry_async` — exponential-backoff retry wrapper.
* :class:`TaskPool` — bounded asyncio task pool (semaphore + tracking).

Used by
-------
* ``fhe_evolve.evaluator``      — :class:`TaskPool` for parallel evaluations.
* ``fhe_evolve.controller``     — pool + concurrency limits during evolve loop.
* ``fhe_evolve.llm.openai``     — wraps SDK calls in :func:`run_in_executor`.
* ``fhe_evolve.utils.__init__`` — re-exports the public API.
"""

import asyncio
import functools
import logging
import time
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union

# Module-level logger. All retry/timeout warnings flow through here so that a
# top-level logging config controls verbosity (we do NOT print to stdout).
logger = logging.getLogger(__name__)

# Generic type variable kept for forward-compat — currently unused by the
# helpers below, but reserved so that future typed wrappers can preserve the
# concrete return type of the wrapped coroutine.
T = TypeVar("T")


def run_in_executor(f: Callable) -> Callable:
    """Decorator that turns a sync function into an awaitable coroutine.

    The wrapped call is dispatched to the running event loop's *default*
    thread-pool executor (the same one used by ``loop.run_in_executor(None,
    ...)``). This is the canonical way to call blocking code from an async
    context without freezing the event loop — the caller awaits while the
    blocking work runs on a worker thread.

    The decorator preserves ``functools.wraps`` metadata so introspection,
    logging, and tracing keep the original function name/docstring.

    Args:
        f: A synchronous callable to be promoted to an async coroutine
           function. May accept any positional and keyword arguments.

    Returns:
        An ``async def`` wrapper. Invoking ``await wrapper(*args, **kwargs)``
        runs ``f(*args, **kwargs)`` in the default executor and yields its
        return value.

    Raises:
        Whatever ``f`` raises will propagate through the executor and out of
        the awaited coroutine unchanged.

    Called by:
        * Indirectly through :func:`run_sync_with_timeout` (which inlines the
          equivalent ``loop.run_in_executor`` call).
        * Tests in ``tests/test_artifacts_integration.py`` reference this
          symbol when patching the evaluator (see lines 182-206 there).
        * Re-exported by :mod:`fhe_evolve.utils` for downstream callers.

    Calls:
        * :func:`asyncio.get_event_loop` — fetches the currently running
          event loop.
        * ``loop.run_in_executor`` with executor=None — uses the loop's
          default :class:`concurrent.futures.ThreadPoolExecutor`.
        * :func:`functools.partial` — binds args/kwargs into a 0-arg callable
          (executor expects no-arg work).
    """

    @functools.wraps(f)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        # Get the current loop — using get_event_loop() (not
        # get_running_loop()) for compatibility with older callers that may
        # run this decorator on threads that don't yet have a loop attached.
        loop = asyncio.get_event_loop()
        # functools.partial captures positional + keyword args into a single
        # zero-arg callable, which is what run_in_executor expects.
        return await loop.run_in_executor(None, functools.partial(f, *args, **kwargs))

    return wrapper


async def run_with_timeout(
    coro: Callable, timeout: float, *args: Any, timeout_error_value: Any = None, **kwargs: Any
) -> Any:
    """Run an async ``coro`` with a hard timeout, returning a sentinel on expiry.

    This is the *swallow-and-replace* timeout pattern: instead of letting an
    :class:`asyncio.TimeoutError` propagate, we catch it and return a
    well-formed sentinel value so downstream code (e.g. the evaluator's
    metrics aggregation) can treat a stuck call as "this candidate scored
    badly" without special-casing exceptions in every caller.

    Policy notes:
        * Default timeout sentinel is ``{"error": 0.0, "timeout": True}``
          which mirrors the dict shape that evaluators return on a graceful
          failure — keeping the call site uniform.
        * Non-timeout exceptions are NOT caught here; they propagate as
          normal. Use :func:`retry_async` if retry semantics are needed.

    Args:
        coro: An async coroutine function (NOT an already-awaited coroutine
            object). It will be invoked as ``coro(*args, **kwargs)`` inside
            the timeout context.
        timeout: Wall-clock seconds before the call is cancelled.
        *args: Positional args forwarded to ``coro``.
        timeout_error_value: Value to return when the timeout fires. If
            ``None`` (the default), uses ``{"error": 0.0, "timeout": True}``.
        **kwargs: Keyword args forwarded to ``coro``.

    Returns:
        Whatever ``coro`` returned, or ``timeout_error_value`` on timeout.

    Raises:
        Any exception raised inside ``coro`` other than
        :class:`asyncio.TimeoutError` will propagate.

    Called by:
        Currently no in-tree callers reference this helper directly; it is
        kept as part of the public utils API for future timeout-bounded LLM
        and evaluator wrappers. Re-exported through :mod:`fhe_evolve.utils`.

    Calls:
        * :func:`asyncio.wait_for` — the underlying timeout mechanism.
    """
    # Lazy default: avoid placing a mutable dict in the function signature
    # (which would be aliased across calls) by computing it on each call.
    if timeout_error_value is None:
        timeout_error_value = {"error": 0.0, "timeout": True}

    try:
        # asyncio.wait_for cancels the inner coroutine after `timeout` seconds
        # and re-raises asyncio.TimeoutError; we translate that into the
        # sentinel value below.
        return await asyncio.wait_for(coro(*args, **kwargs), timeout=timeout)
    except asyncio.TimeoutError:
        # Soft-fail: log and return sentinel rather than letting the timeout
        # bubble up. Callers receive a dict marker they can detect.
        logger.warning(f"Operation timed out after {timeout}s")
        return timeout_error_value


async def run_sync_with_timeout(
    func: Callable, timeout: float, *args: Any, timeout_error_value: Any = None, **kwargs: Any
) -> Any:
    """Run a *synchronous* ``func`` in a thread executor with a hard timeout.

    Same swallow-and-replace pattern as :func:`run_with_timeout` but for code
    that is not already a coroutine. Useful for evaluator scripts and CPU-
    bound helpers that we want to bound and parallelise without having to
    rewrite them as async.

    Caveat (Python's GIL): only one thread can execute Python bytecode at a
    time, so wrapping pure-Python work here gives concurrency benefits for
    *I/O-bound* synchronous code (subprocess calls, file I/O) but only modest
    speed-ups for CPU-bound code. Heavy-CPU evaluator work runs in subprocess
    workers (see ``process_parallel.py``), not here.

    Cancellation note: when :func:`asyncio.wait_for` cancels the future
    returned by ``loop.run_in_executor``, the *Python-level* await is
    cancelled, but the worker thread continues running ``func`` to completion
    (Python threads are not cancellable). The thread cannot block the event
    loop, but it keeps consuming a thread-pool slot until it returns.

    Args:
        func: A blocking synchronous callable.
        timeout: Wall-clock seconds before we stop waiting.
        *args: Forwarded to ``func``.
        timeout_error_value: Sentinel returned on expiry. Default
            ``{"error": 0.0, "timeout": True}``.
        **kwargs: Forwarded to ``func``.

    Returns:
        Result of ``func`` or ``timeout_error_value`` on timeout.

    Raises:
        Any exception raised inside ``func`` other than
        :class:`asyncio.TimeoutError` will propagate.

    Called by:
        No in-tree callers reference this helper directly; it is part of
        the public utils API for use by future timeout-bounded sync wrappers.

    Calls:
        * :func:`asyncio.get_event_loop`
        * ``loop.run_in_executor`` (default executor)
        * :func:`asyncio.wait_for`
    """
    # Same lazy-default trick as run_with_timeout — never share a mutable
    # default across invocations.
    if timeout_error_value is None:
        timeout_error_value = {"error": 0.0, "timeout": True}

    try:
        loop = asyncio.get_event_loop()
        # Schedule the blocking work on the default executor. `task` is a
        # concurrent.futures-style future wrapped as an awaitable.
        task = loop.run_in_executor(None, functools.partial(func, *args, **kwargs))
        # wait_for cancels the *await* on timeout (the underlying thread
        # continues running but its result is discarded).
        return await asyncio.wait_for(task, timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning(f"Sync operation timed out after {timeout}s")
        return timeout_error_value


async def gather_with_concurrency(
    n: int, *tasks: asyncio.Future, return_exceptions: bool = False
) -> List[Any]:
    """Bounded :func:`asyncio.gather` — at most ``n`` tasks run concurrently.

    Plain :func:`asyncio.gather` schedules every task immediately, which can
    overwhelm rate-limited APIs (LLM endpoints) or thrash the OS scheduler if
    we hand it 200 evaluator tasks at once. This helper wraps each task
    behind a single shared semaphore so only ``n`` are active at any time;
    the rest are queued by asyncio and start as slots free up.

    Result ordering: matches the input task order, exactly like
    :func:`asyncio.gather`.

    Args:
        n: Maximum number of tasks executing concurrently. Must be ≥ 1
            (``asyncio.Semaphore`` does not check, but ≤ 0 will deadlock).
        *tasks: Awaitables to run. Despite the parameter type-hint these may
            be coroutines, futures, or tasks — anything ``await`` accepts.
        return_exceptions: Forwarded to :func:`asyncio.gather`. If ``True``,
            exceptions are returned in-place rather than raised.

    Returns:
        A list of task results in the same order as the inputs (or exception
        instances if ``return_exceptions=True`` and the corresponding task
        raised).

    Raises:
        The first encountered exception when ``return_exceptions=False``.

    Called by:
        Documented as a key utility in ``fhe_evolve.utils.__init__`` and the
        controller. Re-exported through :mod:`fhe_evolve.utils`.

    Calls:
        * :class:`asyncio.Semaphore`
        * :func:`asyncio.gather`
    """
    # One semaphore shared across every wrapped task — this is what enforces
    # the "no more than n in flight" invariant.
    semaphore = asyncio.Semaphore(n)

    async def sem_task(task: asyncio.Future) -> Any:
        # `async with semaphore` blocks at the acquire-step until a slot is
        # free, so tasks queue here rather than starting concurrently.
        async with semaphore:
            return await task

    # Wrap each task in a semaphore-acquiring coroutine, then hand the whole
    # list to gather as a single batched await.
    return await asyncio.gather(
        *(sem_task(task) for task in tasks), return_exceptions=return_exceptions
    )


async def retry_async(
    coro: Callable,
    *args: Any,
    retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Union[Exception, tuple] = Exception,
    **kwargs: Any,
) -> Any:
    """Retry an async coroutine with exponential backoff.

    Retry policy
    ------------
    * Total attempts: ``retries + 1`` (the initial call plus ``retries``
      retries).
    * Sleep between attempts grows geometrically:
      ``delay``, ``delay*backoff``, ``delay*backoff^2``, …
    * With defaults (``retries=3``, ``delay=1.0``, ``backoff=2.0``) the gap
      schedule is ``1s → 2s → 4s`` (between 4 total attempts).
    * Only exceptions matching ``exceptions`` are retried; anything else
      propagates immediately.
    * After the final failure the *last* exception is re-raised so callers
      can inspect the root cause.

    No jitter is applied — if you call this from many parallel coroutines,
    consider adding jitter at the call site to avoid thundering-herd
    behaviour against rate-limited APIs.

    Args:
        coro: An async coroutine *function* (re-callable). It is invoked as
            ``coro(*args, **kwargs)`` on each attempt.
        *args: Forwarded positional args.
        retries: Maximum number of retries (NOT counting the initial call).
        delay: Seconds to wait before the first retry.
        backoff: Multiplier applied to ``delay`` after each failed attempt.
        exceptions: Exception type or tuple of types that triggers a retry.
            Defaults to :class:`Exception`, which catches everything except
            ``BaseException`` subclasses (``KeyboardInterrupt``, ``SystemExit``).
        **kwargs: Forwarded keyword args.

    Returns:
        Whatever ``coro`` returned on its first successful attempt.

    Raises:
        The last exception caught if all attempts fail.

    Called by:
        No direct in-tree callers at present; documented in the utils
        package init as the canonical retry helper for flaky LLM APIs and
        re-exported through :mod:`fhe_evolve.utils`.

    Calls:
        * :func:`asyncio.sleep` — async sleep between attempts (does not
          block the loop).
    """
    last_exception = None
    # Track the *current* delay locally so multiplying by `backoff` does not
    # mutate the caller's `delay` parameter.
    current_delay = delay

    # range(retries + 1) → indices 0..retries inclusive, i.e. one initial
    # attempt followed by `retries` retries.
    for i in range(retries + 1):
        try:
            return await coro(*args, **kwargs)
        except exceptions as e:
            last_exception = e
            if i < retries:
                # Still have retries left: log + sleep + grow delay.
                logger.warning(
                    f"Retry {i+1}/{retries} failed with {type(e).__name__}: {str(e)}. "
                    f"Retrying in {current_delay:.2f}s..."
                )
                await asyncio.sleep(current_delay)
                # Geometric growth; e.g. 1.0 → 2.0 → 4.0 with backoff=2.0.
                current_delay *= backoff
            else:
                # Last attempt failed — log at error level and fall through.
                logger.error(
                    f"All {retries+1} attempts failed. Last error: {type(e).__name__}: {str(e)}"
                )

    if last_exception:
        # Re-raise the most recent exception so the caller sees the cause.
        raise last_exception

    return None  # Should never reach here


class TaskPool:
    """A bounded asyncio task pool with tracking, lifecycle, and cancellation.

    A ``TaskPool`` combines two patterns the controller needs:

    1. *Bounded concurrency* — at most ``max_concurrency`` coroutines run
       inside :meth:`run` at the same time (semaphore-gated).
    2. *Task tracking* — :meth:`create_task` schedules a coroutine on the
       loop AND records the resulting :class:`asyncio.Task`, so the caller
       can later :meth:`wait_all` or :meth:`cancel_all` the whole batch.

    The :class:`asyncio.Semaphore` is created lazily (on first access via the
    :attr:`semaphore` property) so a ``TaskPool`` can be constructed at
    import-time / module-level — *before* an event loop exists — without
    erroring. Once instantiated lazily, the semaphore binds to the running
    loop on first use.

    Attributes:
        max_concurrency: Maximum tasks allowed in the critical section
            simultaneously.
        _semaphore: Backing semaphore; ``None`` until first access.
        tasks: Live list of currently-tracked :class:`asyncio.Task` objects.

    Used by:
        * :class:`fhe_evolve.evaluator.Evaluator` — instantiates a pool with
          ``max_concurrency=config.parallel_evaluations`` to bound concurrent
          program evaluations (see ``evaluator.py:45``).
        * Documented as the controller's primary fan-out mechanism in
          ``fhe_evolve/utils/__init__.py``.
    """

    def __init__(self, max_concurrency: int = 10):
        """Construct an empty pool with the given concurrency cap.

        Args:
            max_concurrency: Maximum number of coroutines that may execute
                concurrently inside :meth:`run`.
        """
        self.max_concurrency = max_concurrency
        # Defer semaphore creation: building it here would either need a
        # running loop or pin the pool to whatever loop happens to be current
        # at construction time. Both fragile.
        self._semaphore: Optional[asyncio.Semaphore] = None
        # Track in-flight tasks so wait_all / cancel_all can act on them.
        self.tasks: List[asyncio.Task] = []

    @property
    def semaphore(self) -> asyncio.Semaphore:
        """Lazy-initialised semaphore, created on first access."""
        # First access creates the semaphore against the current event loop.
        # Subsequent accesses return the cached instance.
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
        return self._semaphore

    async def run(self, coro: Callable, *args: Any, **kwargs: Any) -> Any:
        """Run ``coro`` inside the pool's concurrency limit.

        Acquires the pool's semaphore (blocking until a slot is free) and
        then awaits ``coro(*args, **kwargs)``.

        Args:
            coro: An async coroutine function.
            *args: Forwarded.
            **kwargs: Forwarded.

        Returns:
            Whatever ``coro`` returned.

        Raises:
            Whatever ``coro`` raised.

        Called by:
            * :meth:`TaskPool.create_task` (internally).
            * Direct callers may use this for back-pressure without lifecycle
              tracking.

        Calls:
            * The lazy :attr:`semaphore` property.
        """
        async with self.semaphore:
            return await coro(*args, **kwargs)

    def create_task(self, coro: Callable, *args: Any, **kwargs: Any) -> asyncio.Task:
        """Schedule a coroutine on the loop and track its task in the pool.

        Equivalent to :func:`asyncio.create_task` wrapped around :meth:`run`,
        with automatic deregistration once the task completes (via
        ``add_done_callback``).

        Args:
            coro: An async coroutine function.
            *args: Forwarded.
            **kwargs: Forwarded.

        Returns:
            The newly scheduled :class:`asyncio.Task`. Caller may await it
            individually or rely on :meth:`wait_all`.

        Called by:
            Internal users of :class:`TaskPool` that want fire-and-forget
            scheduling with a join point at the end (e.g. the evaluator).

        Calls:
            * :func:`asyncio.create_task`.
            * :meth:`TaskPool.run`.
        """
        # Wrap the coroutine in the semaphore-gated `run` and schedule it.
        task = asyncio.create_task(self.run(coro, *args, **kwargs))
        self.tasks.append(task)
        # Auto-clean up tracking when the task completes (success or failure).
        # NOTE: lambda closure captures `self.tasks`; remove() is safe because
        # the same task object is the one we appended.
        task.add_done_callback(lambda t: self.tasks.remove(t))
        return task

    async def wait_all(self) -> None:
        """Wait for every currently-tracked task to complete.

        Note: any task added *after* ``wait_all`` starts awaiting will not be
        included — this is a snapshot join, not a long-running drain loop.
        Exceptions raised by tasks propagate as-is (no ``return_exceptions``).
        """
        if self.tasks:
            # gather without return_exceptions: the first exception propagates
            # and any peers continue running until they finish on their own.
            await asyncio.gather(*self.tasks)

    async def cancel_all(self) -> None:
        """Request cancellation of every tracked task and await their exits.

        Sends ``Task.cancel()`` to each task (cooperative cancellation — the
        task receives a :class:`asyncio.CancelledError` at its next await
        point) and then gathers them with ``return_exceptions=True`` so that
        ``CancelledError`` instances do not bubble out of this method.
        """
        for task in self.tasks:
            task.cancel()

        if self.tasks:
            # return_exceptions=True so CancelledError from the just-cancelled
            # tasks does not propagate out of cancel_all itself.
            await asyncio.gather(*self.tasks, return_exceptions=True)
