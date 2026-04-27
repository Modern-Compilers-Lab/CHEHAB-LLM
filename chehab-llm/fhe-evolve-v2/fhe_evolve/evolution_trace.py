"""
Evolution trace logging for FHE-Evolve.

Captures state-action-reward transitions for RL training and analysis.

Overview
--------

This module is the **observability layer** of the FHE-Evolve evolutionary
compiler. It records, in a structured form, every parent->child mutation
event produced by the controller / process-parallel worker pool, along
with the LLM prompt that produced the child, the LLM's raw response, the
metric snapshots before and after, and any per-program changes
description metadata. The recorded traces drive three downstream uses:

1. **Debugging / replay** -- a developer can reconstruct any program's
   full lineage (parent chain back to the seed) and re-issue the same
   prompt / re-evaluate the same code.

2. **RL training** -- traces form ``(state, action, reward)`` tuples
   where state = parent metrics + parent code, action = prompt + LLM
   response, reward = ``improvement_delta`` on the Pareto-MOQD
   objectives (``raw_mul_depth``, ``raw_weighted_cost``).

3. **Visualization / analytics** -- the ``extract_full_lineage_traces``
   exporter walks the parent-child graph stored in checkpoints and
   produces a hierarchical view (lineage chains with intermediate
   improvements) suitable for post-hoc analysis dashboards.

Trace event semantics
---------------------

A trace event represents **one mutation step**: one parent program was
sampled, one prompt was issued to the LLM, one child program was
synthesized, one evaluation was performed. The event's
``improvement_delta`` is computed inline from the parent and child
metrics dicts (``calculate_improvement``). The ``EvolutionTracer`` tracks
running statistics so the controller can log "improvement rate" at the
end of a run.

File format
-----------

Three on-disk formats are supported (see
``fhe_evolve.utils.trace_export_utils`` for the full schema):

- ``"jsonl"`` (default, streaming): one JSON object per line, optionally
  gzip-compressed. Append-only -- safe across crashes.
- ``"json"`` (atomic): single document with metadata envelope, written
  at run end.
- ``"hdf5"`` (binary): hierarchical, written at run end. Requires h5py.

Producers and consumers
-----------------------

Producers:
    * ``EvolutionTracer.log_trace`` -- live, called from
      ``fhe_evolve.process_parallel`` per child evaluation
      (process_parallel.py:~1276). This is the ONLY producer the
      evolutionary loop uses.
    * ``extract_evolution_trace_from_checkpoint`` -- **offline-only**,
      invoked by external analysis scripts and tests against a
      finished run's checkpoint. NOT used by the live loop.
    * ``extract_full_lineage_traces`` -- **offline-only**, same as
      above but produces hierarchical lineage chains. NOT used by
      the live loop.

Consumers:
    * The trace files are read back with
      ``fhe_evolve.utils.trace_export_utils.load_traces`` (and friends).
    * Tests in ``tests/test_evolution_trace.py``.
    * External analysis scripts (RL pipelines, lineage visualizers).

Configuration
-------------

The tracer is configured through ``config.evolution_trace`` (see
``fhe_evolve.config.EvolutionTraceConfig``) and instantiated in
``fhe_evolve.controller.Controller.__init__`` (controller.py:~176). The
controller forwards the tracer to the parallel worker pool which calls
``log_trace`` after each successful child evaluation.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fhe_evolve.utils.trace_export_utils import (
    append_trace_jsonl,
    export_traces,
    export_traces_json,
)

# Module-level logger; the controller / CLI configures handlers and
# verbosity. We use lazy-format f-strings throughout because logging
# overhead is dominated by the LLM I/O upstream of every log call.
logger = logging.getLogger(__name__)


@dataclass
class EvolutionTrace:
    """Represents a single evolution trace entry.

    A single record describing one parent->child mutation step in the
    evolutionary loop. Fields are a mix of always-required identifiers
    and optional payload slots that are populated based on tracer
    configuration (``include_code``, ``include_prompts``,
    ``include_changes_description``).

    Fields:
        iteration: Generation index from the controller's main loop.
            Monotonically increasing during a single run; resets to 0
            on a fresh start.
        timestamp: Unix epoch seconds (``time.time()``) at the moment
            the trace was created (i.e. when the child finished
            evaluation, not when the prompt was issued).
        parent_id: ``Program.id`` of the program that was selected as
            the parent / inspiration. Acts as the source vertex in the
            lineage DAG.
        child_id: ``Program.id`` of the newly synthesized program.
            Target vertex of the lineage edge.
        parent_metrics: Snapshot of the parent's metrics dict at
            sampling time. Numeric and non-numeric values both
            allowed (see ``utils.format_utils``).
        child_metrics: Snapshot of the child's metrics dict after
            evaluation. Same shape as ``parent_metrics``.
        parent_code: Full source of the parent program. Populated only
            when ``EvolutionTracer.include_code=True``; otherwise
            ``None`` and elided from the on-disk record by ``to_dict``.
        child_code: Full source of the child program. Same gating as
            ``parent_code``.
        parent_changes_description: Human-readable / LLM-generated
            summary of the changes that previously produced the
            parent. Only populated when ``include_changes_description``.
        child_changes_description: Same, but describing what the LLM
            says it changed to produce the child.
        code_diff: Optional unified-diff string between parent and
            child. Currently not auto-populated by the tracer (left as
            an extension hook for callers that want diff-only traces).
        prompt: Dict with ``"system"`` and ``"user"`` keys holding the
            full prompt text sent to the LLM for this child. Populated
            when ``include_prompts=True``.
        llm_response: Raw LLM completion (the verbatim text response
            returned by the model). Populated when
            ``include_prompts=True``.
        improvement_delta: Per-metric ``child - parent`` numeric delta
            dict, computed by ``calculate_improvement``. Set by
            ``EvolutionTracer.log_trace`` after the trace is built.
        island_id: When using island-based / MAP-Elites evolution, the
            integer ID of the island the parent was sampled from.
            ``None`` for non-island runs.
        generation: Depth of the child in the lineage tree (root = 0).
            Pulled from ``child_program.generation``.
        artifacts: Free-form dict of evaluator-attached blobs (e.g.
            timing breakdowns, intermediate IR dumps). Format
            depends on the language plugin.
        metadata: Catch-all dict for additional context (e.g.
            ``language``, sampling strategy, mode markers).
    """

    iteration: int
    timestamp: float
    parent_id: str
    child_id: str
    parent_metrics: Dict[str, Any]
    child_metrics: Dict[str, Any]
    parent_code: Optional[str] = None
    child_code: Optional[str] = None
    parent_changes_description: Optional[str] = None
    child_changes_description: Optional[str] = None
    code_diff: Optional[str] = None
    prompt: Optional[Dict[str, str]] = None
    llm_response: Optional[str] = None
    improvement_delta: Optional[Dict[str, float]] = None
    island_id: Optional[int] = None
    generation: Optional[int] = None
    artifacts: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert trace to dictionary format.

        Serialises the dataclass to a plain dict, **omitting any field
        whose value is ``None``**. This keeps on-disk records compact
        when optional payloads (code, prompts, descriptions) are
        disabled, and allows the JSON/HDF5 writers to skip empty
        entries cleanly.

        Returns:
            Dict with non-None field values only. Keys match the
            dataclass field names.

        Raises:
            Nothing.

        Called by:
            - ``export_traces_jsonl`` / ``export_traces_json`` /
              ``export_traces_hdf5`` (per record).
            - ``append_trace_jsonl`` (per record on flush).
            - Tests in ``tests/test_evolution_trace.py``.

        Calls:
            - ``dataclasses.asdict`` (full field dump).
        """
        # ``asdict`` produces the full dict including None-valued fields;
        # the dict-comprehension drops them so optional payload fields
        # don't bloat the output (parent_code/child_code are the worst
        # offenders -- can be tens of KB each).
        return {k: v for k, v in asdict(self).items() if v is not None}

    def calculate_improvement(self) -> Dict[str, float]:
        """Calculate improvement deltas between parent and child metrics.

        Walks the **child** metrics dict and computes
        ``child[key] - parent[key]`` for every key that exists in both
        sides AND is numeric on both sides. Non-numeric metrics
        (status strings, error messages) and asymmetric keys are
        silently skipped.

        The sign convention is purely arithmetic: positive means the
        child's value is larger; whether that is "good" depends on the
        metric's optimization direction (e.g. ``correctness`` is
        maximized -> positive is good; ``raw_mul_depth`` is minimized
        -> positive is bad). The ``EvolutionTracer._update_stats``
        method applies the direction-aware interpretation when counting
        "improvement iterations".

        Returns:
            Dict mapping metric name to numeric delta. Empty dict when
            the parent and child share no numeric keys.

        Raises:
            Nothing. Type-check guards prevent arithmetic errors.

        Called by:
            - ``EvolutionTracer.log_trace`` (sets
              ``trace.improvement_delta``).
            - ``extract_evolution_trace_from_checkpoint`` (post-hoc
              recomputation).
            - Tests.

        Calls:
            - Only ``isinstance`` and arithmetic on numeric primitives.
        """
        improvement = {}
        # Walk the child keyset on purpose -- we want deltas for
        # whatever the child reported. Any parent-only key represents a
        # metric that disappeared (rare but possible if the language
        # plugin changes between calls) and is not meaningful as a
        # delta.
        for key in self.child_metrics:
            if key in self.parent_metrics:
                parent_val = self.parent_metrics[key]
                child_val = self.child_metrics[key]
                # Both sides must be numeric for a delta to make sense.
                # bool is a subclass of int and will land here too --
                # producing 0/1 deltas, which is fine.
                if isinstance(parent_val, (int, float)) and isinstance(child_val, (int, float)):
                    improvement[key] = child_val - parent_val
        return improvement


class EvolutionTracer:
    """Manages evolution trace logging with support for multiple formats.

    The tracer is the live recorder driven by the controller. It owns:

        * The output path and format choice (JSONL / JSON / HDF5).
        * A buffer of in-memory ``EvolutionTrace`` instances flushed to
          disk in batches (size = ``buffer_size``) for the JSONL path,
          or held until ``close()`` for JSON / HDF5.
        * Running statistics (``self.stats``) that summarise the run --
          improvement count, cumulative deltas, best / worst per metric.
        * Optional inclusion gates for heavy payloads (code, prompts,
          changes descriptions) so users can choose between full-fidelity
          and lightweight traces.

    The class is also a context manager (``with EvolutionTracer(...) as
    tracer:``) which guarantees ``close()`` is called -- this is what
    flushes / writes the tail buffer and emits the run summary.

    Lifecycle:
        1. ``__init__`` -- configure output path, buffer, stats.
        2. ``log_trace(...)`` -- called once per child evaluation in
           the parallel worker; appends to buffer, flushes when full.
        3. ``flush()`` -- writes buffer to disk (JSONL) or no-ops for
           formats that need run-end serialization.
        4. ``close()`` -- final flush + JSON/HDF5 write + summary log.

    Disabling:
        When ``enabled=False`` is passed, all methods become no-ops --
        the tracer is constructed but skips path setup, buffering, and
        all I/O. This lets the controller treat the tracer as a
        first-class object regardless of whether tracing is on.
    """

    def __init__(
        self,
        output_path: Optional[str] = None,
        format: str = "jsonl",
        include_code: bool = False,
        include_prompts: bool = True,
        enabled: bool = True,
        buffer_size: int = 10,
        compress: bool = False,
        include_changes_description: bool = True,
    ):
        """
        Initialize the evolution tracer

        Args:
            output_path: Path to save trace data
            format: Output format ('jsonl', 'json', 'hdf5')
            include_code: Whether to include full code in traces
            include_prompts: Whether to include prompts and LLM responses
            enabled: Whether tracing is enabled
            buffer_size: Number of traces to buffer before writing
            compress: Whether to compress output files
            include_changes_description: Whether to include per-program changes descriptions

        Returns:
            None. Constructs an ``EvolutionTracer`` instance ready to
            receive ``log_trace`` calls.

        Raises:
            Nothing directly. ``Path.mkdir`` may raise ``OSError`` if
            the parent directory cannot be created (permissions / read-
            only filesystem).

        Called by:
            - ``fhe_evolve.controller.Controller.__init__``
              (controller.py:~176) -- the production call site, with
              parameters drawn from
              ``fhe_evolve.config.EvolutionTraceConfig``.
            - Tests in ``tests/test_evolution_trace.py``.

        Calls:
            - ``Path``, ``Path.mkdir``, ``Path.with_suffix``.
        """
        # Persist configuration as attributes so log_trace / flush /
        # close can read them; nothing else mutates these after init.
        self.enabled = enabled
        self.format = format
        self.include_code = include_code
        self.include_prompts = include_prompts
        self.include_changes_description = include_changes_description
        self.compress = compress
        self.buffer_size = buffer_size

        # Track statistics
        # These are updated incrementally in _update_stats and
        # surfaced via get_statistics() at run end. Keys:
        #   total_traces:      int   -- count of log_trace calls
        #   improvement_count: int   -- count of iterations where at
        #                               least one Pareto-MOQD objective
        #                               (raw_mul_depth /
        #                               raw_weighted_cost) improved
        #   total_improvement: dict  -- cumulative per-metric delta
        #   best_improvement:  dict  -- per-metric maximum delta seen
        #   worst_decline:     dict  -- per-metric minimum delta seen
        self.stats = {
            "total_traces": 0,
            "improvement_count": 0,
            "total_improvement": {},
            "best_improvement": {},
            "worst_decline": {},
        }

        # Disabled-tracer fast path: log a one-line notice and skip
        # path resolution, directory creation, and buffer init. All
        # subsequent methods bail out early on ``not self.enabled``.
        if not self.enabled:
            logger.info("Evolution tracing is disabled")
            return

        # Set up output path
        # Default file name uses the format as the extension so a
        # plain run yields evolution_trace.jsonl / .json / .hdf5.
        if output_path:
            self.output_path = Path(output_path)
        else:
            self.output_path = Path(f"evolution_trace.{format}")

        # Add compression extension if needed
        # Only JSONL supports compression in this codebase. If the
        # user requested compress=True for json/hdf5 we silently
        # ignore the request -- those formats use their own structure.
        if self.compress and format == "jsonl":
            self.output_path = self.output_path.with_suffix(".jsonl.gz")

        # Create parent directory if needed
        # exist_ok=True so re-runs into the same directory don't error.
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize buffer for batched writing
        # The buffer holds EvolutionTrace dataclass instances. JSONL
        # uses it as a true write-buffer (cleared on flush); JSON and
        # HDF5 use it as a staging area until close().
        self.buffer: List[EvolutionTrace] = []

        # For JSON format, keep all traces in memory
        # JSON writes the entire document atomically at close(), so
        # we accumulate every trace in self.json_traces in addition
        # to the rolling buffer.
        if format == "json":
            self.json_traces = []

        logger.info(f"Evolution tracer initialized: {self.output_path}")

    def log_trace(
        self,
        iteration: int,
        parent_program: Any,
        child_program: Any,
        prompt: Optional[Dict[str, str]] = None,
        llm_response: Optional[str] = None,
        artifacts: Optional[Dict[str, Any]] = None,
        island_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Log an evolution trace entry.

        Constructs an ``EvolutionTrace`` for one parent->child mutation
        event, optionally enriches it with code / prompts / changes
        descriptions according to the tracer's inclusion flags,
        computes the improvement delta, updates running statistics, and
        adds the trace to the write buffer (flushing if full).

        The function is wrapped in a top-level ``try / except`` -- any
        exception is logged but never re-raised, so a misbehaving trace
        cannot break the evolutionary loop.

        Args:
            iteration: Current iteration number from the controller's
                main loop. Stored verbatim in ``trace.iteration``.
            parent_program: Parent program object. Must expose ``id``,
                ``metrics``, ``code``, ``generation``, and optionally
                ``changes_description``.
            child_program: Child program object. Same interface as
                ``parent_program``.
            prompt: Prompt used for evolution. Dict with ``"system"``
                and ``"user"`` keys. Stored only when
                ``self.include_prompts``.
            llm_response: LLM response. Raw completion text. Stored only
                when ``self.include_prompts``.
            artifacts: Any artifacts from evaluation. Free-form dict;
                pass-through into ``trace.artifacts``.
            island_id: Island ID if using island-based evolution.
                ``None`` for non-island runs.
            metadata: Additional metadata. Free-form dict;
                pass-through into ``trace.metadata``.

        Returns:
            None. Side effects:
                - Appends one ``EvolutionTrace`` to ``self.buffer``
                  (and ``self.json_traces`` for JSON format).
                - Updates ``self.stats``.
                - May trigger ``flush()`` if buffer is full.

        Raises:
            Nothing. All exceptions are caught and logged.

        Called by:
            - ``fhe_evolve.process_parallel`` (process_parallel.py:~1276)
              -- the production call site; called from the parallel
              worker after each successful child evaluation.
            - Tests in ``tests/test_evolution_trace.py``.

        Calls:
            - ``EvolutionTrace`` constructor.
            - ``EvolutionTrace.calculate_improvement``.
            - ``self._update_stats``.
            - ``self.flush`` (when buffer crosses the threshold).
            - ``time.time``.
        """
        # Disabled-tracer fast path -- avoid any work when tracing is off.
        if not self.enabled:
            return

        # Wrap the whole construction in try/except so a bad trace
        # cannot interrupt the evolutionary loop. The cost of one
        # missing trace event is far smaller than aborting a long run.
        try:
            # Create trace entry
            # Required fields go in the constructor; optional payloads
            # are attached below depending on inclusion flags.
            trace = EvolutionTrace(
                iteration=iteration,
                timestamp=time.time(),
                parent_id=parent_program.id,
                child_id=child_program.id,
                parent_metrics=parent_program.metrics,
                child_metrics=child_program.metrics,
                island_id=island_id,
                generation=child_program.generation,
                artifacts=artifacts,
                metadata=metadata,
            )

            # Optionally include code
            # Code can be tens of KB per record. Gating it behind a
            # config flag keeps trace files manageable for long runs.
            if self.include_code:
                trace.parent_code = parent_program.code
                trace.child_code = child_program.code

            # Changes descriptions (large-codebase mode)
            # ``changes_description`` is an optional attribute used by
            # the large-codebase / multi-file evolution mode -- not all
            # Program implementations carry it, hence the getattr guard.
            if self.include_changes_description:
                trace.parent_changes_description = getattr(parent_program, "changes_description", None)
                trace.child_changes_description = getattr(child_program, "changes_description", None)

            # Optionally include prompts
            # Prompt + LLM response form the "action" half of the
            # state-action-reward triple consumed by RL training.
            if self.include_prompts:
                trace.prompt = prompt
                trace.llm_response = llm_response

            # Calculate improvement
            # Must run after both metrics dicts are set (they are set
            # in the constructor above). Result populates the "reward"
            # half of the triple.
            trace.improvement_delta = trace.calculate_improvement()

            # Update statistics
            # Increments counters and updates per-metric extrema for
            # the run-end summary log.
            self._update_stats(trace)

            # Add to buffer
            self.buffer.append(trace)

            # For JSON format, also keep in memory
            # JSON writes everything at close() rather than streaming,
            # so we maintain a parallel cumulative list. The rolling
            # buffer is still used so flush() has consistent semantics.
            if self.format == "json":
                self.json_traces.append(trace)

            # Write if buffer is full
            # Threshold-triggered flush keeps the JSONL file durable
            # in the face of crashes -- at most ``buffer_size``
            # records can be lost.
            if len(self.buffer) >= self.buffer_size:
                self.flush()

        except Exception as e:
            # Log and swallow. A malformed program object or an I/O
            # failure must not propagate into the evolutionary loop.
            logger.error(f"Error logging evolution trace: {e}")

    def _update_stats(self, trace: EvolutionTrace):
        """Update running statistics.

        Maintains the four per-metric stat dictionaries plus the global
        ``total_traces`` and ``improvement_count`` counters. The
        improvement counter uses a direction-aware rule:

            An iteration is counted as an "improvement" when AT LEAST
            ONE of the minimised Pareto-MOQD objectives
            (``raw_mul_depth``, ``raw_weighted_cost``) decreased -- i.e.
            its delta is strictly negative.

        Per-metric extrema (``best_improvement`` / ``worst_decline``)
        are direction-agnostic raw arithmetic max/min: the names
        "best" and "worst" refer to the *delta value*, not its
        interpretation as good/bad outcome (callers know the metric
        directions and should interpret accordingly).

        Args:
            trace: The just-built ``EvolutionTrace`` to fold into stats.

        Returns:
            None. Side effect: mutates ``self.stats``.

        Raises:
            Nothing.

        Called by:
            - ``self.log_trace`` (immediately after building the trace).

        Calls:
            - Only dict / arithmetic operations on ``self.stats`` and
              ``trace.improvement_delta``.
        """
        self.stats["total_traces"] += 1

        if trace.improvement_delta:
            # Count an "improvement" iteration when at least one minimised
            # objective dropped (raw_mul_depth or raw_weighted_cost) — these
            # are the Pareto-MOQD objectives that actually drive the archive.
            # The ``break`` ensures we count each iteration at most once
            # even if both objectives improved.
            for obj_key in ("raw_mul_depth", "raw_weighted_cost"):
                if obj_key in trace.improvement_delta and trace.improvement_delta[obj_key] < 0:
                    self.stats["improvement_count"] += 1
                    break

            # Track cumulative improvements
            # First time we see a metric: initialise its three
            # per-metric stat slots. We seed best/worst with the
            # observed delta so the first comparison is a no-op.
            for metric, delta in trace.improvement_delta.items():
                if metric not in self.stats["total_improvement"]:
                    self.stats["total_improvement"][metric] = 0
                    self.stats["best_improvement"][metric] = delta
                    self.stats["worst_decline"][metric] = delta

                # Accumulate the running sum of deltas. Useful for
                # spotting metric drift over a run.
                self.stats["total_improvement"][metric] += delta

                # Update extrema. ``best_improvement`` is max, "worst_decline" is min,
                # both in raw arithmetic terms.
                if delta > self.stats["best_improvement"][metric]:
                    self.stats["best_improvement"][metric] = delta
                if delta < self.stats["worst_decline"][metric]:
                    self.stats["worst_decline"][metric] = delta

    def flush(self):
        """Write buffered traces to file.

        Format-dependent behaviour:

        - **JSONL**: each buffered trace is appended to the on-disk
          ``.jsonl`` (or ``.jsonl.gz``) file via ``append_trace_jsonl``,
          then the buffer is cleared. This is the only format that
          actually writes to disk in ``flush``.
        - **JSON**: no-op. Traces are accumulated in ``self.json_traces``
          and dumped at ``close()``. The buffer is intentionally NOT
          cleared so it remains the canonical in-memory list.
        - **HDF5**: no-op. Traces are accumulated until ``close()``.

        All exceptions are caught and logged so a flush failure
        (e.g. transient disk error) cannot abort the run.

        Returns:
            None. Side effects depend on format (see above).

        Raises:
            Nothing. Internal exceptions are logged.

        Called by:
            - ``self.log_trace`` when buffer fills up.
            - ``self.close`` (final flush before run-end serialization).
            - Tests.

        Calls:
            - ``append_trace_jsonl`` (per buffered trace, JSONL only).
        """
        # Disabled tracer or empty buffer: nothing to do.
        if not self.enabled or not self.buffer:
            return

        try:
            if self.format == "jsonl":
                # Append each trace to the JSONL file
                # We open/append/close per record (inside append_trace_jsonl).
                # That's slightly slower than batching but means the file
                # is fully durable after every record -- a kill -9 here
                # only loses the in-flight record at worst.
                for trace in self.buffer:
                    append_trace_jsonl(trace, self.output_path, compress=self.compress)
            elif self.format == "json":
                # For JSON, we'll write everything at close
                pass  # Traces already added to json_traces
            elif self.format == "hdf5":
                # For HDF5, we need to write everything at once
                # So we'll keep accumulating until close
                pass

            # Clear buffer after writing (except for formats that need full data)
            # JSON / HDF5 keep the buffer intact so close() can use it
            # as a fallback when ``json_traces`` doesn't exist (HDF5
            # case).
            if self.format == "jsonl":
                self.buffer.clear()

        except Exception as e:
            # Same swallow-and-log pattern as log_trace -- a flush
            # failure cannot break the evolutionary loop.
            logger.error(f"Error flushing traces to file: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get current tracing statistics.

        Returns a shallow copy of ``self.stats`` augmented with a
        derived ``improvement_rate`` field equal to
        ``improvement_count / total_traces`` (with a safe zero-divisor
        guard returning 0 when no traces have been recorded yet).

        Returns:
            Dict with all keys from ``self.stats`` plus
            ``improvement_rate`` (float in [0.0, 1.0]).

        Raises:
            Nothing. The zero-divisor case is guarded.

        Called by:
            - ``self.close`` (for the run-end summary log).
            - Tests in ``tests/test_evolution_trace.py``.

        Calls:
            - Nothing besides dict spread + arithmetic.
        """
        return {
            **self.stats,
            "improvement_rate": (
                self.stats["improvement_count"] / self.stats["total_traces"]
                if self.stats["total_traces"] > 0
                else 0
            ),
        }

    def close(self):
        """Close the tracer and flush remaining data.

        End-of-run finaliser. Performs:

            1. A final ``flush()`` to drain any partial buffer.
            2. Format-dependent run-end serialization:
                - JSON: writes the accumulated ``self.json_traces``
                  list with a metadata envelope (created_at, include
                  flags, total_traces).
                - HDF5: writes either ``self.json_traces`` (if it
                  exists -- safety net for misconfigured runs) or the
                  surviving ``self.buffer`` to an HDF5 file.
                - JSONL: nothing else to do; ``flush()`` already wrote.
            3. A summary log: total traces, improvement rate, and
               (when present) per-metric best / worst deltas.

        Returns:
            None.

        Raises:
            Nothing directly. Underlying writers may surface ``OSError``
            / ``ImportError`` (HDF5) / ``TypeError`` (non-serialisable
            traces) but these are not caught here -- callers using the
            tracer as a context manager will see them at ``__exit__``.

        Called by:
            - ``fhe_evolve.controller.Controller`` at run end
              (controller.py:~390).
            - ``self.__exit__`` (context manager).
            - Tests.

        Calls:
            - ``self.flush``.
            - ``export_traces_json`` (JSON path).
            - ``export_traces`` with format="hdf5" (HDF5 path).
            - ``self.get_statistics`` (for summary log).
        """
        # Disabled-tracer fast path.
        if not self.enabled:
            return

        # Flush any remaining traces
        # For JSONL this writes the tail buffer; for JSON/HDF5 it is a
        # no-op (those formats serialize below).
        self.flush()

        # For JSON and HDF5, write everything at close
        if self.format == "json" and hasattr(self, "json_traces"):
            # Build the metadata envelope. ``getattr`` on
            # include_changes_description is defensive in case the
            # tracer was deserialised from an older checkpoint that
            # lacked the field.
            metadata = {
                "created_at": time.time(),
                "include_code": self.include_code,
                "include_prompts": self.include_prompts,
                "include_changes_description": getattr(self, "include_changes_description", True),
                "total_traces": len(self.json_traces),
            }
            export_traces_json(self.json_traces, self.output_path, metadata=metadata)
        elif self.format == "hdf5":
            # Export all buffered traces
            # Prefer ``json_traces`` (full cumulative list) if it
            # exists; otherwise fall back to the live buffer (which
            # for HDF5 is never cleared by flush()).
            all_traces = getattr(self, "json_traces", self.buffer)
            if all_traces:
                metadata = {
                    "created_at": time.time(),
                    "include_code": self.include_code,
                    "include_prompts": self.include_prompts,
                    "include_changes_description": getattr(self, "include_changes_description", True),
                }
                export_traces(all_traces, self.output_path, format="hdf5", metadata=metadata)

        # Log final statistics
        # The summary lines are the only user-visible output of the
        # tracer at run end -- they answer "did this run actually
        # produce improvements?" without requiring the user to
        # inspect the trace file.
        stats = self.get_statistics()
        logger.info(f"Evolution tracing complete. Total traces: {stats['total_traces']}")
        logger.info(f"Improvement rate: {stats['improvement_rate']:.2%}")

        # Conditional logs: only emit when at least one metric was
        # observed (avoids printing empty dicts for no-op runs).
        if stats["best_improvement"]:
            logger.info(f"Best improvements: {stats['best_improvement']}")
        if stats["worst_decline"]:
            logger.info(f"Worst declines: {stats['worst_decline']}")

    def __enter__(self):
        """Context manager entry.

        Returns:
            ``self`` so the standard ``with EvolutionTracer(...) as
            tracer:`` idiom works.

        Called by:
            - The Python ``with`` statement when the tracer is used
              as a context manager (e.g. in tests).
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit.

        Ensures ``close()`` runs even if the ``with`` block raised. We
        do NOT swallow exceptions: returning ``None`` (implicit) lets
        any in-flight exception propagate after cleanup.

        Args:
            exc_type: Exception class if the with-block raised, else None.
            exc_val: Exception instance if raised, else None.
            exc_tb: Traceback if raised, else None.

        Returns:
            None (implicit) -- exceptions propagate normally.

        Called by:
            - Python's ``with`` statement on block exit.

        Calls:
            - ``self.close``.
        """
        self.close()


def extract_evolution_trace_from_checkpoint(
    checkpoint_dir: Union[str, Path],
    output_path: Optional[str] = None,
    format: str = "jsonl",
    include_code: bool = True,
    include_prompts: bool = True,
    include_changes_description: bool = True,
) -> List[EvolutionTrace]:
    """
    **Offline-only.** Extract evolution traces from an existing
    checkpoint directory. The live evolutionary loop never calls this —
    it is invoked exclusively by external analysis scripts and tests
    that operate on a *finished* run's checkpoint.

    Post-hoc reconstruction path: walks the per-program JSON files
    under ``<checkpoint_dir>/programs/`` and builds **flat**
    parent->child trace records (one per program that has a
    parent_id pointing to another program in the same checkpoint).
    This is the same shape that the live ``EvolutionTracer`` would
    have produced -- making the two paths interchangeable for
    downstream consumers.

    Programs without a ``parent_id``, or whose ``parent_id`` does not
    resolve to another loaded program, are skipped (they are roots /
    seeds, not parent->child events).

    The function attempts to recover ``changes_description`` from
    multiple legacy / current locations on the program record:
        1. ``program["changes_description"]`` (current).
        2. ``program["metadata"]["changes_description"]`` (legacy).
        3. ``program["metadata"]["changes"]`` (older legacy).

    Args:
        checkpoint_dir: Path to checkpoint directory. Must contain a
            ``programs/`` subdirectory of ``*.json`` files, each with
            an ``id`` field.
        output_path: Optional path to save extracted traces. When
            provided, the traces are written via ``export_traces`` in
            the requested ``format``.
        format: Output format. Accepted values mirror
            ``export_traces`` (``"jsonl"`` / ``"json"`` / ``"hdf5"``).
        include_code: Whether to include code in traces. Default True
            for the extraction path (since extracted traces are
            usually for offline analysis).
        include_prompts: Whether to include prompts in traces. Note
            that prompts are only present in newer program JSONs
            under a ``"prompts"`` key.
        include_changes_description: Whether to include
            changes_description fields in traces. Default True.

    Returns:
        List of EvolutionTrace objects, sorted by
        ``(iteration, timestamp)``.

    Raises:
        FileNotFoundError: if ``checkpoint_dir`` or its
            ``programs/`` subdirectory does not exist.

    Called by:
        - Tests in ``tests/test_evolution_trace.py``.
        - External analysis scripts.

    Calls:
        - ``json.load`` per program file.
        - ``EvolutionTrace`` constructor.
        - ``EvolutionTrace.calculate_improvement``.
        - ``export_traces`` (only when ``output_path`` is set).
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory {checkpoint_dir} not found")

    # Programs subdirectory is the canonical layout used by
    # ``fhe_evolve.database`` when persisting the program archive.
    programs_dir = checkpoint_path / "programs"
    if not programs_dir.exists():
        raise FileNotFoundError(f"Programs directory not found in {checkpoint_dir}")

    logger.info(f"Extracting evolution traces from {checkpoint_dir}")

    # Load all programs
    # Build an id -> program-dict map. We need the full set in memory
    # because parent-child relationships require ``parent_id`` lookup
    # across the entire checkpoint.
    programs = {}
    program_files = list(programs_dir.glob("*.json"))

    for prog_file in program_files:
        try:
            with open(prog_file, "r") as f:
                prog_data = json.load(f)
                # KeyError on missing "id" is caught by the except clause.
                programs[prog_data["id"]] = prog_data
        except (json.JSONDecodeError, KeyError) as e:
            # Tolerate corrupt / partial JSON files -- a single bad
            # program shouldn't abort the entire extraction.
            logger.warning(f"Error loading program from {prog_file}: {e}")
            continue

    logger.info(f"Loaded {len(programs)} programs from checkpoint")

    # Build parent-child traces
    # One pass over the program map -- O(n) where n = number of
    # programs in the checkpoint. Parent lookup is O(1) via the dict.
    traces = []
    for prog_id, prog in programs.items():
        # Skip programs without parents
        # Two skip conditions:
        #   1. No parent_id at all -> root / seed program.
        #   2. parent_id refers to a program not in this checkpoint
        #      -> dangling reference (e.g. program archive was
        #      pruned). Either way there is no edge to record.
        parent_id = prog.get("parent_id")
        if not parent_id or parent_id not in programs:
            continue

        parent = programs[parent_id]

        # Create trace entry
        # Robust changes_description recovery: try the canonical
        # location first, then two legacy locations under metadata.
        # ``or {}`` guards against ``metadata=None`` cases.
        parent_desc = parent.get("changes_description")
        if not parent_desc:
            parent_desc = (parent.get("metadata", {}) or {}).get("changes_description") or (
                parent.get("metadata", {}) or {}
            ).get("changes")

        child_desc = prog.get("changes_description")
        if not child_desc:
            child_desc = (prog.get("metadata", {}) or {}).get("changes_description") or (
                prog.get("metadata", {}) or {}
            ).get("changes")

        # Build the trace dataclass. Fields not present on the
        # program record default to sensible empty values to keep
        # the on-disk schema consistent across mixed-vintage
        # checkpoints.
        trace = EvolutionTrace(
            iteration=prog.get("iteration_found", 0),
            timestamp=prog.get("timestamp", 0),
            parent_id=parent_id,
            child_id=prog_id,
            parent_metrics=parent.get("metrics", {}),
            child_metrics=prog.get("metrics", {}),
            generation=prog.get("generation", 0),
            island_id=prog.get("metadata", {}).get("island"),
            parent_changes_description=parent_desc if include_changes_description else None,
            child_changes_description=child_desc if include_changes_description else None,
            metadata=prog.get("metadata", {}),
        )

        # Add code if requested
        if include_code:
            trace.parent_code = parent.get("code", "")
            trace.child_code = prog.get("code", "")

        # Add prompts if available and requested
        if include_prompts:
            # Check for prompt data in the program
            # The "prompts" key is only present on programs that the
            # live tracer captured prompts for. Older checkpoints
            # won't have it -> we silently skip.
            if "prompts" in prog:
                # Prompts might be stored in the program data
                trace.prompt = prog["prompts"].get("prompt")
                trace.llm_response = prog["prompts"].get("response")

        # Calculate improvement
        # Recompute from the freshly populated metrics dicts.
        trace.improvement_delta = trace.calculate_improvement()

        traces.append(trace)

    # Sort traces by iteration
    # Secondary sort on timestamp ensures stable ordering when
    # multiple children share an iteration (e.g. concurrent island
    # workers).
    traces.sort(key=lambda x: (x.iteration, x.timestamp))

    logger.info(f"Extracted {len(traces)} evolution traces")

    # Save to file if output path provided
    # Optional persistence -- the function can also be used purely
    # in-memory (e.g. for analysis scripts that operate on the
    # returned list directly).
    if output_path:
        metadata = {
            "total_traces": len(traces),
            "extracted_at": time.time(),
            "source": "checkpoint",
        }
        export_traces(traces, output_path, format=format, metadata=metadata)
        logger.info(f"Saved {len(traces)} traces to {output_path}")

    return traces


def extract_full_lineage_traces(
    checkpoint_dir: Union[str, Path], output_path: Optional[str] = None, format: str = "json"
) -> List[Dict[str, Any]]:
    """
    **Offline-only.** Extract complete evolution traces with full
    lineage chains and prompts/actions. The live evolutionary loop
    never calls this — it is invoked exclusively by external analysis
    scripts and tests that operate on a *finished* run's checkpoint.

    This function builds the complete evolution history for each program,
    tracing back through all ancestors to create full lineage chains.

    Output shape (per lineage trace dict)::

        {
            "final_program_id":           str,
            "final_metrics":              dict,
            "final_changes_description":  str,
            "generation_depth":           int,   # length of lineage
            "total_iterations":           int,   # iteration_found of leaf
            "improvement_steps": [
                {
                    "step":                int,   # 0-based position in chain
                    "parent_id":           str,
                    "child_id":            str,
                    "parent_metrics":      dict,
                    "child_metrics":       dict,
                    "improvement":         dict,  # per-metric delta
                    "generation":          int,
                    "iteration_found":     int,
                    "changes_description": str,
                    "island_id":           int|None,
                    "action": {
                        "template":      str,    # prompt template name
                        "system_prompt": str,
                        "user_prompt":   str,
                        "llm_response":  str,
                    } | None,
                },
                ...
            ],
            "metadata": {"language": str, "timestamp": float},
        }

    Compared to ``extract_evolution_trace_from_checkpoint``, which
    produces flat per-edge records, this function produces
    **per-leaf-program** lineage chains -- each chain walks from the
    earliest seed ancestor down to the leaf, listing every
    parent->child step along the way. This format is consumed by
    visualizers that draw evolution as branching trees and by RL
    pipelines that train on full state-action-reward trajectories.

    Lineage construction is iterative: starting from each program in
    the checkpoint, follow ``parent_id`` pointers until a program
    with no parent (or a missing parent reference) is reached. The
    accumulated path is then reversed to chronological order
    (oldest -> newest).

    Only lineages with at least one improvement step are kept, so
    seed programs that never produced descendants are filtered out.
    Final ordering: descending by ``generation_depth`` (most-evolved
    leaves first).

    Args:
        checkpoint_dir: Path to checkpoint directory. Must contain a
            ``programs/`` subdirectory of ``*.json`` files.
        output_path: Optional path to save extracted traces.
        format: Output format. Either ``"json"`` (single document
            with metadata envelope) or ``"jsonl"`` (one trace per
            line, no envelope -- the JSONL writer here is
            handcrafted; the standard ``export_traces`` pipeline is
            not used because the records are plain dicts without
            ``to_dict()``).

    Returns:
        List of lineage trace dictionaries, sorted descending by
        ``generation_depth``.

    Raises:
        FileNotFoundError: if ``checkpoint_dir`` or its
            ``programs/`` subdirectory does not exist.
        ValueError: if ``format`` is not ``"json"`` or ``"jsonl"``.

    Called by:
        - Tests in ``tests/test_evolution_trace.py``.
        - External analysis / visualization scripts.

    Calls:
        - ``json.load`` per program file.
        - ``export_traces_json`` (when format="json" and output_path).
        - ``json.dump`` (when format="jsonl" and output_path).
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory {checkpoint_dir} not found")

    programs_dir = checkpoint_path / "programs"
    if not programs_dir.exists():
        raise FileNotFoundError(f"Programs directory not found in {checkpoint_dir}")

    logger.info(f"Extracting full lineage traces from {checkpoint_dir}")

    # Load all programs
    # Same loading strategy as extract_evolution_trace_from_checkpoint:
    # build an id -> program-dict map, tolerating per-file failures.
    programs = {}
    program_files = list(programs_dir.glob("*.json"))

    for prog_file in program_files:
        try:
            with open(prog_file, "r") as f:
                prog_data = json.load(f)
                programs[prog_data["id"]] = prog_data
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Error loading program from {prog_file}: {e}")
            continue

    logger.info(f"Loaded {len(programs)} programs from checkpoint")

    # Build lineage traces for each program
    traces = []

    for program_id, program in programs.items():
        # Build lineage chain by tracing back through parents
        # Iterative ascent up the parent chain. Termination is
        # guaranteed by acyclicity of the lineage DAG -- if the
        # checkpoint is somehow corrupt and contains a cycle, this
        # loop would run forever; we trust the database invariant.
        lineage = []
        current = program

        while current:
            lineage.append(current)
            parent_id = current.get("parent_id")
            current = programs.get(parent_id) if parent_id else None

        # Reverse to get chronological order (oldest to newest)
        # ``lineage[0]`` becomes the seed ancestor, ``lineage[-1]``
        # is the leaf (== ``program``).
        lineage.reverse()

        # Extract improvement steps with actions
        # Walk consecutive pairs (parent, child) in chronological
        # order to build per-edge step records.
        improvements = []
        for i in range(len(lineage) - 1):
            parent = lineage[i]
            child = lineage[i + 1]

            # Extract the action (prompt and response) from child's data
            # The "prompts" key, when present, maps template names to
            # {"system", "user", "responses": [...]}.
            prompts = child.get("prompts", {})
            action = None

            # Get the prompt used (could be diff_user, full_rewrite_user, or other templates)
            # We take the first template key seen and ``break``. This
            # matches the convention that a child program is produced
            # by a single template invocation per generation; multiple
            # entries would be rare and the consumer can dig deeper
            # if needed.
            for template_key, prompt_data in prompts.items():
                action = {
                    "template": template_key,
                    "system_prompt": prompt_data.get("system", ""),
                    "user_prompt": prompt_data.get("user", ""),
                    "llm_response": (
                        # ``responses`` is a list of completions (LLM
                        # may return multiple samples). We take the
                        # first; "" if no responses recorded.
                        prompt_data.get("responses", [""])[0]
                        if prompt_data.get("responses")
                        else ""
                    ),
                }
                break  # Take the first prompt found

            # Calculate improvements for each metric
            # Same logic as EvolutionTrace.calculate_improvement,
            # inlined here because we are working with raw dicts
            # (not EvolutionTrace instances).
            improvement_deltas = {}
            if child.get("metrics") and parent.get("metrics"):
                for metric in child["metrics"].keys():
                    if metric in parent["metrics"]:
                        parent_val = parent["metrics"][metric]
                        child_val = child["metrics"][metric]
                        if isinstance(parent_val, (int, float)) and isinstance(
                            child_val, (int, float)
                        ):
                            improvement_deltas[metric] = child_val - parent_val

            # Construct the per-step record. Note that
            # changes_description follows the same canonical /
            # legacy / older-legacy fallback chain as the flat
            # extractor.
            improvement = {
                "step": i,
                "parent_id": parent["id"],
                "child_id": child["id"],
                "parent_metrics": parent.get("metrics", {}),
                "child_metrics": child.get("metrics", {}),
                "improvement": improvement_deltas,
                "generation": child.get("generation", 0),
                "iteration_found": child.get("iteration_found", 0),
                "changes_description": (
                    child.get("changes_description")
                    or (child.get("metadata", {}) or {}).get("changes_description")
                    or (child.get("metadata", {}) or {}).get("changes")
                    or ""
                ),
                "island_id": child.get("metadata", {}).get("island"),
                "action": action,  # The prompt/response that led to this improvement
            }
            improvements.append(improvement)

        # Only add traces that have improvement steps
        # Programs with empty lineage (no parents) or with a single
        # node (themselves) are filtered out -- there is no
        # parent->child edge to record.
        if improvements:
            trace = {
                "final_program_id": program_id,
                "final_metrics": program.get("metrics", {}),
                "final_changes_description": (
                    program.get("changes_description")
                    or (program.get("metadata", {}) or {}).get("changes_description")
                    or (program.get("metadata", {}) or {}).get("changes")
                    or ""
                ),
                # ``generation_depth`` counts NODES in the lineage,
                # so a 5-step evolution has depth 6 (seed + 5 children).
                "generation_depth": len(lineage),
                "total_iterations": program.get("iteration_found", 0),
                "improvement_steps": improvements,
                "metadata": {
                    "language": program.get("language", ""),
                    "timestamp": program.get("timestamp", 0),
                },
            }
            traces.append(trace)

    # Sort traces by generation depth (most evolved first)
    # Descending order so visualizers / dashboards lead with the
    # most informative (deepest) lineages.
    traces.sort(key=lambda x: x["generation_depth"], reverse=True)

    logger.info(f"Extracted {len(traces)} lineage traces")

    # Save to file if output path provided
    if output_path:
        if format == "json":
            metadata = {
                "total_traces": len(traces),
                "extracted_at": time.time(),
                "source": "checkpoint",
                "type": "full_lineage",
            }
            export_traces_json(traces, output_path, metadata=metadata)
        elif format == "jsonl":
            # For JSONL, write each trace as a separate line
            # We hand-roll the writer here (instead of using
            # ``export_traces_jsonl``) because our trace records are
            # plain dicts, not objects with ``to_dict()`` -- though
            # the export utility would handle them via the hasattr
            # check, the explicit loop here makes the format
            # contract for full-lineage traces unambiguous.
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                for trace in traces:
                    json.dump(trace, f)
                    f.write("\n")
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'json' or 'jsonl'")

        logger.info(f"Saved {len(traces)} lineage traces to {output_path}")

    return traces
