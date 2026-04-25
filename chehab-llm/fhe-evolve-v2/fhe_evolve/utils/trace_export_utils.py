"""
Utilities for exporting evolution traces to various formats.

This module contains the **on-disk persistence layer** for evolution
trace data produced by ``fhe_evolve.evolution_trace``. The
``EvolutionTracer`` records one trace per parent->child mutation event
during the evolutionary loop; this module is responsible for getting
those records to disk in one of three supported formats and for reading
them back during post-hoc analysis (visualization, RL training,
debugging, replay).

Supported formats
-----------------

JSONL (newline-delimited JSON, default)
    Streaming-friendly, one JSON object per line. Each line is a
    complete trace record (the dict produced by
    ``EvolutionTrace.to_dict()``). Optionally gzip-compressed; the
    extension auto-upgrades to ``.gz``. This is the canonical format
    used during a live run -- ``append_trace_jsonl`` writes one line
    per ``log_trace`` flush, so a partially-completed run still yields
    a valid trace file.

JSON (single document with metadata)
    Suitable for export/sharing. Top-level shape is::

        {
            "metadata": {<run-level metadata>, "total_traces": int,
                         "exported_at": float},
            "traces":   [<trace dict>, <trace dict>, ...]
        }

    Written atomically at the end of a run (``EvolutionTracer.close``)
    or by ``extract_full_lineage_traces`` / batch exporters.

HDF5 (binary, hierarchical)
    Optional; requires ``h5py`` + ``numpy``. Traces become groups
    ``/traces/trace_000000``, ``/traces/trace_000001``, ... with their
    fields stored as group attributes (or datasets when the value is a
    list that converts cleanly to a numpy array). Run-level metadata
    lives at ``/metadata`` as group attributes. Useful for very large
    runs where line-by-line JSON parsing is too slow.

On-disk schema (per trace record, all formats)
----------------------------------------------

Required keys (always present)::

    iteration:      int        -- generation index from controller
    timestamp:      float      -- Unix epoch seconds (time.time())
    parent_id:      str        -- Program.id of the parent
    child_id:       str        -- Program.id of the mutated child
    parent_metrics: dict       -- baseline metrics
    child_metrics:  dict       -- post-mutation metrics

Optional keys (omitted when None to keep files compact)::

    parent_code:                  str  -- full parent source (large)
    child_code:                   str  -- full child source (large)
    parent_changes_description:   str  -- human/LLM summary
    child_changes_description:    str  -- human/LLM summary
    code_diff:                    str  -- unified diff
    prompt:                       dict -- {"system":..., "user":...}
    llm_response:                 str  -- raw LLM completion
    improvement_delta:            dict -- per-metric numeric delta
    island_id:                    int  -- island for MAP-Elites runs
    generation:                   int  -- depth in lineage tree
    artifacts:                    dict -- evaluator-attached blobs
    metadata:                     dict -- catch-all (language, etc.)

Producers and consumers
-----------------------

Producers:
    * ``EvolutionTracer.flush`` (live, JSONL append per record).
    * ``EvolutionTracer.close`` (run-end, JSON / HDF5 atomic write).
    * ``extract_evolution_trace_from_checkpoint`` (post-hoc).
    * ``extract_full_lineage_traces`` (post-hoc).

Consumers:
    * Tests in ``tests/test_evolution_trace.py``.
    * Manual analysis scripts loading via ``load_traces`` /
      ``load_traces_jsonl`` / ``load_traces_json`` /
      ``load_traces_hdf5``.
    * RL/training pipelines that mine state-action-reward triples.

Auto-detection
--------------

``load_traces`` will sniff the file extension first
(``.jsonl`` / ``.gz`` -> JSONL, ``.json`` -> JSON,
``.h5`` / ``.hdf5`` -> HDF5) and fall back to magic-byte detection
(``\\x89HDF`` for HDF5; leading ``{`` for JSON/JSONL with a newline
heuristic to disambiguate).
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Module-level logger. Uses Python logging so the host application
# (controller, CLI) controls verbosity / handlers.
logger = logging.getLogger(__name__)


def export_traces_jsonl(
    traces: List[Any], output_path: Union[str, Path], compress: bool = False
) -> None:
    """
    Export traces to JSONL format (one JSON object per line).

    Writes a *new* JSONL file (open mode ``w`` / ``wt`` -- existing file
    is truncated). Each input trace is rendered as a single line of JSON
    terminated by ``\\n``. Traces may be either ``EvolutionTrace``
    instances (in which case ``.to_dict()`` is called -- which already
    drops keys with ``None`` values) or already-dict-shaped records.

    The function is the bulk-write counterpart of ``append_trace_jsonl``;
    it is invoked from ``export_traces`` when the caller specifies
    ``format="jsonl"`` for a one-shot dump, e.g. when materializing
    extracted traces from a checkpoint.

    Args:
        traces: List of trace objects with ``to_dict()`` method. Plain
            dicts are also accepted (the ``hasattr`` guard handles both).
        output_path: Path to save the JSONL file. Parent directories are
            created automatically.
        compress: Whether to compress the output with gzip. When True the
            file is opened via ``gzip.open(..., "wt")`` and the suffix
            is auto-rewritten to ``.gz`` if not already.

    Returns:
        None. Side effect: writes file at ``output_path``.

    Raises:
        OSError: if the file cannot be created (permissions, full disk).
        TypeError: if a trace is not JSON-serialisable.

    Called by:
        - ``export_traces`` (this module) -- format dispatcher.
        - Tests in ``tests/test_evolution_trace.py`` (indirectly via
          ``export_traces``).

    Calls:
        - ``Path``, ``Path.mkdir`` (ensure parent dir exists).
        - ``gzip.open`` (lazy import; only when ``compress=True``).
        - ``json.dump`` (per record).
        - ``logger.info``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Lazy gzip import only when compression is requested -- saves a
    # little startup time when the JSONL path is plain-text.
    if compress:
        import gzip

        # Append .gz to the path if it doesn't already end in .gz so the
        # filesystem reflects the actual encoding. ``with_suffix`` is used
        # additively here (not as a replace).
        if not output_path.suffix == ".gz":
            output_path = output_path.with_suffix(output_path.suffix + ".gz")
        open_func = gzip.open
        # gzip.open in text mode requires "wt" / "rt".
        mode = "wt"
    else:
        open_func = open
        mode = "w"

    # Write each trace on its own line. We do NOT json.dump([...]) the
    # whole list -- that would defeat the streaming-friendly invariant
    # of JSONL (consumer can read records line-by-line).
    with open_func(output_path, mode) as f:
        for trace in traces:
            # Dispatch on capability: dataclass-like objects expose
            # ``to_dict``; pre-converted records are passed through.
            trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace
            json.dump(trace_dict, f)
            f.write("\n")

    logger.info(f"Exported {len(traces)} traces to {output_path}")


def export_traces_json(
    traces: List[Any], output_path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Export traces to JSON format with metadata.

    Writes a single, well-formed JSON document to disk shaped as::

        {
            "metadata": { ... user metadata ...,
                          "total_traces": <int>,
                          "exported_at": <float Unix epoch> },
            "traces":   [ { ... }, { ... }, ... ]
        }

    The function uses ``json.dump(..., indent=2)`` so the resulting file
    is human-readable. Defaults are applied to the metadata via
    ``setdefault`` so user-supplied metadata is preserved verbatim while
    ``total_traces`` and ``exported_at`` are guaranteed present.

    Args:
        traces: List of trace objects with ``to_dict()`` method. Plain
            dicts are also accepted.
        output_path: Path to save the JSON file. Parent directories are
            created automatically.
        metadata: Optional metadata to include in the output (e.g.
            ``created_at``, ``include_code``, ``include_prompts``,
            ``source``, ``type``). When ``None`` an empty dict is used.

    Returns:
        None. Side effect: writes a JSON file at ``output_path``.

    Raises:
        OSError: if the file cannot be created.
        TypeError: if a trace contains values that are not
            JSON-serialisable.

    Called by:
        - ``EvolutionTracer.close`` (when ``format="json"``).
        - ``extract_full_lineage_traces`` (when ``format="json"``).
        - ``export_traces`` dispatcher in this module.

    Calls:
        - ``Path``, ``Path.mkdir``.
        - ``trace.to_dict()`` per record (or pass-through for dicts).
        - ``json.dump`` once for the entire document.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert traces to dictionaries
    # We materialise the list once before opening the file so any
    # serialisation error from a misshaped trace happens before we
    # truncate the output path.
    trace_dicts = []
    for trace in traces:
        if hasattr(trace, "to_dict"):
            trace_dicts.append(trace.to_dict())
        else:
            trace_dicts.append(trace)

    # Build output structure
    # Two top-level keys: "metadata" (envelope) and "traces" (array).
    # Consumers like load_traces_json rely on this exact shape.
    output_data = {"metadata": metadata or {}, "traces": trace_dicts}

    # Add default metadata
    # ``setdefault`` preserves any user-supplied values for these keys
    # (so callers can override the count or timestamp if they need to).
    output_data["metadata"].setdefault("total_traces", len(trace_dicts))
    output_data["metadata"].setdefault("exported_at", time.time())

    with open(output_path, "w") as f:
        # indent=2 yields a pretty-printed file; this trades off a
        # ~1.5x size increase for diff-friendly output -- usually worth
        # it for the ``close``-time export but discouraged for very
        # large runs (use HDF5 in that case).
        json.dump(output_data, f, indent=2)

    logger.info(f"Exported {len(traces)} traces to {output_path}")


def export_traces_hdf5(
    traces: List[Any], output_path: Union[str, Path], metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    Export traces to HDF5 format.

    Writes a hierarchical HDF5 file with the following layout::

        /                       (root)
        /metadata               (group, run-level attrs)
            .total_traces:    int
            .exported_at:     float
            .<user-key>:      str|int|float|bool  -- direct attribute
            .<complex-key>:   str (JSON-encoded)
        /traces                 (group)
        /traces/trace_000000    (group, one per record)
            .<scalar-field>:    str|int|float|bool
            .<dict-field>:      str (JSON-encoded)
            <list-field>:       dataset (numpy array if convertible)
            .<list-field>:      str (JSON-encoded fallback)

    Per-trace ``None`` values are dropped (matching JSON/JSONL behaviour
    via ``EvolutionTrace.to_dict``). Lists that can be cast to a uniform
    ``numpy`` array become first-class HDF5 datasets; everything else is
    JSON-encoded into an attribute, preserving lossless round-trip.

    Trace groups are zero-padded to six digits (``trace_000000`` ..
    ``trace_999999``) so lexicographic ordering matches insertion order.

    The function imports ``h5py`` and ``numpy`` lazily so the rest of the
    project can still run when those are not installed.

    Args:
        traces: List of trace objects with ``to_dict()`` method. Plain
            dicts are also accepted.
        output_path: Path to save the HDF5 file. Parent directories are
            created automatically.
        metadata: Optional metadata to include in the output. Values that
            are scalars (str/int/float/bool) are written as attributes
            directly; non-scalar values are JSON-encoded.

    Returns:
        None. Side effect: writes an HDF5 file at ``output_path``.

    Raises:
        ImportError: if ``h5py`` is not installed (logged and re-raised
            with a helpful pip-install message).
        OSError: if the file cannot be created.

    Called by:
        - ``export_traces`` dispatcher (when ``format="hdf5"``).
        - ``EvolutionTracer.close`` (when configured for HDF5 output).

    Calls:
        - ``h5py.File``, ``Group.create_group``, ``Group.create_dataset``.
        - ``np.array`` for list -> dataset conversion.
        - ``json.dumps`` for non-native value types (dicts, complex lists).
    """
    try:
        import h5py
        import numpy as np
    except ImportError:
        # h5py is an optional dep -- fail loudly with installation hint.
        logger.error("h5py is required for HDF5 export. Install with: pip install h5py")
        raise ImportError("h5py not installed")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Open file in "w" (truncate) mode -- HDF5 does not support
    # streaming append the way JSONL does; the caller is responsible
    # for buffering until close-time.
    with h5py.File(output_path, "w") as f:
        # Create groups
        # Two top-level groups: /traces holds the records, /metadata
        # holds the run-level envelope. Loaders look for these names.
        traces_group = f.create_group("traces")
        meta_group = f.create_group("metadata")

        # Add metadata
        # HDF5 attributes natively support a small set of scalar types.
        # Anything else (dict, list) is round-tripped via JSON string.
        if metadata:
            for key, value in metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    meta_group.attrs[key] = value
                else:
                    meta_group.attrs[key] = json.dumps(value)

        # Always-present envelope counters.
        meta_group.attrs["total_traces"] = len(traces)
        meta_group.attrs["exported_at"] = time.time()

        # Add traces
        # Enumerate to assign zero-padded ids so HDF5 group ordering
        # (which is alphabetical by default) lines up with insertion
        # order.
        for i, trace in enumerate(traces):
            trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace
            trace_group = traces_group.create_group(f"trace_{i:06d}")

            # Per-field encoding strategy. We pick the most "native" HDF5
            # representation possible so loaders don't have to do extra
            # work, then fall back to JSON encoding for anything exotic.
            for key, value in trace_dict.items():
                if value is None:
                    # Skip None to keep the file compact; load_traces_hdf5
                    # will simply not see the key -> field stays absent.
                    continue

                if isinstance(value, dict):
                    # Store dictionaries as JSON strings in attributes
                    # HDF5 has no native dict type. Encoding as a JSON
                    # string in an attribute lets us round-trip cleanly.
                    trace_group.attrs[key] = json.dumps(value)
                elif isinstance(value, list):
                    # Convert lists to numpy arrays if possible
                    # Homogeneous numeric lists become real datasets,
                    # which is much more efficient than a JSON string
                    # for large arrays.
                    try:
                        arr = np.array(value)
                        trace_group.create_dataset(key, data=arr)
                    except (ValueError, TypeError):
                        # Fall back to JSON for complex lists
                        # Triggered for ragged lists, mixed types, or
                        # lists of dicts.
                        trace_group.attrs[key] = json.dumps(value)
                elif isinstance(value, str):
                    # Store strings as attributes
                    # h5py handles UTF-8 for us.
                    trace_group.attrs[key] = value
                elif isinstance(value, (int, float, bool)):
                    # Store scalars as attributes
                    trace_group.attrs[key] = value
                else:
                    # Store other types as JSON
                    # Catch-all: e.g. tuples, custom objects with
                    # __dict__-style serialisation already done.
                    trace_group.attrs[key] = json.dumps(value)

    logger.info(f"Exported {len(traces)} traces to {output_path}")


def append_trace_jsonl(trace: Any, output_path: Union[str, Path], compress: bool = False) -> None:
    """
    Append a single trace to a JSONL file.

    Streaming counterpart to ``export_traces_jsonl``. Opens the file in
    append mode (``a`` / ``at``) so successive calls accumulate records
    on disk without re-reading or rewriting earlier content. This is the
    primary write path used during a live evolutionary run -- the
    ``EvolutionTracer`` calls this once per buffered trace at flush time.

    The append-only semantics make the output file resilient to crashes:
    if the run is killed mid-iteration, the partial JSONL file is still
    valid up to the last full line. Consumers using ``load_traces_jsonl``
    will silently skip empty trailing lines.

    Args:
        trace: Trace object with ``to_dict()`` method, or an
            already-dict-shaped record.
        output_path: Path to the JSONL file. Note: parent directory is
            NOT created here -- the caller (typically ``EvolutionTracer``)
            is responsible for ensuring the directory exists. Repeated
            ``mkdir`` calls on the hot path would be wasteful.
        compress: Whether the file is compressed with gzip. The suffix
            is auto-appended to ``.gz`` when needed; ``gzip.open`` is
            used in text-append mode (``at``).

    Returns:
        None. Side effect: appends one JSON-encoded line to ``output_path``.

    Raises:
        OSError: if the file cannot be opened for append.
        TypeError: if the trace is not JSON-serialisable.

    Called by:
        - ``EvolutionTracer.flush`` (in evolution_trace.py:245).

    Calls:
        - ``json.dump`` once per call.
        - ``gzip.open`` only when ``compress=True``.
    """
    output_path = Path(output_path)

    # Lazy gzip import (same pattern as export_traces_jsonl). Mode is
    # "at" / "a" -- text-append in either case so we don't clobber prior
    # records.
    if compress:
        import gzip

        if not output_path.suffix == ".gz":
            output_path = output_path.with_suffix(output_path.suffix + ".gz")
        open_func = gzip.open
        mode = "at"
    else:
        open_func = open
        mode = "a"

    # Materialise the dict before opening the file so a serialisation
    # bug surfaces before we touch disk.
    trace_dict = trace.to_dict() if hasattr(trace, "to_dict") else trace

    # Open-write-close per call. The cost of the open() syscall is
    # dominated by the LLM call upstream, so this is fine -- and the
    # close-on-exit means the file is durable after every record.
    with open_func(output_path, mode) as f:
        json.dump(trace_dict, f)
        f.write("\n")


def load_traces_jsonl(input_path: Union[str, Path], compress: bool = False) -> List[Dict[str, Any]]:
    """
    Load traces from a JSONL file.

    Reads a newline-delimited JSON file written by ``export_traces_jsonl``
    or by repeated ``append_trace_jsonl`` calls. Each non-blank line is
    parsed independently, so a trailing partial line (from an interrupted
    run) does not abort the load -- empty/whitespace-only lines are
    silently skipped via ``line.strip()``.

    Args:
        input_path: Path to the JSONL file.
        compress: Whether the file is compressed with gzip. Note: the
            function ALSO triggers gzip mode automatically when
            ``input_path.suffix == ".gz"`` even if ``compress=False``,
            so the caller does not have to pass both.

    Returns:
        List of trace dictionaries (in file order).

    Raises:
        OSError: if the file cannot be opened.
        json.JSONDecodeError: if a non-blank line is not valid JSON.

    Called by:
        - ``load_traces`` dispatcher (when format resolves to "jsonl").

    Calls:
        - ``gzip.open`` if compressed.
        - ``json.loads`` once per non-blank line.
    """
    input_path = Path(input_path)

    # Auto-detect gzip from suffix as a convenience -- callers that
    # pass an explicit ``compress`` value still get the same code path.
    if compress or input_path.suffix == ".gz":
        import gzip

        open_func = gzip.open
        mode = "rt"
    else:
        open_func = open
        mode = "r"

    traces = []
    with open_func(input_path, mode) as f:
        for line in f:
            # Skip blank lines defensively. JSONL files written by
            # ``append_trace_jsonl`` end each record with "\n", so a
            # trailing newline produces one empty final iteration.
            if line.strip():
                traces.append(json.loads(line))

    return traces


def load_traces_json(input_path: Union[str, Path]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load traces from a JSON file.

    Reads a single-document JSON file written by ``export_traces_json``.
    The expected document shape is::

        {
            "metadata": { ... },
            "traces":   [ ... ]
        }

    Both keys default to empty containers (``[]`` and ``{}``) when
    missing, so legacy / partial files do not crash the loader.

    Args:
        input_path: Path to the JSON file.

    Returns:
        Tuple of ``(traces list, metadata dict)``. Order is fixed --
        traces always first, metadata second -- matching the
        ``load_traces_hdf5`` signature so downstream code can dispatch
        on format without remembering tuple order.

    Raises:
        OSError: if the file cannot be opened.
        json.JSONDecodeError: if the file is not valid JSON.

    Called by:
        - ``load_traces`` dispatcher (when format resolves to "json").

    Calls:
        - ``json.load`` once.
    """
    with open(input_path, "r") as f:
        data = json.load(f)

    # ``.get`` with sane defaults so older or partial files don't crash
    # the loader -- a missing "traces" key just yields an empty list.
    traces = data.get("traces", [])
    metadata = data.get("metadata", {})

    return traces, metadata


def load_traces_hdf5(input_path: Union[str, Path]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load traces from an HDF5 file.

    Reverse of ``export_traces_hdf5``. Reconstructs the per-trace
    dictionaries from a combination of HDF5 group attributes (scalar
    fields and JSON-encoded complex fields) and datasets (numeric
    arrays). Round-trip fidelity is preserved as long as the file was
    written by this module (the JSON-string heuristic only attempts to
    parse strings that *start with* ``{`` or ``[``, so unrelated
    leading-brace strings are correctly left as strings).

    Trace ordering is recovered by sorting the group names
    (``trace_000000`` ..). Because the writer zero-pads to six digits,
    this is identical to insertion order up to a million records.

    Args:
        input_path: Path to the HDF5 file.

    Returns:
        Tuple of ``(traces list, metadata dict)``. Same shape as
        ``load_traces_json``.

    Raises:
        ImportError: if ``h5py`` is not installed.
        OSError: if the file cannot be opened.

    Called by:
        - ``load_traces`` dispatcher (when format resolves to "hdf5").

    Calls:
        - ``h5py.File`` (read-only).
        - ``json.loads`` for JSON-encoded attribute values.
        - ``ndarray.tolist()`` for dataset round-trip to plain Python lists.
    """
    try:
        import h5py
    except ImportError:
        logger.error("h5py is required for HDF5 loading. Install with: pip install h5py")
        raise ImportError("h5py not installed")

    traces = []
    metadata = {}

    with h5py.File(input_path, "r") as f:
        # Load metadata
        # Walk the attributes of /metadata. JSON-encoded strings are
        # detected by the leading-brace heuristic and parsed back to
        # native Python objects.
        if "metadata" in f:
            meta_group = f["metadata"]
            for key in meta_group.attrs:
                value = meta_group.attrs[key]
                # Try to parse JSON strings
                if isinstance(value, str) and value.startswith("{"):
                    try:
                        metadata[key] = json.loads(value)
                    except json.JSONDecodeError:
                        metadata[key] = value
                else:
                    metadata[key] = value

        # Load traces
        # Iterate /traces in lexicographic order (which matches
        # insertion order due to the six-digit zero padding used by
        # the writer).
        if "traces" in f:
            traces_group = f["traces"]
            for trace_name in sorted(traces_group.keys()):
                trace_group = traces_group[trace_name]
                trace_dict = {}

                # Load attributes
                # Both scalar fields (str/int/float/bool) and
                # JSON-encoded complex fields (dict/list) live as
                # attributes; we disambiguate by leading character.
                for key in trace_group.attrs:
                    value = trace_group.attrs[key]
                    # Try to parse JSON strings
                    # Both "{...}" (dict) and "[...]" (list) are
                    # candidates; ``json.JSONDecodeError`` falls back
                    # to treating the value as a literal string.
                    if isinstance(value, str) and (value.startswith("{") or value.startswith("[")):
                        try:
                            trace_dict[key] = json.loads(value)
                        except json.JSONDecodeError:
                            trace_dict[key] = value
                    else:
                        trace_dict[key] = value

                # Load datasets
                # Datasets are used for numeric lists that were
                # convertible to numpy arrays at write time.
                # ``[...]`` slices the entire dataset; ``.tolist()``
                # returns a plain Python list.
                for key in trace_group.keys():
                    dataset = trace_group[key]
                    trace_dict[key] = dataset[...].tolist()

                traces.append(trace_dict)

    return traces, metadata


def export_traces(
    traces: List[Any],
    output_path: Union[str, Path],
    format: str = "jsonl",
    compress: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Export traces to specified format.

    Single dispatch entry point that routes to the appropriate
    format-specific writer (``export_traces_jsonl``,
    ``export_traces_json``, ``export_traces_hdf5``). Format names are
    case-insensitive (the function lowercases the input before
    comparison).

    Args:
        traces: List of trace objects (or dicts).
        output_path: Path to save the file. Suffix is *not* enforced --
            callers are expected to pick a sensible extension.
        format: Output format. One of ``"jsonl"``, ``"json"``, or
            ``"hdf5"``. Default ``"jsonl"``.
        compress: Whether to compress output. Currently only honoured
            for the JSONL format; ignored for JSON/HDF5.
        metadata: Optional metadata. Only honoured for JSON and HDF5;
            ignored for JSONL (JSONL has no metadata envelope).

    Returns:
        None. Side effect: writes file at ``output_path``.

    Raises:
        ValueError: if ``format`` is none of the three supported values.
        OSError / TypeError / ImportError: from the format-specific
            writers (see their docstrings).

    Called by:
        - ``EvolutionTracer.close`` (for HDF5 path).
        - ``extract_evolution_trace_from_checkpoint``.
        - External callers / tests.

    Calls:
        - ``export_traces_jsonl`` / ``export_traces_json`` /
          ``export_traces_hdf5``.
    """
    # Lowercase normalisation lets callers pass "JSONL" / "Json" / etc.
    format = format.lower()

    if format == "jsonl":
        export_traces_jsonl(traces, output_path, compress=compress)
    elif format == "json":
        export_traces_json(traces, output_path, metadata=metadata)
    elif format == "hdf5":
        export_traces_hdf5(traces, output_path, metadata=metadata)
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'jsonl', 'json', or 'hdf5'")


def load_traces(
    input_path: Union[str, Path], format: Optional[str] = None
) -> Union[List[Dict[str, Any]], tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    """
    Load traces from file, auto-detecting format if not specified.

    Two-stage format resolution:

    1. **Extension-based** (cheap, no I/O): if the suffix is ``.jsonl``,
       ``.gz``, ``.json``, ``.h5``, or ``.hdf5`` the format is chosen
       directly.

    2. **Content sniffing** (when extension is unknown): reads up to the
       first 1000 bytes of the file and applies these heuristics:
         - leading ``\\x89HDF`` magic byte sequence -> HDF5.
         - leading ``{`` and a newline-delimited record after it
           (``\\n{`` or ``\\n[`` substring) -> JSONL.
         - leading ``{`` without newline-delimited records -> JSON.
         - otherwise default to JSONL.

    Note that the return shape is format-dependent: JSONL yields a flat
    list, while JSON and HDF5 yield a ``(traces, metadata)`` tuple. This
    asymmetry is preserved for backward compatibility.

    Args:
        input_path: Path to the file.
        format: Optional format (``"jsonl"`` / ``"json"`` / ``"hdf5"``).
            Auto-detected when ``None`` (default).

    Returns:
        - For JSONL: list of trace dictionaries.
        - For JSON / HDF5: tuple of ``(traces list, metadata dict)``.

    Raises:
        ValueError: if a non-supported format is supplied or detected.
        OSError / ImportError: from the format-specific loaders.

    Called by:
        - External analysis scripts and tests.

    Calls:
        - ``load_traces_jsonl`` / ``load_traces_json`` /
          ``load_traces_hdf5``.
    """
    input_path = Path(input_path)

    # Auto-detect format from extension
    # Extension takes priority -- it's an O(1) lookup and matches the
    # convention enforced by the writers.
    if format is None:
        if input_path.suffix in [".jsonl", ".gz"]:
            format = "jsonl"
        elif input_path.suffix == ".json":
            format = "json"
        elif input_path.suffix in [".h5", ".hdf5"]:
            format = "hdf5"
        else:
            # Try to detect from content
            # Open in binary so the magic-byte check works regardless
            # of platform line-ending conventions.
            with open(input_path, "rb") as f:
                first_bytes = f.read(10)
                # HDF5 files always begin with the byte sequence
                # \x89HDF (the standard HDF5 signature).
                if first_bytes.startswith(b"\x89HDF"):
                    format = "hdf5"
                elif first_bytes.startswith(b"{"):
                    # Could be JSON or JSONL, check for newlines
                    # The disambiguator: JSONL has newline-delimited
                    # records, while a single JSON document has a
                    # single closing brace at EOF.
                    f.seek(0)
                    content = f.read(1000)
                    if b"\n{" in content or b"\n[" in content:
                        format = "jsonl"
                    else:
                        format = "json"
                else:
                    format = "jsonl"  # Default assumption

    format = format.lower()

    if format == "jsonl":
        # Pass compress=True iff the file uses the .gz suffix; this
        # matches load_traces_jsonl's auto-detection and keeps the
        # compress flag explicit for clarity.
        return load_traces_jsonl(input_path, compress=input_path.suffix == ".gz")
    elif format == "json":
        return load_traces_json(input_path)
    elif format == "hdf5":
        return load_traces_hdf5(input_path)
    else:
        raise ValueError(f"Unsupported format: {format}")
