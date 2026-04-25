"""Utilities module initialization for FHE-Evolve.

Aggregates the small, dependency-free helpers used throughout the
codebase into a single import surface. None of these helpers carry
algorithmic state — they are pure functions / lightweight coroutines that
support the controller, evaluator, sampler, and database.

Where it fits in the algorithm:
    Cross-cutting glue. The controller uses ``TaskPool`` and
    ``gather_with_concurrency`` to fan out parallel LLM mutations; the
    evaluator uses ``run_in_executor`` to call sync evaluator scripts off
    the event loop; the database / sampler use ``expression_hash`` and
    ``normalize_expression`` for dedup, and ``calculate_edit_distance``
    for structural-distance based MAP-Elites descriptors; logging code
    uses the ``format_*_safe`` helpers to format metrics that may contain
    ``None`` / non-numeric values without crashing.

Talks to:
    - ``fhe_evolve.utils.async_utils``: asyncio concurrency primitives.
    - ``fhe_evolve.utils.code_utils``: VecLang text helpers.
    - ``fhe_evolve.utils.format_utils``: defensive formatting helpers.

Called by:
    - ``fhe_evolve.process_parallel`` (parallel evaluation pool).
    - ``fhe_evolve.prompt.sampler`` (prompt construction / token slots).
    - ``fhe_evolve.database`` (program admission / dedup).
    - ``fhe_evolve.utils.metrics_utils`` (downstream metric utilities).
    - ``fhe_evolve.evaluator`` (sync-to-async evaluator dispatch).
    - ``fhe_evolve.controller`` (top-level orchestration).
    - ``fhe_evolve.evolution_trace`` (run-history logging).
"""

# Async helpers — concurrency control for LLM calls and evaluator runs.
# ``TaskPool``: bounded asyncio task pool used by the controller.
# ``gather_with_concurrency``: semaphore-bounded ``asyncio.gather``.
# ``retry_async``: exponential-backoff retry wrapper for flaky LLM APIs.
# ``run_in_executor``: shim to run sync evaluator code off the event loop.
from fhe_evolve.utils.async_utils import (
    TaskPool,
    gather_with_concurrency,
    retry_async,
    run_in_executor,
)
# Code/text helpers — VecLang-aware string utilities.
# ``calculate_edit_distance``: Levenshtein distance over tokens, used as
# a structural-distance descriptor for MAP-Elites cells.
# ``expression_hash``: stable content hash for dedup in the database.
# ``normalize_expression``: whitespace/format-invariant canonical form.
# ``parse_full_expression``: extract the top-level expression body from
# a multi-line VecLang program.
from fhe_evolve.utils.code_utils import (
    calculate_edit_distance,
    expression_hash,
    normalize_expression,
    parse_full_expression,
)
# Formatting helpers used in log lines and prompt slot rendering. They
# tolerate ``None`` / non-finite metric values and never raise — important
# because logging must never crash the evolution loop.
from fhe_evolve.utils.format_utils import (
    format_metrics_safe,
    format_improvement_safe,
)

# Public surface of the ``utils`` sub-package. Anything not listed here
# should be considered private to its own helper module.
__all__ = [
    "TaskPool",
    "gather_with_concurrency",
    "retry_async",
    "run_in_executor",
    "calculate_edit_distance",
    "expression_hash",
    "normalize_expression",
    "parse_full_expression",
    "format_metrics_safe",
    "format_improvement_safe",
]
