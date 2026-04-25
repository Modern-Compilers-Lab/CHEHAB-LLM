"""Evaluation result structures for FHE-Evolve.

Defines the canonical container the evaluator produces and the
controller / database consume. Historically the evaluator returned a
plain ``dict[str, float]``; :class:`EvaluationResult` extends that to
also carry arbitrary side-channel "artifacts" (e.g. compiler logs, AST
dumps, replay proofs) without breaking the legacy dict contract.

Where it fits in the algorithm:
    The boundary type between "evaluation" and "selection". Every child
    program produced by the LLM passes through the evaluator, which
    returns either a raw ``dict`` (auto-wrapped via :meth:`from_dict`) or
    a full :class:`EvaluationResult`. The controller then feeds
    ``result.metrics`` to the MAP-Elites archive for admission and
    stashes ``result.artifacts`` next to the program record for later
    inspection / replay.

Talks to:
    - ``fhe_evolve.evaluator``: builds and returns these objects.
    - ``fhe_evolve.database`` (indirectly): consumes ``metrics``.
    - ``tests/test_artifacts*.py`` and ``tests/test_cascade_validation.py``:
      exercise the artifact side-channel.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, Union


@dataclass
class EvaluationResult:
    """Container for program evaluation output (metrics + optional artifacts).

    Maintains backward compatibility with the existing
    ``dict[str, float]`` contract while adding a side-channel for
    arbitrary artifacts (text or binary data).

    Role:
        Boundary type between the evaluator subprocess and the controller
        / database. The dataclass keeps the legacy "metrics dict only"
        path working: any evaluator that still returns a plain ``dict``
        gets auto-wrapped via :meth:`from_dict`, and any consumer that
        only wants the metrics can call :meth:`to_dict`.

    Lifecycle:
        Constructed once per child program (in the evaluator), passed
        through the controller, persisted in the program record, then
        discarded once the program is admitted/rejected.

    IMPORTANT: For custom MAP-Elites features, metrics values must be raw continuous
    scores (e.g., actual counts, percentages, continuous measurements), NOT pre-computed
    bin indices. The database handles all binning internally using min-max scaling.

    Examples:
        ✅ Correct: {"correctness": 1.0, "raw_mul_depth": 5, "raw_weighted_cost": 1247}
        ❌ Wrong:   {"correctness": 1.0, "raw_mul_depth": 0, "raw_weighted_cost": 3}

    Fields:
        metrics: Mandatory metric dict (the historical evaluator
            contract). Keys are metric names; values must be raw
            continuous floats — the database, not the evaluator, handles
            binning into MAP-Elites cells.
        artifacts: Optional mapping of side-channel artefacts (compiler
            output, replay proof, AST dump, etc.). Values may be ``str``
            (text artifacts) or ``bytes`` (binary artifacts). Defaults to
            empty so any caller can ignore artifacts entirely.
    """

    metrics: Dict[str, float]  # mandatory - existing contract
    artifacts: Dict[str, Union[str, bytes]] = field(default_factory=dict)  # optional side-channel

    @classmethod
    def from_dict(cls, metrics: Dict[str, float]) -> "EvaluationResult":
        """Auto-wrap a bare metrics dict in an :class:`EvaluationResult`.

        Lets evaluators that still return a plain ``dict`` interop with
        the new artifact-aware code path without changes.

        Args:
            metrics: Metric dict as historically returned by an evaluator
                ``evaluate(program_path)`` function.

        Returns:
            A new :class:`EvaluationResult` carrying ``metrics`` and an
            empty ``artifacts`` mapping.

        Called by:
            - ``fhe_evolve.evaluator`` when normalising a legacy-style
              evaluator return.
        """
        return cls(metrics=metrics)

    def to_dict(self) -> Dict[str, float]:
        """Return just the metrics dict (drops artifacts).

        Returns:
            The mandatory ``metrics`` mapping. Useful for callers that
            only deal with the legacy float-dict contract.

        Called by:
            - Backward-compat shims in ``evaluator.py`` and tests.
        """
        return self.metrics

    def has_artifacts(self) -> bool:
        """Check if this result contains any side-channel artifacts.

        Returns:
            ``True`` iff at least one artifact entry is present.

        Called by:
            - Tests under ``tests/test_artifacts*.py``.
        """
        return bool(self.artifacts)

    def get_artifact_keys(self) -> list:
        """List the artifact keys present on this result.

        Returns:
            A new ``list`` of artifact key names. The list is independent
            of the underlying mapping, so callers may sort / iterate
            without affecting state.

        Called by:
            - Tests under ``tests/test_artifacts*.py`` and integration
              suites that introspect produced artifacts.
        """
        return list(self.artifacts.keys())

    def get_artifact_size(self, key: str) -> int:
        """Compute the size in bytes of a single named artifact.

        Args:
            key: Artifact name to size up.

        Returns:
            Byte size of the artifact: UTF-8 encoded length for ``str``
            artifacts, raw byte length for ``bytes`` artifacts, and the
            UTF-8 length of the string-coerced value for any unexpected
            types. Returns ``0`` if the key is not present (so callers
            can poll any key safely).

        Called by:
            - :meth:`get_total_artifact_size` and tests that assert
              artifact-storage budgets.
        """
        # Missing key → 0 bytes; callers can probe optional artefacts.
        if key not in self.artifacts:
            return 0

        value = self.artifacts[key]
        # Text artifact — encode to UTF-8 to count actual byte size, not
        # Python code-point count (which differs for non-ASCII text).
        if isinstance(value, str):
            return len(value.encode("utf-8"))
        # Binary artifact — already raw bytes.
        elif isinstance(value, bytes):
            return len(value)
        else:
            # Defensive fallback: stringify unknown types and measure.
            # Keeps the method total / never raising.
            return len(str(value).encode("utf-8"))

    def get_total_artifact_size(self) -> int:
        """Sum byte sizes across all artifacts.

        Returns:
            Total byte size of every artifact attached to this result.
            ``0`` when no artifacts are present.

        Calls:
            - :meth:`get_artifact_size` for each artifact key.
        """
        # Walk every key once so binary + text artifacts are summed
        # consistently with the per-artifact size definition.
        return sum(self.get_artifact_size(key) for key in self.artifacts.keys())
