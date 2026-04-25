"""Equivalence contracts for VecLang program comparison.

When the optimiser produces a candidate that is *almost* equivalent to
the reference but differs in *which* lanes count as the observable
output, we cannot just compare them lane-for-lane. A *contract* says
how to transform each side's output into a comparable observation.

Two adapter kinds exist:
  * ``identity`` — keep all lanes; the program speaks for itself.
  * ``input_projection`` — keep only the first ``width`` lanes
    (the candidate may legally produce extra lanes beyond the
    reference's width, but only the first ``left_width`` lanes are
    observed for equivalence).

A :class:`EquivalenceContract` pairs one adapter for the *reference*
side and one for the *candidate* side. Calling
:meth:`EquivalenceContract.resolve` with the actual widths of both
sides yields a :class:`ResolvedContract` containing concrete adapter
parameters and the agreed observation width.

Pipeline position:
    AST + reference -> contract resolve -> adapter applied to encoded
    polynomials (in :mod:`.verify`) and to interpreter outputs
    (random-input testing). Allows the candidate to have more
    structural width than the reference as long as the projected
    observations match.

Wire format:
    Contracts can be loaded from JSON / YAML via :func:`contract_from_dict`
    and serialised back via :func:`contract_to_dict`. Used both at
    runtime and inside replay-proof artefacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence


class ContractError(ValueError):
    """Raised on any malformed adapter or contract definition.

    Subclasses :class:`ValueError` so callers using a generic
    ``except ValueError`` will catch it. Used for both static
    deserialisation errors (bad JSON/YAML) and runtime resolution
    errors (incompatible widths).
    """

    pass


# Closed enumeration of supported adapter kinds; new kinds require
# extending OutputAdapter.output_width and apply_adapter_generic.
AdapterKind = Literal["identity", "input_projection"]


@dataclass(frozen=True)
class OutputAdapter:
    """A simple output transformation: identity or first-k projection.

    Adapters describe how to turn one side's program output into a
    comparable *observation*. They are intentionally minimal — only
    two kinds, only one optional parameter — because anything richer
    would compromise the soundness of equivalence checking.

    Attributes:
        kind: One of ``"identity"`` or ``"input_projection"``.
        width: For ``input_projection``, the (positive) prefix length
            to keep. Must be ``None`` for ``identity``. May start
            ``None`` and be filled in later via :meth:`with_width`
            during contract resolution.
    """

    kind: AdapterKind
    width: Optional[int] = None

    def output_width(self, input_width: int) -> int:
        """Compute the observation width this adapter produces.

        Args:
            input_width: Actual width of the program's output before
                this adapter is applied. Must be positive.

        Returns:
            ``input_width`` for ``identity`` adapters; ``self.width``
            (validated to be a positive value not exceeding
            ``input_width``) for ``input_projection``.

        Raises:
            ContractError: For non-positive ``input_width``,
                ``identity`` with a non-None ``width``,
                ``input_projection`` with a missing or non-positive
                width, ``input_projection`` width larger than
                ``input_width``, or unknown ``kind``.

        Called by:
            :meth:`EquivalenceContract.resolve`,
            :func:`apply_adapter_generic`.
        """
        # Validate the structural input first; downstream rules assume
        # input_width > 0.
        if input_width <= 0:
            raise ContractError(f"Input width must be positive, got {input_width}")

        # Identity: pass through unchanged.  width must be unset.
        if self.kind == "identity":
            if self.width is not None:
                raise ContractError("identity adapter does not accept 'width'")
            return input_width

        # Input projection: keep the first `self.width` lanes.  width
        # must be set, positive, and not larger than the input.
        if self.kind == "input_projection":
            if self.width is None or self.width <= 0:
                raise ContractError("input_projection adapter requires positive 'width'")
            if self.width > input_width:
                raise ContractError(
                    f"input_projection width {self.width} exceeds input width {input_width}"
                )
            return self.width

        raise ContractError(f"Unknown adapter kind '{self.kind}'")

    def with_width(self, width: int) -> "OutputAdapter":
        """Return a copy of this adapter with ``width`` set.

        Adapters are frozen, so we cannot mutate; this is the
        preferred late-binding pattern for ``input_projection``
        adapters that start with ``width=None`` and learn their
        width during resolution.

        Args:
            width: The width to inject into the new adapter.

        Returns:
            A new :class:`OutputAdapter` with the same ``kind`` and
            the supplied ``width``.

        Called by:
            :meth:`EquivalenceContract.resolve`.
        """
        return OutputAdapter(kind=self.kind, width=width)


@dataclass(frozen=True)
class ResolvedContract:
    """A contract whose adapters have been bound to concrete widths.

    Produced by :meth:`EquivalenceContract.resolve` once both sides'
    actual program widths are known. Contains everything downstream
    code needs to apply the adapters and assert width agreement.

    Attributes:
        left: The reference-side adapter, with concrete ``width`` if
            applicable.
        right: The candidate-side adapter, similarly resolved.
        output_width: The observation width on which both sides are
            now expected to agree.
    """

    left: OutputAdapter
    right: OutputAdapter
    output_width: int


@dataclass(frozen=True)
class EquivalenceContract:
    """Pair of adapters describing how to compare two VecLang programs.

    A contract is a *symmetric* description: each side has its own
    adapter, applied independently to the program's output before
    equivalence is asserted.

    Attributes:
        left: Adapter applied to the left-hand-side (reference) output.
        right: Adapter applied to the right-hand-side (candidate)
            output.
        name: Free-form name used for logging / serialisation; the
            built-in factories use ``"strict"`` and
            ``"input_projection"``.
    """

    left: OutputAdapter
    right: OutputAdapter
    name: str = "custom"

    def resolve(self, left_width: int, right_width: int) -> ResolvedContract:
        """Bind concrete widths and produce a :class:`ResolvedContract`.

        For each side, fills in any missing ``width`` field on an
        ``input_projection`` adapter from the other side's input
        width, then asks each adapter to compute its observation
        width and asserts those widths agree.

        Args:
            left_width: Actual lane count of the reference side's
                program output.
            right_width: Actual lane count of the candidate side's
                program output. Required to satisfy
                ``left_width <= right_width`` so an input projection
                onto the reference width is well-defined.

        Returns:
            A :class:`ResolvedContract` whose adapters have any
            previously ``None`` widths replaced with concrete values
            and whose ``output_width`` is the agreed observation
            width.

        Raises:
            ContractError: For non-positive widths, ``left_width >
                right_width``, or post-resolution width disagreement.

        Called by:
            ``fhe_evolve/veclang_tools/verify.py`` (proof pipeline),
            ``fhe_evolve/llm/mutation_tools.py`` (random-test
            adapter application).
        Calls:
            :meth:`OutputAdapter.with_width`,
            :meth:`OutputAdapter.output_width`.
        """
        # Both widths must be meaningful before we reason about them.
        if left_width <= 0 or right_width <= 0:
            raise ContractError(f"Widths must be positive, got {left_width} and {right_width}")
        # Input-projection direction: only the reference -> candidate
        # direction is supported, so left must fit inside right.
        if left_width > right_width:
            raise ContractError(
                f"input projection requires left_width <= right_width, got {left_width} > {right_width}"
            )

        left = self.left
        right = self.right
        # The "natural" projected width is the reference's lane count;
        # the candidate may be wider but is observed only on those
        # leading lanes.
        projected_width = left_width

        # Late-bind missing widths.  We allow contracts to be defined
        # symbolically (width=None) and resolve to a concrete width
        # only when the actual program widths are known.
        if left.kind == "input_projection" and left.width is None:
            left = left.with_width(projected_width)

        if right.kind == "input_projection" and right.width is None:
            right = right.with_width(projected_width)

        # Each adapter computes its own output width; both must match
        # for the contract to be satisfiable at all.
        left_out = left.output_width(left_width)
        right_out = right.output_width(right_width)
        if left_out != right_out:
            raise ContractError(
                f"Contract output width mismatch after adapters: left={left_out}, right={right_out}"
            )
        return ResolvedContract(left=left, right=right, output_width=left_out)


def strict_contract() -> EquivalenceContract:
    """Return the canonical ``identity / identity`` contract.

    Both sides observed verbatim; lane-by-lane equality is required.
    The default for any pipeline that has no special projection rule.

    Returns:
        :class:`EquivalenceContract` named ``"strict"``.

    Called by:
        ``fhe_evolve/veclang_tools/verify.py`` defaults, tests.
    """
    return EquivalenceContract(
        left=OutputAdapter("identity"),
        right=OutputAdapter("identity"),
        name="strict",
    )


def input_projection_contract() -> EquivalenceContract:
    """Return the standard ``identity / input_projection`` contract.

    The candidate side keeps only the first ``left_width`` lanes (a
    width that is filled in at :meth:`EquivalenceContract.resolve`
    time). Allows candidates to legally produce extra padding lanes
    beyond the reference's output.

    Returns:
        :class:`EquivalenceContract` named ``"input_projection"`` with
        the right adapter's ``width`` left as ``None`` for late
        binding.

    Called by:
        ``fhe_evolve/veclang_tools/verify.py`` for the standard
        permissive comparison.
    """
    return EquivalenceContract(
        left=OutputAdapter("identity"),
        right=OutputAdapter("input_projection", width=None),
        name="input_projection",
    )


def contract_from_dict(raw: Mapping[str, Any]) -> EquivalenceContract:
    """Deserialise an :class:`EquivalenceContract` from a mapping.

    Args:
        raw: Mapping with at least ``left`` and ``right`` keys (each
            a sub-mapping suitable for :func:`adapter_from_dict`).
            An optional ``name`` key (string) labels the contract.

    Returns:
        Equivalent :class:`EquivalenceContract`.

    Raises:
        ContractError: If ``raw`` is not a mapping or lacks the
            required keys.

    Called by:
        Configuration loaders / replay-proof readers.
    Calls:
        :func:`adapter_from_dict`.
    """
    if not isinstance(raw, Mapping):
        raise ContractError("Contract must be a mapping")
    # left/right are mandatory; name is optional and defaults to
    # "custom" for user-supplied contracts.
    if "left" not in raw or "right" not in raw:
        raise ContractError("Contract must contain 'left' and 'right' adapters")
    return EquivalenceContract(
        left=adapter_from_dict(raw["left"]),
        right=adapter_from_dict(raw["right"]),
        name=str(raw.get("name", "custom")),
    )


def adapter_to_dict(adapter: OutputAdapter) -> Dict[str, Any]:
    """Serialise a single adapter to a JSON-compatible mapping.

    Args:
        adapter: Adapter to serialise.

    Returns:
        ``{"kind": ...}`` always; with an additional ``"width"`` key
        when the adapter's width is set.

    Called by:
        :func:`contract_to_dict`.
    """
    out: Dict[str, Any] = {"kind": adapter.kind}
    # Omit width entirely when None so the round-trip preserves the
    # "unbound" form for input_projection adapters.
    if adapter.width is not None:
        out["width"] = adapter.width
    return out


def contract_to_dict(contract: EquivalenceContract) -> Dict[str, Any]:
    """Serialise an :class:`EquivalenceContract` to a mapping.

    Args:
        contract: Contract to serialise.

    Returns:
        ``{"name": ..., "left": {...}, "right": {...}}``.

    Called by:
        Replay-proof writers, configuration export.
    Calls:
        :func:`adapter_to_dict`.
    """
    return {
        "name": contract.name,
        "left": adapter_to_dict(contract.left),
        "right": adapter_to_dict(contract.right),
    }


def adapter_from_dict(raw: Mapping[str, Any]) -> OutputAdapter:
    """Deserialise a single :class:`OutputAdapter` from a mapping.

    Strict: rejects unknown keys so typos cannot silently disable a
    width restriction.

    Args:
        raw: Mapping containing string ``kind`` and optional integer
            ``width``.

    Returns:
        The constructed adapter.

    Raises:
        ContractError: For non-mapping input, missing/non-string
            ``kind``, unknown ``kind`` value, unrecognised extra
            fields, or non-int ``width``.

    Called by:
        :func:`contract_from_dict`.
    """
    if not isinstance(raw, Mapping):
        raise ContractError("Adapter must be a mapping")
    kind = raw.get("kind")
    if not isinstance(kind, str):
        raise ContractError("Adapter requires string field 'kind'")
    if kind not in {"identity", "input_projection"}:
        raise ContractError(f"Unknown adapter kind '{kind}'")

    # Strict-fields gate: reject typos like "widht" early.
    extra_fields = set(raw.keys()) - {"kind", "width"}
    if extra_fields:
        extras = ", ".join(sorted(extra_fields))
        raise ContractError(f"Unknown adapter fields: {extras}")

    width = raw.get("width")
    if width is not None and not isinstance(width, int):
        raise ContractError("Adapter field 'width' must be int")

    return OutputAdapter(
        kind=kind,  # type: ignore[arg-type]
        width=width,
    )


def apply_adapter_generic(
    adapter: OutputAdapter,
    values: Sequence[Any],
    *,
    add_fn: Callable[[Any, Any], Any],
    mul_const_fn: Callable[[int, Any], Any],
    zero_fn: Callable[[], Any],
) -> List[Any]:
    """Apply an adapter to a sequence of opaque values.

    The ``add_fn`` / ``mul_const_fn`` / ``zero_fn`` callables exist for
    forward compatibility with future adapter kinds that might mix
    lanes additively (none today). They are accepted and *deleted*
    immediately so the caller can pre-curry them without worrying
    about whether the current implementation uses them.

    Args:
        adapter: The (already-resolved) adapter.
        values: Per-lane values produced by the program. The element
            type can be anything (``int``, :data:`Poly`, or otherwise);
            this function only slices and copies, never inspects.
        add_fn: Future hook for additive combinations. Currently unused.
        mul_const_fn: Future hook for constant multiplication. Currently
            unused.
        zero_fn: Future hook for producing a zero element. Currently
            unused.

    Returns:
        A list of observations: ``list(values)`` for ``identity``
        adapters; ``list(values[:adapter.width])`` for
        ``input_projection`` adapters.

    Raises:
        ContractError: For unknown adapter kinds (or input width
            failing :meth:`OutputAdapter.output_width`).

    Called by:
        ``fhe_evolve/veclang_tools/verify.py`` (with poly helpers
        passed in for symbolic adapters), :func:`apply_adapter_values`.
    """
    del add_fn, mul_const_fn, zero_fn

    width = len(values)
    # Side-effect: validates input_width / adapter.width consistency.
    # We discard the return because the `width` slice does the work.
    adapter.output_width(width)

    if adapter.kind == "identity":
        return list(values)

    if adapter.kind == "input_projection":
        # The assert is safe because output_width() above already
        # raised if width was None.
        assert adapter.width is not None
        return list(values[: adapter.width])

    raise ContractError(f"Unhandled adapter kind '{adapter.kind}'")


def apply_adapter_values(adapter: OutputAdapter, values: Sequence[int]) -> List[int]:
    """Apply an adapter to a sequence of integer values.

    Convenience wrapper over :func:`apply_adapter_generic` with the
    standard integer arithmetic callables. Used in the random-input
    testing path where the per-lane values are concrete Python ints.

    Args:
        adapter: The resolved adapter.
        values: Integer values, one per lane.

    Returns:
        A list of integer observations.

    Called by:
        ``fhe_evolve/llm/mutation_tools.py``,
        ``fhe_evolve/veclang_tools/verify.py``.
    Calls:
        :func:`apply_adapter_generic`.
    """
    return apply_adapter_generic(
        adapter,
        values,
        add_fn=lambda a, b: a + b,
        mul_const_fn=lambda c, v: c * v,
        zero_fn=lambda: 0,
    )
