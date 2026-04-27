"""
Mutation-time tools exposed to LLMs for syntax and semantic self-repair.

A single merged tool is exposed via the OpenAI tool-calling protocol:

``verify_candidate`` — Validates VecLang syntax, type-correctness, and
variable consistency, AND (optionally, default on) compares the candidate
against the parent via randomized equivalence testing with output adapters
(identity / input_projection). One call covers both pre-evaluation checks
so the LLM doesn't pay for two separate tool rounds.

Internally the merged tool is composed of two reusable building blocks
(``verify_syntax`` and ``verify_random_semantics``) that are no longer
exposed as separate tools — they're called by ``verify_candidate`` and
their results are returned in a unified envelope. Skipping the semantic
half is opt-in via ``check_semantics: false`` (e.g. when the LLM only
wants a quick syntax sanity check).

This tool runs inside the LLM generation loop (not post-generation), giving
the LLM immediate feedback and the ability to self-correct within a single
API call.

Where it sits in the call stack
-------------------------------
::

    process_parallel._evaluate_program
        --> build_mutation_tools_and_executor(parent_expr, ...)
            --> returns (List[LLMToolSpec], MutationToolExecutor)
        --> LLMEnsemble.generate_with_context(tools=..., tool_executor=..., tool_context=...)
            --> OpenAILLM._generate_with_tool_loop
                --> calls MutationToolExecutor for each LLM tool call
                    --> verify_syntax / verify_random_semantics
                        --> veclang_tools.parser / semantics / contracts

So this module is the bridge between the LLM tool protocol and the
in-tree VecLang reasoning utilities. It is *side-effect free* (no
network, no disk) and deterministic given a seed.

Module-level constants
----------------------
- ``VERIFY_CANDIDATE_TOOL_NAME``: the string the LLM emits when calling
  the merged tool. Exported as a module-level constant so the executor
  and spec builder agree on the exact name.
- ``AdapterChoice`` / ``_ALLOWED_ADAPTERS``: the closed set of supported
  output adapters. ``identity`` returns the value unchanged;
  ``input_projection`` projects vector outputs onto a shape derived
  from the parent's input width (used to align candidate outputs that
  were broadcast or reshaped).
"""

# ``annotations`` future ensures forward references work even on older
# Python versions.
from __future__ import annotations

# ``random.Random`` (seedable) is used to generate per-trial environments
# for ``verify_random_semantics``. We use a local instance, NOT the
# module-level ``random``, so seeded reproducibility is local to the call.
import random
# Used for two tiny regex checks that detect "lane-extraction" syntax
# the LLM sometimes emits but which is not part of VecLang.
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

# Tool-protocol primitives from the LLM base module.
from fhe_evolve.llm.base import LLMToolCallContext, LLMToolExecutor, LLMToolSpec
# VecLang AST primitives. ``Expr`` is the AST node type; ``walk`` yields
# every subexpression (used for node counting in the syntax report).
from fhe_evolve.veclang_tools.ast import Expr, walk
# Adapter contract machinery. Adapters convert candidate / parent outputs
# to a comparable form (e.g. identity is value-eq, input_projection
# accounts for vector-width changes).
from fhe_evolve.veclang_tools.contracts import (
    ContractError,
    EquivalenceContract,
    OutputAdapter,
    apply_adapter_values,
)
# Parser raises ``ParseError`` on bad s-expressions.
from fhe_evolve.veclang_tools.parser import ParseError, parse_sexpr
# Semantics module: type checker (``validate_chehab``), evaluator
# (``evaluate_expr``), variable collector, and types.
from fhe_evolve.veclang_tools.semantics import (
    ValidationError,
    TypeInfo,
    collect_variables,
    evaluate_expr,
    validate_chehab,
)

# Tool name constant. MUST match the ``name`` field on the merged
# ``LLMToolSpec`` (see :func:`build_mutation_tool_specs`).
VERIFY_CANDIDATE_TOOL_NAME = "verify_candidate"
# Internal helper names — not exposed as tools, but used in result
# envelopes so the LLM can tell which sub-check produced what data.
_SYNTAX_CHECK_NAME = "syntax"
_SEMANTICS_CHECK_NAME = "semantics"
# Closed set of legal adapter strings the LLM may pass.
AdapterChoice = Literal["identity", "input_projection"]
_ALLOWED_ADAPTERS: Tuple[AdapterChoice, ...] = ("identity", "input_projection")


@dataclass(frozen=True)
class MutationToolRuntimeConfig:
    """Runtime controls for mutation tool behavior.

    Purpose:
        Tunable knobs for how aggressive / how robust the in-loop
        verification tools are. Frozen so a single config can be safely
        shared across concurrent tool executors.

    Fields:
        trials: Default number of random tests for
            ``verify_random_semantics`` (callers may override per-call,
            but this is the fallback). Defaults to 24 — empirically
            enough to catch most semantic regressions while remaining
            sub-second.
        min_value, max_value: Range for randomly sampled integer
            variable values. Defaults to ``[-16, 16]`` — large enough to
            stress sign / overflow behavior, small enough that
            evaluations remain cheap.
        max_failures_reported: Cap on per-trial failure entries echoed
            back to the LLM. 3 is enough to give the model concrete
            counter-examples without overflowing the context window.
        default_min_pass_rate: Default pass-rate threshold when the
            caller doesn't specify. 1.0 = require all trials to pass
            (strict equivalence). Loosening this trades correctness for
            exploration.
        max_candidate_chars: Hard limit on candidate expression length
            (100k chars) to prevent pathologically large inputs from
            blowing up the parser / type checker.
    """

    trials: int = 24
    min_value: int = -16
    max_value: int = 16
    max_failures_reported: int = 3
    default_min_pass_rate: float = 1.0
    max_candidate_chars: int = 100_000


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _type_to_string(type_info: TypeInfo) -> str:
    """Render a :class:`TypeInfo` as a short human-readable label.

    WHAT:
        Returns ``"scalar"`` for scalar types, ``"vector[N]"`` for vectors.

    Args:
        type_info: A :class:`TypeInfo` produced by ``validate_chehab``.

    Returns:
        str.

    Raises:
        None.

    Called by:
        - :meth:`MutationToolExecutor.verify_syntax`,
        - :meth:`MutationToolExecutor.verify_random_semantics` (error
          messages).
    """
    if type_info.kind == "scalar":
        return "scalar"
    return f"vector[{type_info.vec_len}]"


def _parse_and_validate(expression: str) -> Tuple[Expr, TypeInfo]:
    """Parse a VecLang s-expression and run the type checker.

    WHAT:
        One-step convenience wrapper that calls ``parse_sexpr`` then
        ``validate_chehab`` (the "Chehab" type system used in this
        project), returning both the AST and the inferred top-level
        type.

    Args:
        expression: Raw VecLang source.

    Returns:
        Tuple[Expr, TypeInfo]: AST root + top-level type.

    Raises:
        ParseError: from ``parse_sexpr``.
        ValidationError: from ``validate_chehab``.

    Called by:
        - :class:`MutationToolExecutor.__init__` (for the parent),
        - :meth:`MutationToolExecutor.verify_syntax`,
        - :meth:`MutationToolExecutor.verify_random_semantics`.
    """
    expr = parse_sexpr(expression)
    type_info = validate_chehab(expr)
    return expr, type_info


def _clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    """Coerce / clamp an integer with a fallback default for non-ints.

    WHAT:
        If ``value`` is not an int, returns ``default``. Otherwise clamps
        it into ``[minimum, maximum]``.

    Args:
        value: User-supplied value (the LLM may pass garbage).
        default: Fallback used for non-int input.
        minimum: Inclusive lower bound.
        maximum: Inclusive upper bound.

    Returns:
        int.

    Called by:
        - :meth:`MutationToolExecutor.verify_random_semantics` (clamps
          the user-supplied ``trials`` argument into ``[1, 256]``).
    """
    if not isinstance(value, int):
        return default
    return max(minimum, min(maximum, value))


def _values_equal(a: Any, b: Any) -> bool:
    """Deep equality for scalar / list-of-scalar values.

    WHAT:
        Recursively compares lists element-wise (length first), or
        falls back to ``==`` for non-lists. Used to compare adapter
        outputs in :meth:`verify_random_semantics`.

    Args:
        a, b: Values produced by ``evaluate_expr`` / ``apply_adapter_values``.

    Returns:
        bool.

    Called by:
        - :meth:`MutationToolExecutor._run_random_semantics_for_contract`.
    """
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _preview_value(value: Any) -> Any:
    """Truncate vector values to first 8 lanes for failure reporting.

    WHAT:
        Prevents very wide vectors from filling the LLM's context with
        thousands of numbers when only the first few are useful. Scalars
        are passed through unchanged.

    Args:
        value: A scalar int or list of ints.

    Returns:
        The original scalar, or a list capped at 8 entries (recursively).

    Called by:
        - :meth:`MutationToolExecutor._run_random_semantics_for_contract`
          when assembling failure entries.
    """
    if isinstance(value, list):
        return [_preview_value(v) for v in value[:8]]
    return value


def _type_width(type_info: TypeInfo) -> int:
    """Return the lane count: 1 for scalars, ``vec_len`` for vectors.

    WHAT:
        Used to feed the adapter contract resolver, which needs to know
        each side's width to decide whether ``input_projection`` is
        applicable.

    Args:
        type_info: A :class:`TypeInfo`.

    Returns:
        int: 1 or vec_len (or 0 if vec_len is unset, which would be a
        parser bug).

    Called by:
        - :meth:`MutationToolExecutor._run_random_semantics_for_contract`.
    """
    if type_info.kind == "scalar":
        return 1
    return int(type_info.vec_len or 0)


def _as_value_vector(value: Any) -> List[int]:
    """Coerce evaluator output to a list of ints (scalars become ``[v]``).

    WHAT:
        Normalizes the two return shapes ``evaluate_expr`` produces (int
        for scalar exprs, list[int] for vector exprs) into a single
        list-of-ints form so the comparison logic doesn't need a
        scalar/vector branch.

    Args:
        value: Output of :func:`evaluate_expr`.

    Returns:
        List[int].

    Raises:
        ValueError: if the value contains non-integers (e.g. a list of
        floats — would indicate an evaluator bug).

    Called by:
        - :meth:`MutationToolExecutor._run_random_semantics_for_contract`.
    """
    if isinstance(value, list):
        out: List[int] = []
        for item in value:
            if not isinstance(item, int):
                raise ValueError(f"Expected integer lane value, got {item!r}")
            out.append(item)
        return out
    if not isinstance(value, int):
        raise ValueError(f"Expected integer scalar value, got {value!r}")
    return [value]


def _normalize_adapter_choice(
    value: Any, *, default: AdapterChoice
) -> Tuple[Optional[AdapterChoice], Optional[str]]:
    """Validate / lower-case an adapter argument supplied by the LLM.

    WHAT:
        Returns ``(choice, None)`` for valid input, ``(None, error_msg)``
        for invalid. ``None`` value falls back to ``default``.

    Args:
        value: Raw arg from the LLM (any type).
        default: Adapter to use when ``value`` is None.

    Returns:
        Tuple[Optional[AdapterChoice], Optional[str]]:
          - On success: ``(adapter_string, None)``.
          - On failure: ``(None, "<human-readable error>")``.

    Called by:
        - :meth:`MutationToolExecutor.verify_random_semantics`.
    """
    if value is None:
        return default, None
    if not isinstance(value, str):
        return None, "adapter must be a string"
    # Defensive trim+lower so the LLM doesn't trip on case variations.
    lowered = value.strip().lower()
    if lowered not in _ALLOWED_ADAPTERS:
        return None, (
            f"unsupported adapter '{value}'; allowed adapters are "
            f"{', '.join(_ALLOWED_ADAPTERS)}"
        )
    return lowered, None


def _build_adapter_contract(
    left_adapter: AdapterChoice, right_adapter: AdapterChoice
) -> EquivalenceContract:
    """Construct an :class:`EquivalenceContract` from two adapter names.

    WHAT:
        Pairs a parent-side and a candidate-side adapter into a single
        contract object that knows how to apply both to evaluator output
        before comparison.

    Args:
        left_adapter: Adapter for parent outputs.
        right_adapter: Adapter for candidate outputs.

    Returns:
        EquivalenceContract: Named ``"<left>_<right>"`` for diagnostics.

    Called by:
        - :meth:`MutationToolExecutor._run_random_semantics_for_contract`.
    """
    return EquivalenceContract(
        left=OutputAdapter(left_adapter),
        right=OutputAdapter(right_adapter),
        name=f"{left_adapter}_{right_adapter}",
    )


def _adapter_search_space(
    *,
    left_adapter: AdapterChoice,
    right_adapter: AdapterChoice,
    try_all_adapter_combinations: bool,
) -> List[Tuple[AdapterChoice, AdapterChoice]]:
    """Decide which adapter pairs to try.

    WHAT:
        If ``try_all_adapter_combinations`` is False, just return the
        single (left, right) pair the caller asked for. Otherwise,
        return a deduped list that *additionally* tries
        ``(identity, identity)`` and ``(identity, input_projection)``.
        The deduplication preserves order so the user's preferred
        combo is always tried first (giving best diagnostics).

    Args:
        left_adapter: User-specified left adapter.
        right_adapter: User-specified right adapter.
        try_all_adapter_combinations: Whether to expand the search.

    Returns:
        List[Tuple[AdapterChoice, AdapterChoice]]: Order-preserved,
        deduped list of pairs to evaluate.

    Called by:
        - :meth:`MutationToolExecutor.verify_random_semantics`.
    """
    if not try_all_adapter_combinations:
        return [(left_adapter, right_adapter)]
    candidates: List[Tuple[AdapterChoice, AdapterChoice]] = [
        (left_adapter, right_adapter),
        ("identity", "identity"),
        ("identity", "input_projection"),
    ]
    # Manual dedup (rather than ``set``) to preserve insertion order so
    # the caller's preferred combo is attempted first.
    deduped: List[Tuple[AdapterChoice, AdapterChoice]] = []
    for item in candidates:
        if item not in deduped:
            deduped.append(item)
    return deduped


# ---------------------------------------------------------------------------
# Tool executor
# ---------------------------------------------------------------------------

class MutationToolExecutor:
    """Deterministic local tool executor bound to the current parent expression.

    Instantiated per-iteration with the parent expression. The LLM calls tools
    through this executor during generation to validate candidates in real time.

    Purpose:
        Implements the :data:`LLMToolExecutor` callable contract. Holds
        the parent expression's parsed AST and type, so each tool call
        can compare a candidate against it without re-parsing.

    Role / lifecycle:
        Built once per mutation request via
        :func:`build_mutation_tools_and_executor`, passed to the LLM
        client as ``tool_executor=...``. Used for the duration of a
        single :meth:`OpenAILLM.generate_with_context` call (which may
        involve multiple tool rounds), then discarded.

    Determinism:
        Constructor-supplied ``seed`` makes the random envs in
        ``verify_random_semantics`` reproducible. Non-int seeds fall
        back to 0 so callers can pass None safely.

    Robustness:
        If the parent expression itself fails to parse / validate, we
        store the error in ``self._parent_error`` instead of raising.
        ``verify_syntax`` still works on the candidate (it doesn't need
        the parent), but ``verify_random_semantics`` short-circuits with
        a structured error.
    """

    def __init__(
        self,
        parent_expression: str,
        runtime_cfg: MutationToolRuntimeConfig,
        seed: Optional[int] = None,
        *,
        random_semantics_enabled: bool = True,
    ):
        """Capture parent + config and pre-parse the parent for re-use.

        WHAT:
            Stores the parent source, runtime config, and effective seed.
            Eagerly parses + validates the parent so that every later
            tool call gets a cached AST/type. Parsing failures are
            captured into ``self._parent_error`` rather than raised, so
            the LLM still gets usable error messages from the tool layer.

        Args:
            parent_expression: VecLang source of the program being mutated.
            runtime_cfg: Knobs (trial count, value range, char limit, ...).
            seed: Optional deterministic seed for trial RNG. Non-int
                values silently coerce to 0.
            random_semantics_enabled: When False, the merged
                ``verify_candidate`` tool ignores ``check_semantics=true``
                requests from the LLM and only runs the syntax half.
                Used by the spec builder to keep the tool surface
                consistent with the per-config sub-flag toggles.

        Returns:
            None.

        Raises:
            None — parser/validator errors are caught and stored.

        Called by:
            - :func:`build_mutation_tools_and_executor`.

        Calls:
            - :func:`_parse_and_validate`.
        """
        self.parent_expression = parent_expression
        self.runtime_cfg = runtime_cfg
        # Coerce non-int seeds to 0 so the LLM tool calls can pass None
        # without breaking the RNG initialization.
        self.seed = seed if isinstance(seed, int) else 0
        # Whether the LLM is allowed to request the semantic half of the
        # merged tool. False forces a syntax-only path even when the LLM
        # asks for ``check_semantics=true``.
        self._random_semantics_enabled = bool(random_semantics_enabled)

        self._parent_expr: Optional[Expr] = None
        self._parent_type: Optional[TypeInfo] = None
        self._parent_error: Optional[str] = None

        try:
            self._parent_expr, self._parent_type = _parse_and_validate(parent_expression)
        except Exception as exc:
            # Parent invalid — record the error; ``verify_random_semantics``
            # will short-circuit with this. ``verify_syntax`` still works
            # on the candidate (it doesn't depend on the parent).
            self._parent_error = str(exc)

    async def __call__(
        self,
        tool_name: str,
        args: Dict[str, Any],
        context: Optional[LLMToolCallContext] = None,
    ) -> Dict[str, Any]:
        """Dispatch a tool call by name.

        WHAT:
            Implements the :data:`LLMToolExecutor` signature. Routes to
            :meth:`verify_candidate` for the merged tool. Unknown tool
            names return a structured error.

        Args:
            tool_name: Tool name from the LLM (must be
                :data:`VERIFY_CANDIDATE_TOOL_NAME`).
            args: JSON-decoded arguments dict (validated downstream).
            context: Optional :class:`LLMToolCallContext`. Currently
                unused inside the executor — the parent expression and
                seed are baked into ``self`` instead, so the context is
                informational.

        Returns:
            Dict[str, Any]: Tool result dict (caller will JSON-serialize
            into the tool message).

        Raises:
            None — every error path returns a dict with
            ``valid: False`` and an ``error`` field.

        Called by:
            - :meth:`OpenAILLM._execute_tool` (via the
              :data:`LLMToolExecutor` callable signature).

        Calls:
            - :meth:`verify_candidate`.
        """
        if tool_name == VERIFY_CANDIDATE_TOOL_NAME:
            return self.verify_candidate(args)
        # Unknown name — should never happen if specs and executor are
        # in sync, but we surface a structured error rather than raising
        # to keep the LLM's tool loop alive.
        return {"valid": False, "error": f"Unknown tool '{tool_name}'", "error_type": "unknown_tool"}

    # ------- verify_candidate (merged) -------

    def verify_candidate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Single-call syntax + (optional) semantic equivalence check.

        WHAT:
            Always runs the syntax / type / variable-scoping check on
            ``candidate_expression`` first. If it passes AND the caller
            wants semantics (``check_semantics=true``, default) AND the
            executor was constructed with ``random_semantics_enabled=True``,
            also runs the randomized equivalence trials against the
            parent. Returns a unified envelope holding both sub-results.

            Designed so the LLM can validate a candidate end-to-end in
            one tool round instead of calling separate syntax / semantics
            tools sequentially. Total token cost drops by roughly a third
            on the common path because there's no extra round-trip
            between the two checks.

        Args:
            args: Dict from the LLM. Required:
              - ``candidate_expression: str``.
              Optional (semantics-only):
              - ``check_semantics: bool`` (default True; ignored / forced
                False when ``random_semantics_enabled=False`` at construction)
              - ``left_adapter``, ``right_adapter`` (each
                ``"identity" | "input_projection"``; default ``"identity"``).
                Both are *optional* in the merged tool — when omitted,
                identity/identity is used. (The legacy split tool required
                explicit adapters; the merged tool relaxes that to keep
                the common path low-friction.)
              - ``trials: int``, ``min_pass_rate: float``, ``seed: int``,
                ``try_all_adapter_combinations: bool``.

        Returns:
            Dict[str, Any]: Unified envelope:

                {
                    "valid": bool,                    # overall pass
                    "checks_performed": [...],        # subset of ["syntax", "semantics"]
                    "syntax": {...},                  # always present
                    "semantics": {...} or null,       # null if skipped
                    "summary": "<short text>"
                }

        Raises:
            None — every error path is structured into the envelope.

        Called by:
            - :meth:`__call__` (LLM tool dispatch).

        Calls:
            - :meth:`verify_syntax` (always),
            - :meth:`verify_random_semantics` (when semantics requested).
        """
        candidate = args.get("candidate_expression")
        # Step 1: syntax / type / variable scoping. Cheap precondition.
        syntax_result = self.verify_syntax({"candidate_expression": candidate})

        # If syntax fails, semantics is meaningless — short-circuit.
        if not syntax_result.get("valid", False):
            return {
                "valid": False,
                "checks_performed": [_SYNTAX_CHECK_NAME],
                "syntax": syntax_result,
                "semantics": None,
                "summary": (
                    "Syntax check failed; semantic check skipped. "
                    f"error_type={syntax_result.get('error_type', 'unknown')}"
                ),
            }

        # Decide whether to run the semantic half. Three gates:
        # (a) the executor was constructed with semantics enabled,
        # (b) the caller didn't explicitly opt out via check_semantics=False.
        # When (a) is False we silently skip semantics regardless of (b),
        # so a config that disables random_semantics is honoured.
        check_semantics_arg = args.get("check_semantics", True)
        run_semantics = (
            self._random_semantics_enabled
            and bool(check_semantics_arg)
        )
        if not run_semantics:
            return {
                "valid": True,
                "checks_performed": [_SYNTAX_CHECK_NAME],
                "syntax": syntax_result,
                "semantics": None,
                "summary": (
                    "Syntax check passed; semantic check skipped "
                    f"(check_semantics={bool(check_semantics_arg)}, "
                    f"random_semantics_enabled={self._random_semantics_enabled})."
                ),
            }

        # Step 2: semantic equivalence under adapters. The merged tool
        # makes adapters optional (default identity/identity); the legacy
        # split tool required them. Forward whatever we got — including
        # any explicit ``left_adapter``/``right_adapter`` — to the
        # underlying ``verify_random_semantics`` method.
        semantic_args = dict(args)
        # ``check_semantics`` is a merged-tool-only field; the underlying
        # ``verify_random_semantics`` doesn't expect it.
        semantic_args.pop("check_semantics", None)
        # Default adapters when the LLM omits them. The legacy strict-mode
        # behaviour was "both adapters required" — we relax it here so the
        # default tool call ("just call verify_candidate with the code")
        # still produces a useful semantic check.
        semantic_args.setdefault("left_adapter", "identity")
        semantic_args.setdefault("right_adapter", "identity")
        semantic_result = self.verify_random_semantics(semantic_args)

        # Roll up overall validity. The semantic check sets
        # ``equivalent_on_samples`` for strict equivalence, or
        # ``meets_min_pass_rate`` if the LLM asked for a softer threshold.
        semantic_pass = bool(
            semantic_result.get("valid", False)
            and semantic_result.get("meets_min_pass_rate", False)
        )
        overall_valid = bool(syntax_result.get("valid", False) and semantic_pass)
        if overall_valid:
            summary = (
                f"All checks passed. type={syntax_result.get('type')}, "
                f"pass_rate={semantic_result.get('pass_rate')}, "
                f"adapters={semantic_result.get('selected_adapter_combination')}"
            )
        elif not semantic_pass:
            summary = (
                "Syntax passed but semantic check did not meet threshold "
                f"(pass_rate={semantic_result.get('pass_rate')}, "
                f"min_pass_rate={semantic_result.get('min_pass_rate')}). "
                "Inspect 'failures' for counter-examples."
            )
        else:
            summary = "Mixed result; see 'syntax' and 'semantics' for details."

        return {
            "valid": overall_valid,
            "checks_performed": [_SYNTAX_CHECK_NAME, _SEMANTICS_CHECK_NAME],
            "syntax": syntax_result,
            "semantics": semantic_result,
            "summary": summary,
        }

    # ------- verify_syntax -------

    def verify_syntax(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Validate syntax, types, and variable names of a candidate expression.

        WHAT:
            Performs four progressively-deeper checks, returning
            structured errors at each step:

            1. **Argument shape**: ``candidate_expression`` must be a
               non-empty string under ``max_candidate_chars``.
            2. **Lane-extraction guard**: rejects ``(expr)_0`` /
               ``(expr)[0]`` style — a common LLM hallucination because
               those forms exist in other DSLs but not in VecLang.
               Caught by regex BEFORE parsing so the error message is
               targeted (the parser would otherwise produce a confusing
               syntax error).
            3. **Parse + type-check**: ``_parse_and_validate``. Each
               error class (``ParseError``, ``ValidationError``,
               anything else) maps to a distinct ``error_type`` so the
               LLM can react appropriately.
            4. **Variable scoping**: candidate must not introduce
               variables that don't appear in the parent. This prevents
               the LLM from inventing fake input names that the
               evaluator can't bind.

        Args:
            args: Dict from the LLM. Required: ``candidate_expression: str``.

        Returns:
            Dict[str, Any]: On success::

                {
                    "valid": True, "expression_chars": int,
                    "node_count": int, "type": "scalar"|"vector[N]",
                    "variables": [...], "variable_count": int,
                }

            On failure: ``{"valid": False, "error": str,
            "error_type": str, "expression_chars": int, ...extras}``.

        Raises:
            None.

        Called by:
            - :meth:`__call__` (LLM tool dispatch),
            - :meth:`verify_random_semantics` (uses it as a syntax gate
              before semantic comparison).

        Calls:
            - :func:`_parse_and_validate`,
            - :func:`collect_variables`,
            - :func:`walk` (node count),
            - :func:`_type_to_string`.
        """
        candidate = args.get("candidate_expression")
        # Step 1: argument shape.
        if not isinstance(candidate, str):
            return {"valid": False, "error": "candidate_expression must be a string", "error_type": "bad_arguments"}
        if not candidate.strip():
            return {"valid": False, "error": "candidate_expression is empty", "error_type": "empty_expression"}
        if len(candidate) > self.runtime_cfg.max_candidate_chars:
            return {
                "valid": False,
                "error": f"candidate_expression too long ({len(candidate)} > {self.runtime_cfg.max_candidate_chars})",
                "error_type": "length_limit",
            }

        # Reject common LLM mistake: lane extraction syntax
        # The two regexes detect ``)_<digits>`` and ``)[<digits>]``
        # patterns at the end of a parenthesized expression. These look
        # like array indexing in other languages but are not part of
        # VecLang — caught here so we can give a targeted hint instead
        # of an opaque parse error.
        if re.search(r"\)\s*_\d+", candidate) or re.search(r"\)\s*\[\s*\d+\s*\]", candidate):
            return {
                "valid": False,
                "error": (
                    "Lane extraction syntax is not valid VecLang (e.g. '(expr)_0' or '(expr)[0]'). "
                    "Build vectors explicitly with Vec(...) and use vector operators."
                ),
                "error_type": "unsupported_lane_extraction",
                "expression_chars": len(candidate),
            }

        try:
            expr, type_info = _parse_and_validate(candidate)
        except ParseError as exc:
            # Surface error_type=parse_error so the LLM knows it's a
            # syntactic problem (vs. a semantic one).
            return {"valid": False, "error": str(exc), "error_type": "parse_error", "expression_chars": len(candidate)}
        except ValidationError as exc:
            # Type-checker failure — distinct ``error_type`` so the model
            # can target the fix (e.g. fix vector lane width).
            return {"valid": False, "error": str(exc), "error_type": "semantic_validation_error", "expression_chars": len(candidate)}
        except Exception as exc:
            # Catch-all for unexpected backend errors.
            return {"valid": False, "error": str(exc), "error_type": "unexpected_error", "expression_chars": len(candidate)}

        # Variable safety: reject new variables not in parent
        # Mutations should reuse parent variables; introducing a fresh
        # name almost always indicates the LLM is hallucinating an input.
        variables = sorted(collect_variables(expr))
        if self._parent_expr is not None:
            parent_variables = sorted(collect_variables(self._parent_expr))
            candidate_only = sorted(set(variables) - set(parent_variables))
            if candidate_only:
                return {
                    "valid": False,
                    "error": f"candidate introduces unknown variable names: {', '.join(candidate_only)}",
                    "error_type": "new_variable_names",
                    "expression_chars": len(candidate),
                    "candidate_only_variables": candidate_only,
                    "parent_variables": parent_variables,
                }

        # All checks passed — produce a "successful" report carrying
        # useful stats (node count, type, vars) the LLM can reason about.
        node_count = sum(1 for _ in walk(expr))
        return {
            "valid": True,
            "expression_chars": len(candidate),
            "node_count": node_count,
            "type": _type_to_string(type_info),
            "variables": variables,
            "variable_count": len(variables),
        }

    # ------- verify_random_semantics -------

    def verify_random_semantics(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Compare candidate against parent via randomized testing with adapters.

        WHAT:
            End-to-end semantic equivalence check:

            1. Syntax-gate the candidate via :meth:`verify_syntax`.
               Failure short-circuits with the syntax result wrapped.
            2. Refuse to run if the parent itself is invalid.
            3. Re-parse the candidate (cheap; we already know it parses).
            4. Clamp/coerce ``trials`` (1..256), ``min_pass_rate``
               (0..1), and ``seed``.
            5. Require both ``left_adapter`` and ``right_adapter`` —
               we made them explicit so the LLM has to think about
               output shape.
            6. Build the adapter search space (one combo, or three if
               ``try_all_adapter_combinations``).
            7. Run :meth:`_run_random_semantics_for_contract` for each
               combo.
            8. Pick the "best" result — preferring one that meets the
               threshold, then the highest pass rate, then the first
               attempt.
            9. Assemble a verbose response dict with per-combo
               diagnostics so the LLM can pick a different adapter on
               its next turn.

        Args:
            args: Dict from the LLM. Required:
                ``candidate_expression``, ``left_adapter``, ``right_adapter``.
                Optional: ``trials``, ``min_pass_rate``, ``seed``,
                ``try_all_adapter_combinations``.

        Returns:
            Dict[str, Any]: Diagnostic report (see code for full schema).

        Raises:
            None — all errors flow through ``valid: False`` returns.

        Called by:
            - :meth:`__call__` (LLM tool dispatch).

        Calls:
            - :meth:`verify_syntax` (gate),
            - :func:`_parse_and_validate`,
            - :func:`_clamp_int`, :func:`_normalize_adapter_choice`,
              :func:`_adapter_search_space`, :func:`collect_variables`,
              :func:`_type_to_string`,
            - :meth:`_run_random_semantics_for_contract` (the actual
              trial runner).
        """
        candidate = args.get("candidate_expression")
        if not isinstance(candidate, str):
            return {"valid": False, "error": "candidate_expression must be a string", "error_type": "bad_arguments"}

        # Syntax gate first
        # Reuse :meth:`verify_syntax` so the LLM sees one unified set of
        # error_type values whether it called syntax directly or
        # implicitly via this method.
        syntax_result = self.verify_syntax({"candidate_expression": candidate})
        if not syntax_result.get("valid", False):
            return {"valid": False, "error": "candidate failed syntax/type checks", "syntax_result": syntax_result}

        # Parent must have parsed cleanly in __init__; otherwise we have
        # nothing to compare against.
        if self._parent_error is not None or self._parent_expr is None or self._parent_type is None:
            return {"valid": False, "error": "parent expression is invalid", "parent_error": self._parent_error}

        try:
            candidate_expr, candidate_type = _parse_and_validate(candidate)
        except Exception as exc:
            # Should not happen — syntax gate already passed — but be
            # defensive in case of races / non-determinism.
            return {"valid": False, "error": str(exc), "error_type": "candidate_parse_failed"}

        # Clamp trials into a sane range. 256 upper bound keeps total
        # runtime under a few seconds even for moderately complex exprs.
        trials = _clamp_int(args.get("trials"), default=self.runtime_cfg.trials, minimum=1, maximum=256)
        # min_pass_rate: defaults to runtime_cfg.default_min_pass_rate (1.0).
        # Coerced to float and clamped to [0, 1] regardless of LLM input.
        min_pass_rate_raw = args.get("min_pass_rate", self.runtime_cfg.default_min_pass_rate)
        min_pass_rate = max(0.0, min(1.0, float(min_pass_rate_raw) if isinstance(min_pass_rate_raw, (int, float)) else self.runtime_cfg.default_min_pass_rate))

        # Seed precedence: explicit per-call > executor-level default.
        seed = args.get("seed", self.seed)
        if not isinstance(seed, int):
            seed = self.seed

        # Adapters are required
        # Forcing the LLM to pass both adapters explicitly was a
        # deliberate prompt-engineering decision: it makes the model
        # commit to a hypothesis about output shape (instead of
        # inadvertently relying on a default that hides shape bugs).
        if "left_adapter" not in args or "right_adapter" not in args:
            return {
                "valid": False,
                "error": "left_adapter and right_adapter must be provided explicitly (identity or input_projection)",
                "error_type": "bad_adapter",
            }

        left_adapter, left_error = _normalize_adapter_choice(args.get("left_adapter"), default="identity")
        right_adapter, right_error = _normalize_adapter_choice(args.get("right_adapter"), default="identity")
        if left_error or right_error or left_adapter is None or right_adapter is None:
            return {"valid": False, "error": left_error or right_error or "invalid adapter arguments", "error_type": "bad_adapter"}

        # Optional escape hatch: try several adapter combos and pick the
        # best. Useful when the LLM isn't sure which is appropriate.
        try_all = bool(args.get("try_all_adapter_combinations", False))
        adapter_combos = _adapter_search_space(left_adapter=left_adapter, right_adapter=right_adapter, try_all_adapter_combinations=try_all)

        # Prepare the variable union once (used to seed the env for both
        # parent and candidate evaluations — so identical envs are fed
        # to both sides).
        parent_vars: Set[str] = collect_variables(self._parent_expr)
        candidate_vars: Set[str] = collect_variables(candidate_expr)
        all_vars = sorted(parent_vars | candidate_vars)
        # Pre-compute the type-match flag for the response. Type mismatch
        # doesn't necessarily fail the comparison (adapters can bridge),
        # but the diagnostic is helpful.
        type_match = candidate_type.kind == self._parent_type.kind and candidate_type.vec_len == self._parent_type.vec_len

        attempts: List[Dict[str, Any]] = []
        # One trial run per adapter combo. We run them sequentially with
        # the same seed so results are deterministic and comparable.
        for attempt_left, attempt_right in adapter_combos:
            attempts.append(self._run_random_semantics_for_contract(
                candidate_expr=candidate_expr, candidate_type=candidate_type,
                parent_vars=parent_vars, candidate_vars=candidate_vars, all_vars=all_vars,
                left_adapter=attempt_left, right_adapter=attempt_right,
                trials=trials, min_pass_rate=min_pass_rate, seed=seed,
            ))

        # Pick the "best" attempt:
        #   1. Any attempt that met the min_pass_rate threshold.
        #   2. Else: the attempt with the highest pass_rate (tie-break
        #      by fewest failures).
        #   3. Else: the first attempt (preserves diagnostics for the
        #      pathological case where every adapter combo was invalid).
        successful = next((e for e in attempts if e.get("status") == "evaluated" and e.get("meets_min_pass_rate")), None)
        evaluated = [e for e in attempts if e.get("status") == "evaluated"]
        best = successful
        if best is None and evaluated:
            best = max(evaluated, key=lambda e: (float(e.get("pass_rate", 0.0)), -int(e.get("failed", 0))))
        if best is None and attempts:
            best = attempts[0]
        if best is None:
            # Should be unreachable (we always have at least one combo)
            # but defensive.
            return {"valid": False, "error": "semantic checks did not run", "error_type": "unexpected_error"}

        # Build the verbose diagnostic envelope. The LLM uses many of
        # these fields (failures, pass_rate, attempted_adapter_combinations)
        # to decide what to do next.
        response = {
            "valid": True,
            "type_match": type_match,
            "equivalent_on_samples": bool(best.get("equivalent_on_samples", False)),
            "trials": int(best.get("trials", 0)),
            "passed": int(best.get("passed", 0)),
            "failed": int(best.get("failed", 0)),
            "pass_rate": float(best.get("pass_rate", 0.0)),
            "min_pass_rate": min_pass_rate,
            "meets_min_pass_rate": bool(best.get("meets_min_pass_rate", False)),
            "shared_variables": best.get("shared_variables", sorted(parent_vars & candidate_vars)),
            "candidate_only_variables": best.get("candidate_only_variables", sorted(candidate_vars - parent_vars)),
            "parent_only_variables": best.get("parent_only_variables", sorted(parent_vars - candidate_vars)),
            "failures": best.get("failures", []),
            "adapter_selection": {"left": left_adapter, "right": right_adapter},
            "try_all_adapter_combinations": try_all,
            "selected_adapter_combination": best.get("adapter_combination"),
            "selected_contract_name": best.get("contract_name"),
            "adapter_search_succeeded": successful is not None,
            "attempted_adapter_combinations": attempts,
        }
        if successful is None:
            # Add a top-level human-readable error so the LLM can quickly
            # identify the failure mode (no valid combo / shape mismatch /
            # threshold not met).
            if not evaluated:
                response["error"] = "No adapter combination was valid for the expression shapes."
            elif not type_match:
                response["error"] = (
                    f"Type mismatch: parent={_type_to_string(self._parent_type)} "
                    f"candidate={_type_to_string(candidate_type)}"
                )
            else:
                response["error"] = "No adapter combination met semantic pass criteria."
        return response

    def _run_random_semantics_for_contract(
        self, *, candidate_expr: Expr, candidate_type: TypeInfo,
        parent_vars: Set[str], candidate_vars: Set[str], all_vars: List[str],
        left_adapter: AdapterChoice, right_adapter: AdapterChoice,
        trials: int, min_pass_rate: float, seed: int,
    ) -> Dict[str, Any]:
        """Run ``trials`` random comparisons of parent vs. candidate under one adapter pair.

        WHAT:
            Per trial:
              - Sample integers for every variable in
                ``all_vars`` from
                ``[runtime_cfg.min_value, runtime_cfg.max_value]``.
              - Evaluate parent and candidate in that env.
              - Apply the parent's adapter (``resolved.left``) to parent
                output and the candidate's adapter (``resolved.right``)
                to candidate output.
              - If they match: increment ``passed``.
              - If they differ: record a failure (capped at
                ``max_failures_reported``).
              - If anything throws: record an error failure.

            Returns a dict with the per-contract summary stats.

        Args:
            candidate_expr: Parsed candidate AST.
            candidate_type: Top-level type of the candidate.
            parent_vars: Variables in the parent.
            candidate_vars: Variables in the candidate.
            all_vars: Sorted union (env keys).
            left_adapter, right_adapter: This call's specific adapter pair.
            trials: Number of random samples.
            min_pass_rate: Threshold for the "meets_min_pass_rate" flag.
            seed: Deterministic RNG seed.

        Returns:
            Dict[str, Any]: Status + counts. ``status="evaluated"`` on
            success, ``status="invalid_adapter_contract"`` if the
            adapter pair can't be resolved for these widths.

        Raises:
            None — all per-trial exceptions are recorded as failures.

        Called by:
            - :meth:`verify_random_semantics`.

        Calls:
            - :func:`_build_adapter_contract`,
            - :func:`_type_width`,
            - :func:`evaluate_expr`,
            - :func:`apply_adapter_values`,
            - :func:`_values_equal`,
            - :func:`_preview_value`.
        """
        # Internal invariant: ``verify_random_semantics`` already guarded
        # against missing parent state, so these must be set here.
        assert self._parent_expr is not None and self._parent_type is not None

        contract = _build_adapter_contract(left_adapter, right_adapter)
        adapter_combo = {"left": left_adapter, "right": right_adapter}
        try:
            # ``contract.resolve`` validates the adapter pair against
            # both sides' widths (e.g. input_projection requires a
            # vector). A ContractError here means this combo is simply
            # not applicable — we return a structured "skip" so the
            # caller can try the next combo.
            resolved = contract.resolve(_type_width(self._parent_type), _type_width(candidate_type))
        except ContractError as exc:
            return {
                "status": "invalid_adapter_contract", "contract_name": contract.name,
                "adapter_combination": adapter_combo, "error": str(exc),
                "trials": 0, "passed": 0, "failed": 0, "pass_rate": 0.0,
                "min_pass_rate": min_pass_rate, "equivalent_on_samples": False,
                "meets_min_pass_rate": False, "failures": [],
            }

        # Local RNG seeded per call so identical (seed, contract) pairs
        # produce identical envs across runs (important for reproducible
        # debugging).
        rng = random.Random(seed)
        passed = 0
        failures: List[Dict[str, Any]] = []

        for trial in range(trials):
            # Build the random env. SAME env is used for both parent and
            # candidate to ensure a fair comparison.
            env = {var: rng.randint(self.runtime_cfg.min_value, self.runtime_cfg.max_value) for var in all_vars}
            try:
                parent_value = _as_value_vector(evaluate_expr(self._parent_expr, env))
                candidate_value = _as_value_vector(evaluate_expr(candidate_expr, env))
                # Apply each side's adapter to its raw evaluator output
                # before comparison. ``apply_adapter_values`` may e.g.
                # project a vector onto a smaller width.
                expected = apply_adapter_values(resolved.left, parent_value)
                actual = apply_adapter_values(resolved.right, candidate_value)
                if _values_equal(expected, actual):
                    passed += 1
                    continue
                # Mismatch — record as a failure (capped to keep the
                # response payload small).
                if len(failures) < self.runtime_cfg.max_failures_reported:
                    failures.append({"trial": trial, "env": env, "expected": _preview_value(expected), "actual": _preview_value(actual)})
            except Exception as exc:
                # Evaluator threw (division by zero, undefined op, etc.).
                # Record as a failure with the error string so the LLM
                # can see why.
                if len(failures) < self.runtime_cfg.max_failures_reported:
                    failures.append({"trial": trial, "env": env, "error": str(exc)})

        failed = trials - passed
        # Note: ``trials`` is guaranteed >= 1 by the clamp upstream, so
        # this division is safe.
        pass_rate = float(passed) / float(trials)
        return {
            "status": "evaluated", "contract_name": contract.name,
            "adapter_combination": adapter_combo,
            "trials": trials, "passed": passed, "failed": failed,
            "pass_rate": pass_rate, "min_pass_rate": min_pass_rate,
            # ``equivalent_on_samples`` is the strictest signal: 100%
            # agreement on this contract.
            "equivalent_on_samples": failed == 0,
            "meets_min_pass_rate": pass_rate >= min_pass_rate,
            "failures": failures,
            "shared_variables": sorted(parent_vars & candidate_vars),
            "candidate_only_variables": sorted(candidate_vars - parent_vars),
            "parent_only_variables": sorted(parent_vars - candidate_vars),
        }


# ---------------------------------------------------------------------------
# Tool specification builders
# ---------------------------------------------------------------------------

def build_mutation_tool_specs(
    *, syntax_tool_enabled: bool, random_semantics_tool_enabled: bool,
) -> List[LLMToolSpec]:
    """Build the OpenAI-compatible spec for the merged ``verify_candidate`` tool.

    WHAT:
        Returns a single-element list containing the merged tool spec
        when at least one sub-check (syntax or random_semantics) is
        enabled, or an empty list when both are disabled. The spec's
        parameter set scales with what's enabled:

        - When *only* syntax is enabled, the spec exposes only
          ``candidate_expression`` — there's no point letting the LLM
          set ``check_semantics`` or adapter fields when semantics
          can't run.
        - When semantics is enabled (with or without an explicit syntax
          flag — semantics implies syntax), the spec exposes the full
          parameter surface: ``check_semantics`` (default true),
          adapters (each defaulting to ``identity`` when omitted),
          trials, min_pass_rate, seed, try_all_adapter_combinations.

        This is the "Round-3 merge": the previous design exposed
        ``verify_syntax`` and ``verify_random_semantics`` as separate
        tools, which led the LLM to call them sequentially across two
        rounds. The merged tool covers both checks in one round and
        roughly halves the average tool-round count, even though it
        does not (and cannot) restore true ``n=N`` batching.

    Args:
        syntax_tool_enabled: When False AND
            ``random_semantics_tool_enabled`` is also False, no tool is
            emitted.
        random_semantics_tool_enabled: When False, the spec drops the
            ``check_semantics`` / adapter / trials fields and behaves
            as a syntax-only check.

    Returns:
        List[LLMToolSpec]: Zero or one items.

    Raises:
        None.

    Called by:
        - :func:`build_mutation_tools_and_executor`.
        - ``fhe_evolve.process_parallel`` (indirectly through
          :func:`build_mutation_tools_and_executor`).
    """
    if not (syntax_tool_enabled or random_semantics_tool_enabled):
        return []

    properties: Dict[str, Any] = {
        "candidate_expression": {
            "type": "string",
            "description": "Full candidate VecLang expression to validate.",
        }
    }
    required = ["candidate_expression"]

    if random_semantics_tool_enabled:
        # Full surface: syntax (always run) + optional semantic trials.
        properties.update({
            "check_semantics": {
                "type": "boolean",
                "description": (
                    "When true (default), additionally run randomized "
                    "equivalence trials against the parent expression "
                    "after the syntax check passes. Set to false to "
                    "run a quick syntax-only sanity check."
                ),
            },
            "left_adapter": {
                "type": "string",
                "enum": list(_ALLOWED_ADAPTERS),
                "description": (
                    "Adapter applied to the parent's output before "
                    "comparison. Defaults to 'identity' when omitted."
                ),
            },
            "right_adapter": {
                "type": "string",
                "enum": list(_ALLOWED_ADAPTERS),
                "description": (
                    "Adapter applied to the candidate's output before "
                    "comparison. Defaults to 'identity' when omitted."
                ),
            },
            "trials": {
                "type": "integer",
                "minimum": 1,
                "maximum": 256,
                "description": "Number of random equivalence tests (clamped server-side).",
            },
            "min_pass_rate": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Threshold for semantic quality (1.0 = strict equivalence on samples).",
            },
            "seed": {
                "type": "integer",
                "description": "Deterministic seed for the random env. Falls back to the executor seed when omitted.",
            },
            "try_all_adapter_combinations": {
                "type": "boolean",
                "description": "If true, also probe (identity,identity) and (identity,input_projection) in addition to the supplied adapter pair.",
            },
        })
        description = (
            "Validate the candidate expression in one call: syntax + types + variable scoping (always), "
            "and randomized semantic equivalence with the parent under adapter contracts (when "
            "check_semantics is true, the default). Returns a unified envelope with both sub-results — "
            "you do not need a second tool call to cover semantics. Use check_semantics=false for a "
            "quick syntax-only sanity check."
        )
    else:
        # Syntax-only surface: keep the schema minimal so the LLM can't
        # ask for semantic fields that won't be honoured.
        description = (
            "Validate the candidate expression: syntax + types + variable scoping. "
            "Returns error details when invalid. Semantic equivalence checking is disabled in this build."
        )

    return [LLMToolSpec(
        name=VERIFY_CANDIDATE_TOOL_NAME,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    )]


def build_mutation_tools_and_executor(
    parent_expression: str, *,
    runtime_cfg: MutationToolRuntimeConfig,
    seed: Optional[int],
    syntax_tool_enabled: bool,
    random_semantics_tool_enabled: bool,
) -> Tuple[List[LLMToolSpec], LLMToolExecutor]:
    """Factory: obtain tool specs + bound executor in one call.

    WHAT:
        Convenience wrapper that does the two things every caller needs:
          1. :func:`build_mutation_tool_specs` — the schemas to declare
             on the LLM call.
          2. :class:`MutationToolExecutor` — bound to the parent
             expression, seed, and runtime config.

        Returns the pair as a tuple, ready to feed into
        ``LLMEnsemble.generate_with_context(tools=..., tool_executor=...)``.

    Args:
        parent_expression: VecLang source of the program being mutated.
            Forwarded into the executor's ``__init__``.
        runtime_cfg: Trial / value-range / size-limit knobs.
        seed: Optional deterministic RNG seed (None coerces to 0 inside
            the executor).
        syntax_tool_enabled: Whether to expose ``verify_syntax``.
        random_semantics_tool_enabled: Whether to expose
            ``verify_random_semantics``.

    Returns:
        Tuple[List[LLMToolSpec], LLMToolExecutor]:
          - The list of specs (0..2 items).
          - The :class:`MutationToolExecutor` instance (also satisfies
            the :data:`LLMToolExecutor` callable type).

    Raises:
        None directly; the executor's constructor swallows parser errors
        on the parent.

    Called by:
        - ``fhe_evolve.process_parallel._evaluate_program`` (around
          line 486).

    Calls:
        - :func:`build_mutation_tool_specs`,
        - :class:`MutationToolExecutor` constructor.
    """
    tool_specs = build_mutation_tool_specs(
        syntax_tool_enabled=syntax_tool_enabled,
        random_semantics_tool_enabled=random_semantics_tool_enabled,
    )
    executor = MutationToolExecutor(
        parent_expression=parent_expression,
        runtime_cfg=runtime_cfg,
        seed=seed,
        random_semantics_enabled=random_semantics_tool_enabled,
    )
    return tool_specs, executor
