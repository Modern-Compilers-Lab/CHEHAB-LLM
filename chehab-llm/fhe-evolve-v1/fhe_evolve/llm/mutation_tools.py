"""
Mutation-time tools exposed to LLMs for syntax and semantic self-repair.

Two tools are available via OpenAI tool-calling protocol:

1. verify_syntax — Validates VecLang syntax, type-correctness, and variable consistency.
   Fast and deterministic. Catches parse errors, type errors, unknown variables,
   and lane-extraction syntax misuse.

2. verify_random_semantics — Compares candidate against parent via randomized testing
   with output adapters (identity / input_projection). Catches semantic regressions
   before the expensive compiler evaluation.

These tools run inside the LLM generation loop (not post-generation), giving the LLM
immediate feedback and the ability to self-correct within a single API call.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from fhe_evolve.llm.base import LLMToolCallContext, LLMToolExecutor, LLMToolSpec
from fhe_evolve.veclang_tools.ast import Expr, walk
from fhe_evolve.veclang_tools.contracts import (
    ContractError,
    EquivalenceContract,
    OutputAdapter,
    apply_adapter_values,
)
from fhe_evolve.veclang_tools.parser import ParseError, parse_sexpr
from fhe_evolve.veclang_tools.semantics import (
    ValidationError,
    TypeInfo,
    collect_variables,
    evaluate_expr,
    validate_chehab,
)

VERIFY_SYNTAX_TOOL_NAME = "verify_syntax"
VERIFY_RANDOM_SEMANTICS_TOOL_NAME = "verify_random_semantics"
AdapterChoice = Literal["identity", "input_projection"]
_ALLOWED_ADAPTERS: Tuple[AdapterChoice, ...] = ("identity", "input_projection")


@dataclass(frozen=True)
class MutationToolRuntimeConfig:
    """Runtime controls for mutation tool behavior."""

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
    if type_info.kind == "scalar":
        return "scalar"
    return f"vector[{type_info.vec_len}]"


def _parse_and_validate(expression: str) -> Tuple[Expr, TypeInfo]:
    expr = parse_sexpr(expression)
    type_info = validate_chehab(expr)
    return expr, type_info


def _clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    if not isinstance(value, int):
        return default
    return max(minimum, min(maximum, value))


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _preview_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_preview_value(v) for v in value[:8]]
    return value


def _type_width(type_info: TypeInfo) -> int:
    if type_info.kind == "scalar":
        return 1
    return int(type_info.vec_len or 0)


def _as_value_vector(value: Any) -> List[int]:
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
    if value is None:
        return default, None
    if not isinstance(value, str):
        return None, "adapter must be a string"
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
    if not try_all_adapter_combinations:
        return [(left_adapter, right_adapter)]
    candidates: List[Tuple[AdapterChoice, AdapterChoice]] = [
        (left_adapter, right_adapter),
        ("identity", "identity"),
        ("identity", "input_projection"),
    ]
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
    """

    def __init__(
        self,
        parent_expression: str,
        runtime_cfg: MutationToolRuntimeConfig,
        seed: Optional[int] = None,
    ):
        self.parent_expression = parent_expression
        self.runtime_cfg = runtime_cfg
        self.seed = seed if isinstance(seed, int) else 0

        self._parent_expr: Optional[Expr] = None
        self._parent_type: Optional[TypeInfo] = None
        self._parent_error: Optional[str] = None

        try:
            self._parent_expr, self._parent_type = _parse_and_validate(parent_expression)
        except Exception as exc:
            self._parent_error = str(exc)

    async def __call__(
        self,
        tool_name: str,
        args: Dict[str, Any],
        context: Optional[LLMToolCallContext] = None,
    ) -> Dict[str, Any]:
        if tool_name == VERIFY_SYNTAX_TOOL_NAME:
            return self.verify_syntax(args)
        if tool_name == VERIFY_RANDOM_SEMANTICS_TOOL_NAME:
            return self.verify_random_semantics(args)
        return {"valid": False, "error": f"Unknown tool '{tool_name}'", "error_type": "unknown_tool"}

    # ------- verify_syntax -------

    def verify_syntax(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Validate syntax, types, and variable names of a candidate expression."""
        candidate = args.get("candidate_expression")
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
            return {"valid": False, "error": str(exc), "error_type": "parse_error", "expression_chars": len(candidate)}
        except ValidationError as exc:
            return {"valid": False, "error": str(exc), "error_type": "semantic_validation_error", "expression_chars": len(candidate)}
        except Exception as exc:
            return {"valid": False, "error": str(exc), "error_type": "unexpected_error", "expression_chars": len(candidate)}

        # Variable safety: reject new variables not in parent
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
        """Compare candidate against parent via randomized testing with adapters."""
        candidate = args.get("candidate_expression")
        if not isinstance(candidate, str):
            return {"valid": False, "error": "candidate_expression must be a string", "error_type": "bad_arguments"}

        # Syntax gate first
        syntax_result = self.verify_syntax({"candidate_expression": candidate})
        if not syntax_result.get("valid", False):
            return {"valid": False, "error": "candidate failed syntax/type checks", "syntax_result": syntax_result}

        if self._parent_error is not None or self._parent_expr is None or self._parent_type is None:
            return {"valid": False, "error": "parent expression is invalid", "parent_error": self._parent_error}

        try:
            candidate_expr, candidate_type = _parse_and_validate(candidate)
        except Exception as exc:
            return {"valid": False, "error": str(exc), "error_type": "candidate_parse_failed"}

        trials = _clamp_int(args.get("trials"), default=self.runtime_cfg.trials, minimum=1, maximum=256)
        min_pass_rate_raw = args.get("min_pass_rate", self.runtime_cfg.default_min_pass_rate)
        min_pass_rate = max(0.0, min(1.0, float(min_pass_rate_raw) if isinstance(min_pass_rate_raw, (int, float)) else self.runtime_cfg.default_min_pass_rate))

        seed = args.get("seed", self.seed)
        if not isinstance(seed, int):
            seed = self.seed

        # Adapters are required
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

        try_all = bool(args.get("try_all_adapter_combinations", False))
        adapter_combos = _adapter_search_space(left_adapter=left_adapter, right_adapter=right_adapter, try_all_adapter_combinations=try_all)

        parent_vars: Set[str] = collect_variables(self._parent_expr)
        candidate_vars: Set[str] = collect_variables(candidate_expr)
        all_vars = sorted(parent_vars | candidate_vars)
        type_match = candidate_type.kind == self._parent_type.kind and candidate_type.vec_len == self._parent_type.vec_len

        attempts: List[Dict[str, Any]] = []
        for attempt_left, attempt_right in adapter_combos:
            attempts.append(self._run_random_semantics_for_contract(
                candidate_expr=candidate_expr, candidate_type=candidate_type,
                parent_vars=parent_vars, candidate_vars=candidate_vars, all_vars=all_vars,
                left_adapter=attempt_left, right_adapter=attempt_right,
                trials=trials, min_pass_rate=min_pass_rate, seed=seed,
            ))

        successful = next((e for e in attempts if e.get("status") == "evaluated" and e.get("meets_min_pass_rate")), None)
        evaluated = [e for e in attempts if e.get("status") == "evaluated"]
        best = successful
        if best is None and evaluated:
            best = max(evaluated, key=lambda e: (float(e.get("pass_rate", 0.0)), -int(e.get("failed", 0))))
        if best is None and attempts:
            best = attempts[0]
        if best is None:
            return {"valid": False, "error": "semantic checks did not run", "error_type": "unexpected_error"}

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
        assert self._parent_expr is not None and self._parent_type is not None

        contract = _build_adapter_contract(left_adapter, right_adapter)
        adapter_combo = {"left": left_adapter, "right": right_adapter}
        try:
            resolved = contract.resolve(_type_width(self._parent_type), _type_width(candidate_type))
        except ContractError as exc:
            return {
                "status": "invalid_adapter_contract", "contract_name": contract.name,
                "adapter_combination": adapter_combo, "error": str(exc),
                "trials": 0, "passed": 0, "failed": 0, "pass_rate": 0.0,
                "min_pass_rate": min_pass_rate, "equivalent_on_samples": False,
                "meets_min_pass_rate": False, "failures": [],
            }

        rng = random.Random(seed)
        passed = 0
        failures: List[Dict[str, Any]] = []

        for trial in range(trials):
            env = {var: rng.randint(self.runtime_cfg.min_value, self.runtime_cfg.max_value) for var in all_vars}
            try:
                parent_value = _as_value_vector(evaluate_expr(self._parent_expr, env))
                candidate_value = _as_value_vector(evaluate_expr(candidate_expr, env))
                expected = apply_adapter_values(resolved.left, parent_value)
                actual = apply_adapter_values(resolved.right, candidate_value)
                if _values_equal(expected, actual):
                    passed += 1
                    continue
                if len(failures) < self.runtime_cfg.max_failures_reported:
                    failures.append({"trial": trial, "env": env, "expected": _preview_value(expected), "actual": _preview_value(actual)})
            except Exception as exc:
                if len(failures) < self.runtime_cfg.max_failures_reported:
                    failures.append({"trial": trial, "env": env, "error": str(exc)})

        failed = trials - passed
        pass_rate = float(passed) / float(trials)
        return {
            "status": "evaluated", "contract_name": contract.name,
            "adapter_combination": adapter_combo,
            "trials": trials, "passed": passed, "failed": failed,
            "pass_rate": pass_rate, "min_pass_rate": min_pass_rate,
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
    """Build OpenAI-compatible tool specs for mutation-time verification."""
    specs: List[LLMToolSpec] = []

    if syntax_tool_enabled:
        specs.append(LLMToolSpec(
            name=VERIFY_SYNTAX_TOOL_NAME,
            description=(
                "Validate whether candidate_expression is syntactically and type-wise valid VecLang "
                "and does not introduce new variable names beyond the parent expression. "
                "Returns error details when invalid."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "candidate_expression": {"type": "string", "description": "Full candidate VecLang expression to validate."},
                },
                "required": ["candidate_expression"],
                "additionalProperties": False,
            },
        ))

    if random_semantics_tool_enabled:
        specs.append(LLMToolSpec(
            name=VERIFY_RANDOM_SEMANTICS_TOOL_NAME,
            description=(
                "Compare candidate_expression against the current parent expression on random samples "
                "under an adapter contract. Allowed adapters: identity, input_projection. "
                "Returns pass_rate, failing inputs, and adapter diagnostics."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "candidate_expression": {"type": "string", "description": "Full candidate VecLang expression."},
                    "trials": {"type": "integer", "minimum": 1, "maximum": 256, "description": "Number of random tests."},
                    "min_pass_rate": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Threshold for semantic quality."},
                    "seed": {"type": "integer", "description": "Deterministic seed for random assignments."},
                    "left_adapter": {"type": "string", "enum": ["identity", "input_projection"], "description": "Adapter for parent outputs."},
                    "right_adapter": {"type": "string", "enum": ["identity", "input_projection"], "description": "Adapter for candidate outputs."},
                    "try_all_adapter_combinations": {"type": "boolean", "description": "If true, try multiple adapter combinations."},
                },
                "required": ["candidate_expression", "left_adapter", "right_adapter"],
                "additionalProperties": False,
            },
        ))

    return specs


def build_mutation_tools_and_executor(
    parent_expression: str, *,
    runtime_cfg: MutationToolRuntimeConfig,
    seed: Optional[int],
    syntax_tool_enabled: bool,
    random_semantics_tool_enabled: bool,
) -> Tuple[List[LLMToolSpec], LLMToolExecutor]:
    """Factory: obtain tool specs + bound executor in one call."""
    tool_specs = build_mutation_tool_specs(
        syntax_tool_enabled=syntax_tool_enabled,
        random_semantics_tool_enabled=random_semantics_tool_enabled,
    )
    executor = MutationToolExecutor(
        parent_expression=parent_expression,
        runtime_cfg=runtime_cfg,
        seed=seed,
    )
    return tool_specs, executor
