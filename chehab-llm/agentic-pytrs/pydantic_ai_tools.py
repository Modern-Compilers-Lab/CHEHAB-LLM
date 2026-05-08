"""
Pydantic AI Tools for PyTRS - FHE Expression Optimization

This module provides Pydantic AI compatible tools for the PyTRS library,
enabling integration with Pydantic AI Agents for FHE optimization workflows.

Mirrors the prior LangChain implementation but uses native pydantic-ai
function tools with typed arguments (no JSON-string wrapping required).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic_ai import RunContext

from parser import parse_sexpr
from rules import create_rules, group_rules_from_dict
from cost import (
    calculate_cost,
    get_multiplicative_depth,
    get_normal_depth,
    rotations_cost,
    operations_cost,
)
from util import evaluate_expr, generate_random_assignments, collect_variables
from serializer import expr_to_str


# Rule descriptions kept verbatim from the LangChain version so the agent
# sees the same hints when listing applicable rules.
RULE_DESCRIPTIONS: Dict[str, str] = {
    "add-0-0+0": "Add zero identity: 0 -> (+ 0 0)",
    "mul-0-0x0": "Multiply zero identity: 0 -> (* 0 0)",
    "add-0-0-0": "Subtract zero identity: 0 -> (- 0 0)",
    "sub-0-0-0": "Subtract zero identity: 0 -> (- 0 0)",
    "mul-0-0*0": "Multiply zero identity: 0 -> (* 0 0)",
    "neg-0-0+0": "Negate zero identity: 0 -> (- 0)",
    "add-a-a+0": "Add zero right: a -> (+ a 0)",
    "mul-a-ax1": "Multiply one right: a -> (* a 1)",
    "add-a-a-0": "Subtract zero right: a -> (- a 0)",
    "sub-a-a-0": "Subtract zero right: a -> (- a 0)",
    "mul-a-a*1": "Multiply one right: a -> (* a 1)",
    "mul-deco-0": "Multiply decomposition: (* a b) -> (+ 0 (* a b))",
    "add-a*b-0+a*b": "Add multiplication decomposition: (* a b) -> (+ 0 (* a b))",
    "add-a-b-0+a-b": "Add subtraction decomposition: (- a b) -> (+ 0 (- a b))",
    "add--a-0+-a": "Add negation decomposition: (- a) -> (+ 0 (- a))",
    "sub-a*b-0-a*b": "Subtract multiplication decomposition: (* a b) -> (- 0 (* a b))",
    "sub-a+b-0-a+b": "Subtract addition decomposition: (+ a b) -> (- 0 (+ a b))",
    "sub--a-0--a": "Subtract negation decomposition: (- a) -> (- 0 (- a))",
    "mul-a+b-1-a+b": "Multiply addition by one: (+ a b) -> (* 1 (+ a b))",
    "mul-a-b-1-a-b": "Multiply subtraction by one: (- a b) -> (* 1 (- a b))",
    "add-vectorize": "Vectorize addition: (Vec (+ a0 b0) ...) -> (VecAdd (Vec a0 ...) (Vec b0 ...))",
    "mul-vectorize": "Vectorize multiplication: (Vec (* a0 b0) ...) -> (VecMul (Vec a0 ...) (Vec b0 ...))",
    "sub-vectorize": "Vectorize subtraction: (Vec (- a0 b0) ...) -> (VecMinus (Vec a0 ...) (Vec b0 ...))",
    "neg-vectorize": "Vectorize negation: (Vec (- a0) ...) -> (VecNeg (Vec a0 ...))",
    "distribute-mul-over-add": "Distribute multiplication over addition: a*(b+c) -> a*b + a*c",
    "distribute-mul-over-min": "Distribute multiplication over subtraction: a*(b-c) -> a*b - a*c",
    "factor-out-mul": "Factor out common multiplication: a*b + a*c -> a*(b+c)",
    "factor-out-mul_min": "Factor out common multiplication from subtraction: a*b - a*c -> a*(b-c)",
    "simplify-sub-negate": "Simplify subtraction of negation: x - (-y) -> x + y",
    "simplify-sub-negate-1": "Simplify addition of negation: x + (-y) -> x - y",
    "associativity": "Multiplication associativity: (* a0 (* b0 c0)) -> (* (* b0 c0) a0)",
    "commutativity": "Addition commutativity: (+ a0 (+ b0 c0)) -> (+ (+ b0 c0) c0)",
}


@dataclass
class PyTRSDeps:
    """Dependency container passed into the agent at run time.

    Holds the rule set used by the optimization tools. The agent receives this
    via RunContext, mirroring how PyTRSToolsManager surfaced rules in the
    LangChain version.
    """

    rules_file: str = "rules.txt"
    rules: Dict[str, Any] = field(default_factory=dict)
    grouped_rules: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, rules_file: str = "rules.txt") -> "PyTRSDeps":
        rules = create_rules(rules_file)
        return cls(
            rules_file=rules_file,
            rules=rules,
            grouped_rules=group_rules_from_dict(rules),
        )


def _clean_expression(expression: str) -> str:
    return expression.strip().strip("'\"")


def fhe_expression_analyzer(ctx: RunContext[PyTRSDeps], expression: str) -> str:
    """Analyze a VecLang/FHE expression for structure and FHE-specific cost metrics.

    Args:
        expression: VecLang expression in S-expression format (NOT AST). Use
            VecLang syntax like '(Vec (+ a b) (+ c d))' or '(+ (* a b) c)'.
            Operators allowed: + - *. Variables like 'in_0_0', 'v1_2'.

    Returns:
        JSON string containing validation status, extracted variables, and FHE
        cost metrics (multiplicative depth, rotations, operations, total cost).
    """
    try:
        clean = _clean_expression(expression)
        expr = parse_sexpr(clean)
        variables = list(collect_variables(expr))
        is_valid = expr.validate_expression(debug=False)

        if not is_valid:
            return json.dumps(
                {
                    "status": "invalid",
                    "expression": expression,
                    "error": "Expression failed validation",
                }
            )

        cost_metrics = {
            "total_cost": calculate_cost(expr),
            "multiplicative_depth": get_multiplicative_depth(expr),
            "normal_depth": get_normal_depth(expr),
            "rotations_cost": rotations_cost(expr),
            "operations_cost": operations_cost(expr),
        }

        return json.dumps(
            {
                "status": "valid",
                "expression": expression,
                "variables": variables,
                "cost_metrics": cost_metrics,
                "ast_representation": repr(expr),
            },
            indent=2,
        )

    except Exception as exc:
        return json.dumps(
            {"status": "error", "expression": expression, "error": str(exc)}
        )


def rule_match_finder(ctx: RunContext[PyTRSDeps], expression: str) -> str:
    """Discover all rewrite rules applicable to a VecLang expression.

    Args:
        expression: VecLang expression in S-expression format (NOT AST).

    Returns:
        JSON string listing each applicable rule, the number of matches,
        the first few match locations, and a short description.
    """
    try:
        clean = _clean_expression(expression)
        rules = ctx.deps.rules
        if not rules:
            return json.dumps({"status": "error", "message": "PyTRS rules not available"})

        expr = parse_sexpr(clean)
        current_cost = calculate_cost(expr)

        applicable_rules: List[Dict[str, Any]] = []
        for rule_name, rule in rules.items():
            try:
                matches = rule.find_matching_subexpressions(expr)
                if matches:
                    applicable_rules.append(
                        {
                            "rule_name": rule_name,
                            "num_matches": len(matches),
                            "match_locations": [str(match[0]) for match in matches[:3]],
                            "description": RULE_DESCRIPTIONS.get(
                                rule_name, f"Rule: {rule_name}"
                            ),
                        }
                    )
            except Exception:
                continue

        return json.dumps(
            {
                "status": "success",
                "expression": clean,
                "current_cost": current_cost,
                "applicable_rules": applicable_rules,
                "total_rules_found": len(applicable_rules),
            },
            indent=2,
        )

    except Exception as exc:
        return json.dumps(
            {"status": "error", "expression": expression, "error": str(exc)}
        )


def optimization_step(
    ctx: RunContext[PyTRSDeps],
    expression: str,
    rule_name: str,
    match_index: int = 0,
) -> str:
    """Apply a single rewrite rule and report the FHE cost impact.

    Args:
        expression: VecLang expression in S-expression format (NOT AST).
        rule_name: Name of the rule to apply (e.g. 'add-vectorize').
        match_index: Which match position to apply the rule at (default 0).

    Returns:
        JSON string with original vs optimized expression, full cost
        breakdown, semantic preservation check, and improvement summary.
    """
    try:
        rules = ctx.deps.rules
        if not rules:
            return json.dumps({"status": "error", "message": "PyTRS rules not available"})

        if rule_name not in rules:
            return json.dumps(
                {
                    "status": "error",
                    "message": f"Rule '{rule_name}' not found in available rules",
                }
            )

        clean = _clean_expression(expression)
        expr = parse_sexpr(clean)
        rule = rules[rule_name]

        matches = rule.find_matching_subexpressions(expr)
        if not matches:
            return json.dumps(
                {
                    "status": "no_match",
                    "expression": clean,
                    "rule_name": rule_name,
                    "message": f"Rule '{rule_name}' cannot be applied to this expression",
                }
            )

        if match_index >= len(matches):
            return json.dumps(
                {
                    "status": "error",
                    "message": f"Match index {match_index} out of range. Found {len(matches)} matches.",
                }
            )

        optimized_expr = rule.apply_rule(expr, path=matches[match_index][0])

        original_cost = calculate_cost(expr)
        optimized_cost = calculate_cost(optimized_expr)

        original_metrics = {
            "total_cost": original_cost,
            "multiplicative_depth": get_multiplicative_depth(expr),
            "rotations_cost": rotations_cost(expr),
            "operations_cost": operations_cost(expr),
        }
        optimized_metrics = {
            "total_cost": optimized_cost,
            "multiplicative_depth": get_multiplicative_depth(optimized_expr),
            "rotations_cost": rotations_cost(optimized_expr),
            "operations_cost": operations_cost(optimized_expr),
        }

        try:
            assignments = generate_random_assignments(expr)
            original_result = evaluate_expr(expr, assignments)
            optimized_result = evaluate_expr(optimized_expr, assignments)
            semantics_preserved: Any = original_result == optimized_result
        except Exception:
            semantics_preserved = "unknown"

        improvement = original_cost - optimized_cost
        improvement_percentage = (
            (improvement / original_cost * 100) if original_cost > 0 else 0
        )

        return json.dumps(
            {
                "status": "success",
                "rule_applied": rule_name,
                "match_index": match_index,
                "total_matches_found": len(matches),
                "original_expression": clean,
                "optimized_expression": repr(optimized_expr),
                "cost_analysis": {
                    "original": original_metrics,
                    "optimized": optimized_metrics,
                    "improvement": improvement,
                    "improvement_percentage": round(improvement_percentage, 2),
                },
                "semantics_preserved": semantics_preserved,
            },
            indent=2,
        )

    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "expression": expression,
                "rule_name": rule_name,
                "error": str(exc),
            }
        )


def fhe_expression_comparator(
    ctx: RunContext[PyTRSDeps],
    expression1: str,
    expression2: str,
    comparison_type: str = "both",
) -> str:
    """Compare two VecLang expressions for FHE cost and semantic equivalence.

    Args:
        expression1: First VecLang expression in S-expression format.
        expression2: Second VecLang expression in S-expression format.
        comparison_type: 'cost', 'semantic', or 'both' (default 'both').

    Returns:
        JSON string with per-expression cost metrics, equivalence flag, and
        a recommendation indicating which expression is more efficient.
    """
    try:
        expr1 = parse_sexpr(_clean_expression(expression1))
        expr2 = parse_sexpr(_clean_expression(expression2))

        cost1 = {
            "total_cost": calculate_cost(expr1),
            "multiplicative_depth": get_multiplicative_depth(expr1),
            "rotations_cost": rotations_cost(expr1),
            "operations_cost": operations_cost(expr1),
        }
        cost2 = {
            "total_cost": calculate_cost(expr2),
            "multiplicative_depth": get_multiplicative_depth(expr2),
            "rotations_cost": rotations_cost(expr2),
            "operations_cost": operations_cost(expr2),
        }

        assignments = generate_random_assignments(expr1)
        vars2 = collect_variables(expr2)
        for var in vars2:
            if var not in assignments:
                assignments[var] = assignments.get(list(assignments.keys())[0], 0)

        result1 = evaluate_expr(expr1, assignments)
        result2 = evaluate_expr(expr2, assignments)
        semantically_equivalent = result1 == result2

        better_expr = 1 if cost1["total_cost"] < cost2["total_cost"] else 2
        cost_difference = abs(cost1["total_cost"] - cost2["total_cost"])

        return json.dumps(
            {
                "expression1": {"expression": expression1, "cost_metrics": cost1},
                "expression2": {"expression": expression2, "cost_metrics": cost2},
                "comparison": {
                    "semantically_equivalent": semantically_equivalent,
                    "better_expression": better_expr,
                    "cost_difference": cost_difference,
                    "recommendation": (
                        f"Expression {better_expr} is more efficient"
                        if cost_difference > 0
                        else "Both expressions have similar costs"
                    ),
                    "comparison_type": comparison_type,
                },
            },
            indent=2,
        )

    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "expressions": [expression1, expression2],
                "error": str(exc),
            }
        )


def fhe_expression_validator(
    ctx: RunContext[PyTRSDeps], expression: str
) -> str:
    """Validate VecLang expression syntax and structural correctness.

    Args:
        expression: VecLang expression in S-expression format (NOT AST).

    Returns:
        JSON string with validation result and detailed errors if invalid.
    """
    try:
        clean = _clean_expression(expression)
        expr = parse_sexpr(clean)
        is_valid = expr.validate_expression(debug=True)

        if is_valid:
            variables = list(collect_variables(expr))
            return json.dumps(
                {
                    "status": "valid",
                    "expression": expression,
                    "variables": variables,
                    "ast_representation": repr(expr),
                    "message": "Expression is syntactically and semantically correct",
                },
                indent=2,
            )

        return json.dumps(
            {
                "status": "invalid",
                "expression": expression,
                "error": "Expression failed structural validation",
                "message": "Check S-expression syntax and operator usage",
            },
            indent=2,
        )

    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "expression": expression,
                "error": str(exc),
                "message": "Failed to parse expression - check S-expression syntax",
            }
        )


def veclang_rewriter(
    ctx: RunContext[PyTRSDeps],
    expression: str,
    rule_name: str,
    match_index: int = 0,
) -> str:
    """Apply a specific rewrite rule to a VecLang expression.

    Args:
        expression: VecLang expression in S-expression format (NOT AST).
        rule_name: Name of the rule to apply.
        match_index: Which match position to use (default 0).

    Returns:
        JSON string with the transformed expression, rule details,
        cost change, and semantic preservation flag.
    """
    try:
        rules = ctx.deps.rules
        if not rules:
            return json.dumps({"status": "error", "message": "PyTRS rules not available"})

        if rule_name not in rules:
            available_rules = list(rules.keys())[:10]
            return json.dumps(
                {
                    "status": "error",
                    "message": f"Rule '{rule_name}' not found",
                    "available_rules_sample": available_rules,
                    "total_rules": len(rules),
                }
            )

        expr = parse_sexpr(_clean_expression(expression))
        rule = rules[rule_name]

        matches = rule.find_matching_subexpressions(expr)
        if not matches:
            return json.dumps(
                {
                    "status": "no_match",
                    "expression": expression,
                    "rule_name": rule_name,
                    "message": f"Rule '{rule_name}' does not match any subexpressions",
                }
            )

        if match_index >= len(matches):
            return json.dumps(
                {
                    "status": "invalid_match_index",
                    "expression": expression,
                    "rule_name": rule_name,
                    "available_matches": len(matches),
                    "requested_index": match_index,
                    "message": (
                        f"Match index {match_index} out of range. "
                        f"Available matches: 0-{len(matches) - 1}"
                    ),
                }
            )

        match_path = matches[match_index][0]
        transformed_expr = rule.apply_rule(expr, path=match_path)
        transformed_str = expr_to_str(transformed_expr)

        original_cost = calculate_cost(expr)
        transformed_cost = calculate_cost(transformed_expr)

        assignments = generate_random_assignments(expr)
        original_result = evaluate_expr(expr, assignments)
        transformed_result = evaluate_expr(transformed_expr, assignments)
        semantics_preserved = original_result == transformed_result

        return json.dumps(
            {
                "status": "success",
                "original_expression": expression,
                "transformed_expression": transformed_str,
                "rule_applied": rule_name,
                "match_index_used": match_index,
                "total_matches_found": len(matches),
                "rule_details": {
                    "lhs": str(rule.lhs.expr),
                    "rhs": str(rule.rhs),
                },
                "cost_analysis": {
                    "original_cost": original_cost,
                    "transformed_cost": transformed_cost,
                    "cost_change": transformed_cost - original_cost,
                },
                "semantics_preserved": semantics_preserved,
                "variable_assignments_used": assignments,
            },
            indent=2,
        )

    except Exception as exc:
        return json.dumps(
            {
                "status": "error",
                "expression": expression,
                "rule_name": rule_name,
                "error": str(exc),
            }
        )


PYTRS_TOOL_FUNCTIONS = (
    fhe_expression_analyzer,
    rule_match_finder,
    optimization_step,
    fhe_expression_comparator,
    fhe_expression_validator,
    veclang_rewriter,
)


def register_tools(agent) -> None:
    """Register all PyTRS tools on a pydantic-ai Agent.

    Pydantic AI exposes the agent decorator at runtime, so each tool function
    is wrapped with agent.tool here. This keeps the tool definitions free of
    a hard dependency on the specific Agent instance used at import time.
    """
    for fn in PYTRS_TOOL_FUNCTIONS:
        agent.tool(fn)


def get_pytrs_tool_functions():
    """Return the raw tool functions, useful for callers that build their own Agent."""
    return list(PYTRS_TOOL_FUNCTIONS)
