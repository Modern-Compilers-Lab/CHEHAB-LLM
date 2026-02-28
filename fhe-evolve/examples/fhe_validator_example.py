"""
Example expression validator plugin for FHE-Evolve.

Usage in config YAML:
    expression_validator_module: "path/to/fhe_validator_example.py:validate_expression"
"""

import re
from typing import Tuple


def validate_expression(expression: str) -> Tuple[bool, str]:
    """
    Validate a veclang expression for FHE correctness.

    Returns:
        (is_valid, error_message) tuple
    """
    if not expression or not expression.strip():
        return False, "Expression is empty"

    # Check for balanced parentheses
    depth = 0
    for ch in expression:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth < 0:
            return False, "Unbalanced parentheses: extra closing paren"
    if depth != 0:
        return False, f"Unbalanced parentheses: {depth} unclosed"

    # Check for diff markers (should never appear in a valid expression)
    diff_markers = ["<<<<<<", "======", ">>>>>>", "SEARCH", "REPLACE"]
    for marker in diff_markers:
        if marker in expression:
            return False, f"Contains diff marker: {marker}"

    # Check for known FHE operations (at least one should be present)
    known_ops = [
        "add", "sub", "mul", "multiply", "rotate", "negate",
        "relinearize", "mod_switch", "encrypt", "decrypt",
        "encode", "decode", "ct_ct_add", "ct_ct_mul",
        "ct_pt_add", "ct_pt_mul", "ct_rotate",
    ]
    expr_lower = expression.lower()
    has_op = any(op in expr_lower for op in known_ops)
    if not has_op:
        return False, "No recognized FHE operations found"

    # Length check
    if len(expression) > 100000:
        return False, f"Expression too long ({len(expression)} chars)"

    return True, ""
