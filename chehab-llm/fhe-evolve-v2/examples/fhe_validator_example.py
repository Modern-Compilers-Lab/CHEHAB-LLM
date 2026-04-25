"""Example expression validator plugin for FHE-Evolve.

A reference implementation showing how to drop a custom validator into
FHE-Evolve. The module exposes a single top-level
``validate_expression(expression) -> (bool, str)`` function, which is the
exact contract that ``fhe_evolve.expression_validator.load_expression_validator``
expects when ``expression_validator_module`` is set in config YAML.

Where it fits in the algorithm:
    Pre-evaluation gate. Replaces the (lighter-weight) built-in default
    validator. This example adds two FHE-flavoured checks on top of the
    default's empty/balanced/length checks: rejecting LLM diff markers
    that leaked into the output (``<<<<<<``, ``======``, ``>>>>>>``,
    ``SEARCH``, ``REPLACE``) and requiring at least one recognised FHE
    operation token to be present. Both are common LLM failure modes,
    so this validator is a good template for tightening up your own
    pipeline.

Usage in config YAML:
    expression_validator_module: "path/to/fhe_validator_example.py:validate_expression"

Talks to:
    - ``fhe_evolve.expression_validator.load_expression_validator``
      (loads this module dynamically when configured).

Called by:
    Internal helper — invoked indirectly through the validator-loader.
    Not imported anywhere else in the repo.
"""

import re
from typing import Tuple


def validate_expression(expression: str) -> Tuple[bool, str]:
    """Validate a veclang expression for FHE correctness.

    Tighter alternative to the built-in default validator: rejects empty
    input, mismatched parentheses, leftover LLM diff markers, expressions
    that mention no recognised FHE operations, and absurdly long inputs.

    Args:
        expression: Raw expression text to validate.

    Returns:
        ``(is_valid, error_message)`` — ``error_message`` is empty when
        valid; otherwise a short human-readable reason.

    Called by:
        - ``fhe_evolve.expression_validator.load_expression_validator``
          when this module is referenced from config YAML.
    """
    # Step 1: reject empty / whitespace-only outputs immediately. This is
    # the most common LLM failure mode (truncated response).
    if not expression or not expression.strip():
        return False, "Expression is empty"

    # Step 2: paren-balance check. We use a single integer depth counter
    # because VecLang only uses ``(`` / ``)`` as structural delimiters —
    # no need for a full multi-bracket stack as the default validator
    # does. Going negative means a closer arrived without an opener.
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

    # Step 3: reject diff/conflict markers that the LLM sometimes leaks
    # into output when it confuses "edit format" with "raw program".
    # These tokens should NEVER legitimately appear in a VecLang program.
    # Check for diff markers (should never appear in a valid expression)
    diff_markers = ["<<<<<<", "======", ">>>>>>", "SEARCH", "REPLACE"]
    for marker in diff_markers:
        if marker in expression:
            return False, f"Contains diff marker: {marker}"

    # Step 4: heuristic check that the expression contains at least one
    # known FHE operation token. Catches outputs that look syntactically
    # plausible but are actually just constants / variable references —
    # which would never compile to anything meaningful.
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

    # Step 5: length cap — same safety net as the default validator.
    # Length check
    if len(expression) > 100000:
        return False, f"Expression too long ({len(expression)} chars)"

    return True, ""
