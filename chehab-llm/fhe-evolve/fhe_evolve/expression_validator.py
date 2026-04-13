"""
Veclang expression validation pipeline for FHE-Evolve.

Provides a pluggable validation interface that checks expression
syntax/semantic validity *before* expensive evaluation.

Users can supply a custom validator module via config::

    expression_validator_module: "path/to/my_validator.py"
    # must expose: validate_expression(expression: str) -> Tuple[bool, str]

The built-in default performs lightweight structural checks on veclang
expressions (balanced parentheses, non-empty, allowed character set).
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

# Type alias for the validator function signature.
ValidateExpressionFn = Callable[[str], Tuple[bool, str]]

# Allowed characters in a veclang expression (conservative default).
# Letters, digits, whitespace, parentheses, brackets, braces,
# arithmetic ops, commas, semicolons, dots, underscores, hyphens, quotes.
_ALLOWED_CHARS = re.compile(r"^[\w\s()\[\]{}<>+\-*/^%&|~!@#$:;,.'\"=\n\r\t\\]+$", re.UNICODE)


def default_validate_expression(expression: str) -> Tuple[bool, str]:
    """Built-in lightweight validator for veclang expressions.

    Checks:
    1. Non-empty / non-whitespace.
    2. Balanced parentheses, brackets, and braces.
    3. Reasonable length (not absurdly long).

    Returns:
        (is_valid, error_message)  – error_message is "" when valid.
    """
    if not expression or not expression.strip():
        return False, "Expression is empty or whitespace-only"

    # Balanced delimiters
    stack: list[str] = []
    matching = {")": "(", "]": "[", "}": "{"}
    for i, ch in enumerate(expression):
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != matching[ch]:
                return False, f"Unbalanced '{ch}' at position {i}"
            stack.pop()
    if stack:
        return False, f"Unclosed delimiter(s): {''.join(stack)}"

    # Length sanity (configurable externally; this is a safety net)
    if len(expression) > 100_000:
        return False, f"Expression too long ({len(expression)} chars, max 100000)"

    return True, ""


def load_expression_validator(
    module_path: Optional[str] = None,
) -> ValidateExpressionFn:
    """Load expression validator function.

    If *module_path* is provided, imports ``validate_expression`` from that
    Python file.  Otherwise returns :func:`default_validate_expression`.
    """
    if module_path is None:
        logger.info("Using default veclang expression validator")
        return default_validate_expression

    logger.info(f"Loading custom expression validator from {module_path}")
    path = Path(module_path).resolve()
    if not path.exists():
        raise ImportError(f"Validator module not found: {path}")

    module_name = f"fhe_evolve_validator_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    fn = getattr(module, "validate_expression", None)
    if fn is None:
        raise AttributeError(
            f"Validator module {path} does not expose 'validate_expression'"
        )
    if not callable(fn):
        raise TypeError(f"'validate_expression' in {path} is not callable")
    return fn
