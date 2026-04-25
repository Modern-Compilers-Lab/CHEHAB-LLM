"""Veclang expression validation pipeline for FHE-Evolve.

Provides a pluggable validation interface that checks expression
syntax/semantic validity *before* expensive evaluation.

Users can supply a custom validator module via config::

    expression_validator_module: "path/to/my_validator.py"
    # must expose: validate_expression(expression: str) -> Tuple[bool, str]

The built-in default performs lightweight structural checks on veclang
expressions (balanced parentheses, non-empty, allowed character set).

Where it fits in the algorithm:
    Pre-evaluation gate. After the LLM emits a candidate VecLang
    expression, the controller runs it through the validator before
    handing it to the (much more expensive) evaluator subprocess. A
    syntactic or structural failure here short-circuits the pipeline and
    the candidate is rejected with a fast diagnostic instead of paying
    the full parse/type/equivalence/compile cost. The default check is
    intentionally cheap; users who want a deeper check (e.g. recognising
    specific FHE op names) plug in their own module — see
    ``examples/fhe_validator_example.py``.

Talks to:
    - ``fhe_evolve.controller``: imports
      :func:`load_expression_validator` and wires the resolved callable
      into the mutation/eval loop.
    - User-supplied validator modules loaded via ``importlib`` from a
      config-supplied path.

Called by:
    - ``fhe_evolve.controller`` (validator selection at startup).
    - ``tests/test_fhe_evolve.py`` (exercises both default and custom
      paths).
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
# Any callable plugged in via config must match this shape: take the
# raw expression text and return (is_valid, error_message). On success
# the second element is the empty string.
ValidateExpressionFn = Callable[[str], Tuple[bool, str]]

# Allowed characters in a veclang expression (conservative default).
# Letters, digits, whitespace, parentheses, brackets, braces,
# arithmetic ops, commas, semicolons, dots, underscores, hyphens, quotes.
# NOTE: this regex is currently unused by the default validator below
# (kept for future tightening / for custom validators that import it).
_ALLOWED_CHARS = re.compile(r"^[\w\s()\[\]{}<>+\-*/^%&|~!@#$:;,.'\"=\n\r\t\\]+$", re.UNICODE)


def default_validate_expression(expression: str) -> Tuple[bool, str]:
    """Built-in lightweight validator for veclang expressions.

    Performs cheap structural sanity checks designed to reject obviously
    broken LLM output without invoking the parser. This is intentionally
    permissive — any false positive is corrected by the downstream
    parser / evaluator; the goal is only to catch the common cases
    (empty output, mismatched parens, runaway strings) before paying
    evaluator cost.

    Checks:
        1. Non-empty / non-whitespace.
        2. Balanced parentheses, brackets, and braces.
        3. Reasonable length (not absurdly long).

    Args:
        expression: Raw expression text emitted by the LLM (or read from
            a candidate file).

    Returns:
        ``(is_valid, error_message)`` — ``error_message`` is ``""`` when
        valid; otherwise a short human-readable reason for the failure.

    Called by:
        - :func:`load_expression_validator` (returned as the default).
        - ``fhe_evolve.controller`` (indirectly via the resolved
          callable).
    """
    # Step 1: empty / whitespace-only -> fast reject.
    if not expression or not expression.strip():
        return False, "Expression is empty or whitespace-only"

    # Step 2: balanced delimiters check using a stack walk.
    # Tracks every opener; on each closer we pop and confirm the matching
    # opener is on top. Position of the offending character is included
    # in the error to help the LLM repair-prompt path locate it.
    stack: list[str] = []
    matching = {")": "(", "]": "[", "}": "{"}
    for i, ch in enumerate(expression):
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            # A closer with an empty stack OR a mismatched top is a
            # structural error — return immediately with index.
            if not stack or stack[-1] != matching[ch]:
                return False, f"Unbalanced '{ch}' at position {i}"
            stack.pop()
    # Anything left on the stack is an unclosed opener.
    if stack:
        return False, f"Unclosed delimiter(s): {''.join(stack)}"

    # Step 3: length sanity — guards against pathological LLM outputs
    # (e.g. accidental file dumps) that would blow up the evaluator. The
    # cap is intentionally generous; tighter bounds belong in custom
    # validators.
    # Length sanity (configurable externally; this is a safety net)
    if len(expression) > 100_000:
        return False, f"Expression too long ({len(expression)} chars, max 100000)"

    return True, ""


def load_expression_validator(
    module_path: Optional[str] = None,
) -> ValidateExpressionFn:
    """Load expression validator function.

    Resolves the validator the controller will use. If ``module_path`` is
    ``None``, returns the built-in :func:`default_validate_expression`.
    Otherwise imports ``validate_expression`` from the given Python file
    via :mod:`importlib` so users can drop in arbitrary validators
    without modifying the package source.

    Args:
        module_path: Optional path to a ``.py`` file that defines a
            top-level ``validate_expression(expression) -> (bool, str)``
            function. Resolved relative to the current working directory
            when relative.

    Returns:
        A callable matching :data:`ValidateExpressionFn` — either the
        built-in default or the loaded user function.

    Raises:
        ImportError: If ``module_path`` does not exist or its module spec
            cannot be created.
        AttributeError: If the loaded module does not define a
            ``validate_expression`` attribute.
        TypeError: If ``validate_expression`` exists but is not callable.

    Called by:
        - ``fhe_evolve.controller`` at startup, with the value of
          ``Config.expression_validator_module``.

    Calls:
        - :mod:`importlib.util` for dynamic module loading.
    """
    # No path given → keep the bundled default. This is the common path
    # for users who do not need custom validation.
    if module_path is None:
        logger.info("Using default veclang expression validator")
        return default_validate_expression

    # Custom path: resolve, sanity-check existence, and load via the
    # standard importlib spec/loader dance so the user's file behaves
    # like a normal Python module (top-level imports, decorators, etc.).
    logger.info(f"Loading custom expression validator from {module_path}")
    path = Path(module_path).resolve()
    if not path.exists():
        raise ImportError(f"Validator module not found: {path}")

    # Synthesize a unique module name keyed by file stem so multiple
    # custom validators can coexist in ``sys.modules`` without clashing.
    module_name = f"fhe_evolve_validator_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")

    # Standard "load by spec" pattern: create the module object, register
    # it in sys.modules so circular imports inside the user file behave
    # normally, then execute its body.
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # Pull the required attribute out of the user module and validate
    # its shape with explicit, actionable error messages.
    fn = getattr(module, "validate_expression", None)
    if fn is None:
        raise AttributeError(
            f"Validator module {path} does not expose 'validate_expression'"
        )
    if not callable(fn):
        raise TypeError(f"'validate_expression' in {path} is not callable")
    return fn
