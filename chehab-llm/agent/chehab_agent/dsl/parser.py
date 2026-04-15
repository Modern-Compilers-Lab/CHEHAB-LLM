"""Light Chehab DSL (C++/fheco) sanity checks.

The authoritative DSL verification is ``chehab.compile_benchmark`` — building
through the real fheco toolchain. This module only does structural
pre-checks (balanced brackets, presence of required tokens) so we can fail
fast before paying for a compile.
"""

from __future__ import annotations

from dataclasses import dataclass

_REQUIRED_TOKENS = ("fheco",)
_BRACKET_PAIRS = {")": "(", "]": "[", "}": "{"}


@dataclass(frozen=True)
class DSLPrecheckResult:
    ok: bool
    error: str | None = None


def precheck_dsl(source: str) -> DSLPrecheckResult:
    """Run O(n) structural checks over a Chehab DSL source snippet.

    Reports the first problem found. A ``ok=True`` result only means the
    source is structurally plausible; the real verdict is ``compile_benchmark``.
    """
    if not source.strip():
        return DSLPrecheckResult(ok=False, error="Empty source")
    stack: list[str] = []
    in_string = False
    in_char = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_string:
            if ch == "\\" and nxt:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if in_char:
            if ch == "\\" and nxt:
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "'":
            in_char = True
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            want = _BRACKET_PAIRS[ch]
            if not stack or stack[-1] != want:
                return DSLPrecheckResult(ok=False, error=f"Unbalanced {ch!r} at index {i}")
            stack.pop()
        i += 1
    if in_string:
        return DSLPrecheckResult(ok=False, error="Unterminated string literal")
    if in_char:
        return DSLPrecheckResult(ok=False, error="Unterminated char literal")
    if in_block_comment:
        return DSLPrecheckResult(ok=False, error="Unterminated block comment")
    if stack:
        return DSLPrecheckResult(ok=False, error=f"Unbalanced brackets; {len(stack)} still open")
    for required in _REQUIRED_TOKENS:
        if required not in source:
            return DSLPrecheckResult(ok=False, error=f"Missing required token: {required!r}")
    return DSLPrecheckResult(ok=True)
