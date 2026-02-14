"""Parsing utilities for CHEHAB/egraph command outputs."""

from __future__ import annotations

import re
from typing import Any

from errors import ValidationError

_DEPTH_RE = re.compile(r"max:\s*\((\d+),\s*(\d+)\)")
_MS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms")
_EXEC_MS_RE = re.compile(r"execution_time_\(ms\):\s*([0-9]+(?:\.[0-9]+)?)")
_NOISE_RE = re.compile(r"Remaining_noise_budget:\s*(-?[0-9]+)")
_CIPHERTEXT_NOISE_LINE_RE = re.compile(r"^[^:\s]+:\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*$", re.MULTILINE)
_EGRAPH_META_RE = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")

_VECLANG_RESERVED_SYMBOLS = {
    "Vec",
    "VecAdd",
    "VecMul",
    "VecMinus",
    "VecNeg",
    "VecAddRot",
    "VecMulRot",
    "VecMinusRot",
    "Rot",
    "SumVec",
}


def parse_compile_metrics(stdout: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "compile_time_ms": None,
        "depth": None,
        "multiplicative_depth": None,
    }

    ms_matches = _MS_RE.findall(stdout)
    if ms_matches:
        metrics["compile_time_ms"] = float(ms_matches[0])

    depth_match = _DEPTH_RE.search(stdout)
    if depth_match:
        metrics["depth"] = int(depth_match.group(1))
        metrics["multiplicative_depth"] = int(depth_match.group(2))

    return metrics


def parse_he_metrics(output: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "execution_time_ms": None,
        "remaining_noise_budget": None,
    }

    exec_match = _EXEC_MS_RE.search(output)
    if not exec_match:
        exec_match = _MS_RE.search(output)
    if exec_match:
        metrics["execution_time_ms"] = float(exec_match.group(1))

    noise_match = _NOISE_RE.search(output)
    if noise_match:
        metrics["remaining_noise_budget"] = int(noise_match.group(1))
        return metrics

    ciphertext_noise_matches = _CIPHERTEXT_NOISE_LINE_RE.findall(output)
    if ciphertext_noise_matches:
        budgets = [int(match[1]) for match in ciphertext_noise_matches]
        metrics["remaining_noise_budget"] = min(budgets)

    return metrics


def extract_egraph_stdout_payload(stdout: str) -> tuple[str, str, dict[str, Any]]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValidationError("Egraph optimizer stdout did not include expression and metadata lines")

    metadata_line = lines[-1]
    expression_line = lines[-2]
    match = _EGRAPH_META_RE.match(metadata_line)
    if match is None:
        raise ValidationError(f"Invalid egraph metadata line: {metadata_line!r}")

    metadata = {
        "slot_count": int(match.group(1)),
        "vector_size": int(match.group(2)),
        "stop_reached": int(match.group(3)),
        "egraph_iteration": int(match.group(4)),
    }
    return expression_line, metadata_line, metadata


def extract_expression_symbols(expression: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
    result: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token in _VECLANG_RESERVED_SYMBOLS:
            continue
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


# Backward-compatible aliases used by tests/imports.
_parse_compile_metrics = parse_compile_metrics
_parse_he_metrics = parse_he_metrics
_extract_egraph_stdout_payload = extract_egraph_stdout_payload
_extract_expression_symbols = extract_expression_symbols

__all__ = [
    "parse_compile_metrics",
    "parse_he_metrics",
    "extract_egraph_stdout_payload",
    "extract_expression_symbols",
    "_parse_compile_metrics",
    "_parse_he_metrics",
    "_extract_egraph_stdout_payload",
    "_extract_expression_symbols",
]
