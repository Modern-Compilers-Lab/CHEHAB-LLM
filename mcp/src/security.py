"""Security helpers for path and argument validation."""

from __future__ import annotations

import re
from pathlib import Path

from errors import ValidationError

_BENCHMARK_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")


def validate_benchmark_name(name: str) -> str:
    if not _BENCHMARK_PATTERN.fullmatch(name):
        raise ValidationError(f"Invalid benchmark name: {name!r}")
    return name


def ensure_within_root(root: Path, path: Path) -> Path:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise ValidationError(f"Path {resolved_path} is outside workspace root {resolved_root}")
    return resolved_path


def resolve_workspace_path(root: Path, candidate: str, must_exist: bool = False) -> Path:
    raw = Path(candidate)
    if not raw.is_absolute():
        raw = root / raw
    resolved = ensure_within_root(root, raw)
    if must_exist and not resolved.exists():
        raise ValidationError(f"Path does not exist: {resolved}")
    return resolved
