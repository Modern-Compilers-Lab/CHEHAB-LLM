"""Public ChehabRunner composed from focused mixins."""

from __future__ import annotations

from .base import RunnerBaseMixin
from .introspection import RunnerIntrospectionMixin
from .workflows import RunnerWorkflowMixin


class ChehabRunner(RunnerBaseMixin, RunnerWorkflowMixin, RunnerIntrospectionMixin):
    """High-level runner that maps MCP tools to CHEHAB commands."""


__all__ = ["ChehabRunner"]
