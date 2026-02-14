"""Shared server types."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event
from typing import Any, Callable

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, Event | None], dict[str, Any]]
    output_model: type[BaseModel]
    read_only: bool
    destructive: bool
    open_world: bool

    @property
    def supports_background(self) -> bool:
        return "background" in self.args_model.model_fields


__all__ = ["ToolSpec"]
