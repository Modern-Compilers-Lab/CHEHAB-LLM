"""Prompt templates exposed by CHEHAB MCP server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from schema_models import PromptCompileFailureArgs, PromptOptimizeArgs


@dataclass(frozen=True)
class PromptSpec:
    name: str
    description: str
    arguments: list[dict[str, Any]]


class PromptProvider:
    """Provides MCP prompts/list and prompts/get."""

    def __init__(self) -> None:
        self._specs = {
            "analyze_compile_failure": PromptSpec(
                name="analyze_compile_failure",
                description="Generate a structured diagnosis for a CHEHAB compile failure.",
                arguments=[
                    {
                        "name": "benchmark",
                        "description": "Benchmark name.",
                        "required": True,
                    },
                    {
                        "name": "exit_code",
                        "description": "Process exit code.",
                        "required": False,
                    },
                    {
                        "name": "stdout",
                        "description": "Captured stdout.",
                        "required": False,
                    },
                    {
                        "name": "stderr",
                        "description": "Captured stderr.",
                        "required": False,
                    },
                ],
            ),
            "suggest_optimization_config": PromptSpec(
                name="suggest_optimization_config",
                description="Suggest a compile configuration for a benchmark and workload size.",
                arguments=[
                    {
                        "name": "benchmark",
                        "description": "Benchmark name.",
                        "required": True,
                    },
                    {
                        "name": "slot_count",
                        "description": "Input slot count.",
                        "required": False,
                    },
                    {
                        "name": "optimization_method",
                        "description": "egraph or rl.",
                        "required": False,
                    },
                ],
            ),
        }

    def list_prompts(self) -> list[dict[str, Any]]:
        return [
            {
                "name": prompt.name,
                "description": prompt.description,
                "arguments": prompt.arguments,
            }
            for prompt in self._specs.values()
        ]

    def get_prompt(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self._specs:
            raise ValueError(f"Unknown prompt: {name}")

        if name == "analyze_compile_failure":
            parsed = PromptCompileFailureArgs.model_validate(arguments)
            return {
                "description": "Analyze CHEHAB compilation failure output and propose fixes.",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                "You are debugging CHEHAB compilation. "
                                "Return: likely root cause, exact failing stage, and concrete commands to validate the fix.\n\n"
                                f"Benchmark: {parsed.benchmark}\n"
                                f"Exit code: {parsed.exit_code}\n"
                                f"STDOUT:\n{parsed.stdout}\n\n"
                                f"STDERR:\n{parsed.stderr}\n"
                            ),
                        },
                    }
                ],
            }

        parsed = PromptOptimizeArgs.model_validate(arguments)
        return {
            "description": "Suggest optimization settings for CHEHAB benchmark compilation.",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": (
                            "Suggest CHEHAB compile settings for this benchmark. "
                            "Return vectorize_code, optimization_method, cse, const_folding, and reasoning.\n\n"
                            f"Benchmark: {parsed.benchmark}\n"
                            f"Slot count: {parsed.slot_count}\n"
                            f"Optimization method preference: {parsed.optimization_method}\n"
                        ),
                    },
                }
            ],
        }
