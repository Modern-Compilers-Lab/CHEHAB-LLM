"""
Base LLM interface
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union


@dataclass(frozen=True)
class LLMToolSpec:
    """Tool descriptor compatible with OpenAI chat-completions tool schema."""

    name: str
    description: str
    parameters: Dict[str, Any]

    def to_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class LLMToolCallContext:
    """Context passed to tool executors for deterministic mutation-time behavior."""

    iteration: Optional[int] = None
    parent_expression: Optional[str] = None
    seed: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


LLMToolResult = Union[Dict[str, Any], List[Any], str, int, float, bool, None]
LLMToolExecutor = Callable[
    [str, Dict[str, Any], Optional[LLMToolCallContext]],
    Union[LLMToolResult, Awaitable[LLMToolResult]],
]


class LLMInterface(ABC):
    """Abstract base class for LLM interfaces"""

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from a prompt"""
        pass

    @abstractmethod
    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context"""
        pass
