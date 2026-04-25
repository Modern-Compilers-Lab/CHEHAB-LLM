"""
Base LLM interface.

Purpose
-------
Defines the abstract contract every concrete LLM client must implement so
that the rest of the FHE-Evolve pipeline (controller, evaluator, reflection
engines, memory extractors) can remain provider-agnostic.

This module also defines the auxiliary tool-call types used by the
mutation-time tool-calling loop in :mod:`fhe_evolve.llm.openai`. These
types describe:

  * ``LLMToolSpec``  - a JSON-Schema-flavored tool descriptor compatible
    with the OpenAI Chat Completions ``tools=[...]`` schema.
  * ``LLMToolCallContext`` - immutable-ish metadata threaded through every
    tool invocation so executors can tie a call back to the iteration and
    the parent program currently being mutated (used for deterministic
    seeding / logging).
  * ``LLMToolResult`` / ``LLMToolExecutor`` - the result type and callable
    signature that local tool implementations (currently the
    ``MutationToolExecutor`` in ``fhe_evolve.llm.mutation_tools``) must
    satisfy.

Where it sits in the call stack
-------------------------------
This file is at the very bottom of the LLM stack. Nothing here performs
network I/O or even imports an LLM SDK; it is a pure typing / interface
module.

Direct downstream importers:

  * ``fhe_evolve.llm.openai``     -> implements :class:`LLMInterface` and
    consumes :class:`LLMToolSpec` / :class:`LLMToolCallContext` /
    ``LLMToolExecutor`` for the tool-calling loop.
  * ``fhe_evolve.llm.ensemble``   -> wraps multiple :class:`LLMInterface`
    instances behind a weighted-random sampler.
  * ``fhe_evolve.llm.mutation_tools`` -> uses :class:`LLMToolSpec` to
    build the OpenAI ``tools`` parameter for ``verify_syntax`` and
    ``verify_random_semantics``, and implements an
    ``LLMToolExecutor`` callable.
  * ``fhe_evolve.llm.__init__``   -> re-exports :class:`LLMInterface`
    so callers can do ``from fhe_evolve.llm import LLMInterface``.

Called by (top-level)
---------------------
  * ``fhe_evolve.controller``       (instantiates the ensemble at startup)
  * ``fhe_evolve.process_parallel`` (re-creates per-worker ensembles)
  * ``fhe_evolve.reflection``,
    ``fhe_evolve.reflection_stagnation``,
    ``fhe_evolve.memory.extractor``
    (auxiliary LLM-driven reasoning passes)

This module imports nothing from other ``fhe_evolve`` packages, so it has
no risk of circular imports and is always safe to import.
"""

# ``ABC`` / ``abstractmethod`` are used to declare ``LLMInterface`` as an
# abstract base — calling ``LLMInterface()`` directly will raise.
from abc import ABC, abstractmethod
# ``dataclass`` is used to define lightweight, value-equality "record"
# types (``LLMToolSpec`` is frozen/hashable, ``LLMToolCallContext`` is
# mutable so the controller can update fields like ``iteration`` in place).
from dataclasses import dataclass, field
# Typing-only imports. ``Awaitable`` + ``Callable`` together describe an
# async-or-sync executor signature in ``LLMToolExecutor``.
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union


@dataclass(frozen=True)
class LLMToolSpec:
    """Tool descriptor compatible with OpenAI chat-completions tool schema.

    Purpose:
        A provider-agnostic, hashable description of a single LLM-callable
        tool. The OpenAI client converts these into the dict format the
        Chat Completions API expects via :meth:`to_openai_tool`.

    Role / lifecycle:
        Constructed once per evolutionary iteration by
        ``fhe_evolve.llm.mutation_tools.build_mutation_tool_specs`` and
        passed into ``OpenAILLM.generate_with_context(tools=[...])``. The
        spec is immutable (``frozen=True``) so that the same instance
        can be safely reused / cached across calls without risk of
        accidental mutation.

    Fields:
        name: Tool name exposed to the LLM (e.g. ``"verify_syntax"``).
            Must match what the model emits in its ``tool_calls[*].function.name``.
        description: Natural-language description shown to the model;
            this is what teaches the LLM when to call the tool.
        parameters: JSON Schema (as a dict) describing the tool's input
            arguments. Must conform to the OpenAI ``parameters`` schema
            (typically ``{"type": "object", "properties": {...},
            "required": [...], "additionalProperties": False}``).
    """

    name: str
    description: str
    parameters: Dict[str, Any]

    def to_openai_tool(self) -> Dict[str, Any]:
        """Render this spec as the dict expected by OpenAI ``tools=[...]``.

        WHAT:
            Wraps the three fields into the nested
            ``{"type": "function", "function": {...}}`` structure that
            the OpenAI Chat Completions endpoint validates against.

        Args:
            (none beyond ``self``).

        Returns:
            Dict[str, Any]: A new dict matching the OpenAI tool schema.
            Each call returns a fresh dict so callers can mutate it
            (e.g. add provider-specific extensions) without contaminating
            the underlying spec.

        Raises:
            None directly. Downstream API calls may reject the result if
            ``parameters`` is not a valid JSON-Schema object, but this
            method itself does not validate.

        Called by:
            - ``fhe_evolve.llm.openai.OpenAILLM._normalize_tools`` —
              converts each :class:`LLMToolSpec` in the ``tools`` list
              into the API-ready dict before sending the request.

        Calls:
            - (no other functions; pure dict construction).
        """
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
    """Context passed to tool executors for deterministic mutation-time behavior.

    Purpose:
        Carries the per-iteration "who is asking" metadata into a tool
        executor so it can produce reproducible, parent-aware results.

    Role / lifecycle:
        Constructed once per mutation request by the controller (or by
        the worker in ``fhe_evolve.process_parallel``) and passed into
        ``OpenAILLM.generate_with_context(tool_context=...)``. The OpenAI
        client then forwards it unchanged to every invocation of the
        ``LLMToolExecutor`` callable. The executor reads ``parent_expression``
        and ``seed`` to perform deterministic randomized testing.

        This dataclass is intentionally NOT frozen — although the
        controller currently doesn't mutate it after creation, leaving
        it mutable preserves flexibility for callers that want to attach
        per-call metadata (``metadata[...]``).

    Fields:
        iteration: Current evolutionary iteration index (logging /
            debugging hook). Optional because some callers (tests,
            ad-hoc invocations) don't track iterations.
        parent_expression: VecLang source of the program being mutated.
            Tools like ``verify_random_semantics`` need this to compare
            the candidate against the parent. Optional only to make the
            type easier to construct in tests; in production it is
            always set.
        seed: Deterministic random seed for the executor. When set,
            tool calls become bitwise reproducible across runs (essential
            for debugging and for the seeded-evolution mode).
        metadata: Free-form bag for callers that want to thread extra
            context (e.g. node id, fitness score) through to the tool.
            Defaults to an empty dict via ``field(default_factory=dict)``
            to avoid the classic mutable-default gotcha.
    """

    iteration: Optional[int] = None
    parent_expression: Optional[str] = None
    seed: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# Result type returned by a local tool executor — must be JSON-serializable
# (or close to it) because it's serialized back into the tool message that
# is sent to the LLM. ``None`` is allowed for tools that have no payload.
LLMToolResult = Union[Dict[str, Any], List[Any], str, int, float, bool, None]
# Signature every concrete tool executor must satisfy. The executor receives
# ``(tool_name, args_dict, context)`` and may either return its result
# synchronously or return an awaitable (``async def`` callables and tasks
# both qualify). The OpenAI client adapts to either via ``asyncio.iscoroutine``
# / ``isinstance(..., asyncio.Future)`` checks.
LLMToolExecutor = Callable[
    [str, Dict[str, Any], Optional[LLMToolCallContext]],
    Union[LLMToolResult, Awaitable[LLMToolResult]],
]


class LLMInterface(ABC):
    """Abstract base class for LLM interfaces.

    Purpose:
        Provider-neutral facade for "ask an LLM to produce text". Every
        concrete client (currently :class:`fhe_evolve.llm.openai.OpenAILLM`
        and :class:`fhe_evolve.llm.ensemble.LLMEnsemble`) implements this
        contract, allowing the rest of the codebase to stay
        provider-agnostic.

    Role / lifecycle:
        Instantiated once at controller startup (and once per worker
        process when ``process_parallel`` is in use). Lives for the full
        duration of the evolutionary run; not recreated per iteration.

    Subclassing contract:
        - Subclasses MUST override both :meth:`generate` and
          :meth:`generate_with_context`. The default implementations
          are abstract and will raise ``TypeError`` at instantiation.
        - Subclasses MUST be safe to call concurrently from
          ``asyncio.gather`` (used heavily by parallel evaluation paths).
    """

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from a single prompt.

        WHAT:
            Convenience method for "one-shot" generation: wraps the
            prompt as the sole user-message turn and delegates to
            :meth:`generate_with_context` (the typical concrete
            implementation does this).

        Args:
            prompt: Raw user prompt string.
            **kwargs: Provider-specific overrides forwarded down to the
                concrete client (e.g. ``temperature``, ``max_tokens``,
                ``timeout``, ``retries``, ``seed``, ``tools``,
                ``tool_executor``, ``tool_context``, ``max_tool_rounds``,
                ``reasoning_effort``, ``verbosity``).

        Returns:
            str: The model's text response with content normalized to a
            plain string (multi-part content is concatenated).

        Raises:
            NotImplementedError: implicitly, via the abstractmethod
                machinery if a subclass forgets to override.
            asyncio.TimeoutError / openai.* errors: bubbled up from the
                concrete implementation when network calls fail.

        Called by:
            - ``fhe_evolve.llm.ensemble.LLMEnsemble.generate``
              (which forwards to a sampled underlying model).
            - ``fhe_evolve.llm.ensemble.LLMEnsemble.generate_multiple`` /
              ``parallel_generate`` (parallel fan-out).

        Calls:
            - In concrete subclasses: typically
              :meth:`generate_with_context` after assembling the
              system + user message list.
        """
        pass

    @abstractmethod
    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context.

        WHAT:
            The full-fidelity entry point. The concrete implementation
            prepends ``system_message`` as a ``role="system"`` turn,
            appends the supplied ``messages`` (each ``{"role": ..., "content": ...}``),
            applies provider-specific parameter handling (e.g. reasoning
            models use ``max_completion_tokens`` instead of ``max_tokens``),
            and either returns the assistant's text directly or runs the
            multi-round tool-calling loop when ``tools`` is supplied.

        Args:
            system_message: Top-level instruction shown to the model as
                the system turn.
            messages: Pre-built conversational turns. Each item must have
                a ``role`` (``user``, ``assistant``, ``tool``) and a
                ``content`` field; tool messages additionally carry
                ``tool_call_id``.
            **kwargs: Same provider overrides as :meth:`generate`. The
                most relevant ones for the FHE-Evolve pipeline:
                  - ``tools``: list of :class:`LLMToolSpec` or pre-built
                    OpenAI tool dicts (enables the tool loop).
                  - ``tool_executor``: ``LLMToolExecutor`` to run when
                    the model emits a tool call.
                  - ``tool_context``: optional :class:`LLMToolCallContext`.
                  - ``max_tool_rounds``: cap on tool-call rounds (prevents
                    infinite loops). Defaults to 3 in the OpenAI impl.

        Returns:
            str: Final assistant text after all tool rounds (if any).
            Empty string if the model returned no content.

        Raises:
            NotImplementedError: implicitly via abstractmethod.
            ValueError: in concrete impl, when ``tools`` is provided
                without a ``tool_executor``.
            asyncio.TimeoutError / openai.* errors: bubbled from the
                provider on retry exhaustion.

        Called by:
            - ``fhe_evolve.llm.ensemble.LLMEnsemble.generate_with_context``
              (and ``generate_all_with_context``) — the most common path.
            - ``fhe_evolve.process_parallel`` worker loops (mutation
              calls).
            - ``fhe_evolve.reflection.*``,
              ``fhe_evolve.reflection_stagnation.*``,
              ``fhe_evolve.memory.extractor`` — auxiliary LLM passes.

        Calls:
            - In concrete subclasses: the OpenAI Chat Completions API
              (with retries), and possibly the tool-calling loop.
        """
        pass
