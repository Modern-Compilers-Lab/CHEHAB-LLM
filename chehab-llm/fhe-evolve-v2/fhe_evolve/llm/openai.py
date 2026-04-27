"""
OpenAI API interface for LLMs.

Supports:
- Standard chat completions with retry logic
- Tool-calling loop for mutation-time verification (merged verify_candidate tool)
- Manual mode (human-in-the-loop) via task queue directory
- OpenAI reasoning models (o1, o3, gpt-5) with max_completion_tokens

Where it sits in the call stack
-------------------------------
This is the only concrete network-talking LLM client in the project. It
implements :class:`fhe_evolve.llm.base.LLMInterface` and is what
:class:`fhe_evolve.llm.ensemble.LLMEnsemble` defaults to instantiating
for each :class:`LLMModelConfig` that lacks a custom ``init_client``
factory.

Three execution modes coexist behind the same :meth:`generate_with_context`
entry point, dispatched on the kwargs:

  1. **Standard chat completion** — no ``tools``, no ``manual_mode``.
     Builds API params, calls the API with retries, returns the
     assistant text.
  2. **Tool-calling loop** — ``tools=[...]`` + ``tool_executor=...``.
     Multi-round loop: model emits tool calls, executor runs them,
     results are appended to the conversation, model is re-queried until
     it returns a final text or ``max_tool_rounds`` is hit (then a
     forced final completion without tools).
  3. **Manual / human-in-the-loop** — ``model_cfg.manual_mode=True``.
     Writes the prompt to a task JSON in ``manual_queue_dir``, polls for
     a sibling ``*.answer.json`` file, returns the answer. Tool-calling
     is disabled in this mode (a warning is logged).

Optional integrations
---------------------
- **Langfuse**: when ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY``
  are both set in the environment, ``from langfuse.openai import openai``
  is used so all calls are traced through Langfuse. Otherwise the
  vanilla ``openai`` SDK is imported.
- **Google AI Studio**: detected by its specific ``api_base`` URL — the
  ``seed`` parameter is *not* sent to it (unsupported by that endpoint).

Reasoning models
----------------
The constants in ``OPENAI_REASONING_MODEL_PREFIXES`` are model-name
prefixes that follow the OpenAI "reasoning model" parameter convention:
they accept ``max_completion_tokens`` (instead of ``max_tokens``) and
optionally ``reasoning_effort`` / ``verbosity``, and they do NOT accept
``temperature`` / ``top_p``. :meth:`OpenAILLM._build_api_params` switches
schemas based on this prefix list.

Temperature default
-------------------
There is *no* hard-coded default temperature in this file — it is taken
from the per-model :class:`LLMModelConfig.temperature`. The controller's
default config uses temperature in the 0.7–1.0 range for mutation models
(to encourage creative VecLang rewrites) and a lower temperature for
evaluator/reflection models (where determinism is preferred). The
mutation/evaluator distinction is set in the YAML config consumed by
:mod:`fhe_evolve.config`.
"""

# ``from __future__ import annotations`` defers annotation evaluation,
# letting us use forward references (e.g. classes defined later) freely
# in type hints without quoting them.
from __future__ import annotations

# ``asyncio`` powers the non-blocking wait_for / gather paths and the
# ``run_in_executor`` thread offload that lets us call the synchronous
# OpenAI SDK from an async context.
import asyncio
# ``json`` is used to (de)serialize tool results, manual-mode payloads,
# and tool-call argument strings emitted by the model.
import json
# Module-level logger.
import logging
# ``os`` is used solely to detect Langfuse env vars at import time.
import os
# ``time`` is the wall-clock source for manual-mode timeout polling.
import time
# ``uuid4`` generates collision-resistant task ids for manual mode.
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

# Pull in the abstract interface and the auxiliary tool-calling types we
# both consume (``LLMToolCallContext``, ``LLMToolExecutor``) and produce
# from (``LLMToolSpec.to_openai_tool``).
from fhe_evolve.llm.base import (
    LLMInterface,
    LLMToolCallContext,
    LLMToolExecutor,
    LLMToolSpec,
)

logger = logging.getLogger(__name__)

# Model-name prefixes that signal a reasoning-class model. These need
# ``max_completion_tokens`` instead of ``max_tokens`` and reject
# ``temperature``/``top_p``. The list covers OpenAI's o1/o3/o4 series,
# GPT-5 family, and the open-weights ``gpt-oss-*`` checkpoints exposed
# via OpenAI-compatible providers.
OPENAI_REASONING_MODEL_PREFIXES = (
    "o1-", "o1", "o3-", "o3", "o4-",
    "gpt-5-", "gpt-5", "gpt-oss-120b", "gpt-oss-20b",
)


def _langfuse_is_configured() -> bool:
    """Enable Langfuse only when the env-based client config is present.

    WHAT:
        Returns True iff both ``LANGFUSE_PUBLIC_KEY`` and
        ``LANGFUSE_SECRET_KEY`` are set in the process environment.

    Args:
        (none).

    Returns:
        bool: True if both env vars are non-empty, else False.

    Raises:
        None.

    Called by:
        - The module-level ``try/except`` import block below (controls
          which ``openai`` symbol gets imported).

    Calls:
        - :py:func:`os.environ.get`.
    """
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY")) and bool(
        os.environ.get("LANGFUSE_SECRET_KEY")
    )


# Conditional Langfuse-traced ``openai`` import. Langfuse re-exports the
# OpenAI SDK with hooks that emit traces for every call. We only do the
# Langfuse import when both API keys are present; if Langfuse isn't
# installed at all, fall back to the vanilla SDK.
try:
    if _langfuse_is_configured():
        from langfuse.openai import openai
    else:
        import openai
except ImportError:
    # Langfuse not installed — fall back to plain OpenAI SDK.
    import openai


def _iso_now() -> str:
    """Return the current UTC time as an ISO-8601 string.

    WHAT:
        Wrapper around ``datetime.now(tz=timezone.utc).isoformat()`` used
        only for stamping manual-mode task payloads.

    Args:
        (none).

    Returns:
        str: e.g. ``"2026-04-25T12:34:56.789012+00:00"``.

    Raises:
        None.

    Called by:
        - :meth:`OpenAILLM._manual_wait_for_answer`.
    """
    return datetime.now(tz=timezone.utc).isoformat()


def _build_display_prompt(messages: List[Dict[str, Any]]) -> str:
    """Render a conversation as a human-readable text block for manual mode.

    WHAT:
        Concatenates every message into a ``### ROLE\\ncontent\\n`` chunk
        so the human operator (in manual mode) sees the prompt in a
        consistent rendered form.

    Args:
        messages: List of OpenAI-style chat messages
            (``{"role": "...", "content": "..."}``).

    Returns:
        str: Joined display string ending in a single trailing newline.

    Raises:
        None — defensively coerces missing/None content to empty string.

    Called by:
        - :meth:`OpenAILLM._manual_wait_for_answer` (writes it into the
          task JSON for the human operator).
    """
    chunks: List[str] = []
    for m in messages:
        # ``role`` is upper-cased for visual scanning; default to ``user``
        # if missing (defensive — message lists in this codebase always
        # have a role).
        role = str(m.get("role", "user")).upper()
        content = m.get("content", "")
        # Tool messages can carry ``content=None`` legitimately; coerce
        # to empty string so the display doesn't show "None".
        if content is None:
            content = ""
        chunks.append(f"### {role}\n{content}\n")
    return "\n".join(chunks).rstrip() + "\n"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON payload to ``path``.

    WHAT:
        Standard tmp-then-rename pattern: writes to ``.<name>.tmp`` in
        the same directory, then ``Path.replace`` atomically swaps it
        into place. This prevents the manual-mode poller from observing
        a half-written file.

    Args:
        path: Target file path. Parent directories are created
            (``parents=True, exist_ok=True``).
        payload: JSON-serializable dict.

    Returns:
        None.

    Raises:
        OSError: if the directory cannot be created or the write fails.
        TypeError: if ``payload`` contains non-JSON-serializable values
            (callers ensure they don't).

    Called by:
        - :meth:`OpenAILLM._manual_wait_for_answer`.
    """
    # Ensure the queue directory exists; creating it eagerly here means
    # callers don't have to.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Hidden tmp file (leading dot) so directory listings don't surface
    # work-in-progress writes to the human operator.
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # ``Path.replace`` is atomic on both POSIX and Windows (when source
    # and target are on the same filesystem, which is guaranteed here).
    tmp.replace(path)


def _normalize_content_text(content: Any) -> str:
    """Coerce an OpenAI message-content payload into a plain string.

    WHAT:
        OpenAI responses can have ``content`` as ``None``, a plain str,
        or a list of content parts (e.g. multi-part vision/text).
        This helper flattens all three forms into a single string.

    Args:
        content: The raw ``message.content`` from an API response, or a
            tool-call result, or any other value to coerce.

    Returns:
        str:
          - ``""`` for None,
          - the string itself for str,
          - text parts concatenated (and non-text items stringified) for
            list,
          - ``str(content)`` for any other type.

    Raises:
        None.

    Called by:
        - :meth:`OpenAILLM._extract_response_text`,
        - :meth:`OpenAILLM._call_api_completion` (debug logging),
        - :meth:`OpenAILLM._assistant_message_with_tool_calls`,
        - :meth:`OpenAILLM._generate_with_tool_loop`.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Multi-part content: keep the textual portions, stringify the
        # rest (e.g. image parts become their repr but we don't currently
        # exercise this path).
        return "".join(
            str(item.get("text", "")) if isinstance(item, dict) and item.get("type") == "text" else str(item)
            for item in content
        )
    return str(content)


def _safe_json_dumps(value: Any) -> str:
    """JSON-serialize ``value``, returning a structured error on failure.

    WHAT:
        Wraps ``json.dumps`` so that a non-serializable tool result
        becomes a deterministic ``{"ok": False, "error": "..."}`` JSON
        string instead of propagating a ``TypeError`` mid-loop. This
        keeps the tool-calling loop robust to misbehaving executors.

    Args:
        value: Any Python value.

    Returns:
        str: A JSON string. On failure, a safe fallback JSON string
        carrying an error message.

    Raises:
        None — exceptions are caught and converted into the fallback.

    Called by:
        - :meth:`OpenAILLM._execute_tool` (every tool result is wrapped
          via this helper before being appended to the conversation).
    """
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        # Fall back to a small, definitely-serializable error envelope.
        return json.dumps({"ok": False, "error": f"Non-serializable tool result: {type(value).__name__}"})


class OpenAILLM(LLMInterface):
    """LLM interface using OpenAI-compatible APIs with optional tool-calling.

    Purpose:
        Concrete :class:`LLMInterface` backed by the OpenAI Python SDK
        (or any provider that speaks the same Chat Completions schema:
        Together, Groq, vLLM, Google AI Studio, local proxies, etc.).

    Role / lifecycle:
        Constructed once per :class:`LLMModelConfig` (either by
        :class:`LLMEnsemble.__init__` or by tests / manual instantiation).
        Holds an internal ``openai.OpenAI`` client configured with
        ``api_key``, ``base_url``, ``timeout``, and SDK-level
        ``max_retries``. Lives for the entire run.

    Three execution modes (selected at call time, not construction time):
        1. Plain chat completion (default).
        2. Tool-calling loop (when ``tools`` + ``tool_executor`` are
           passed to :meth:`generate_with_context`).
        3. Manual / human-in-the-loop (when the underlying
           ``model_cfg.manual_mode`` is True).

    Thread / concurrency:
        The OpenAI SDK exposes a synchronous ``create`` call; we run it
        in the asyncio default executor (a thread pool) via
        :py:meth:`asyncio.AbstractEventLoop.run_in_executor`. There is a
        narrow special case (handled in :meth:`_call_api_completion`) for
        ``unittest.mock`` mocks, which would deadlock if dispatched to
        the executor.
    """

    def __init__(self, model_cfg: Optional[dict] = None):
        """Initialize an OpenAI-compatible client from a model config.

        WHAT:
            Copies relevant fields off ``model_cfg`` onto self, decides
            whether to enter manual mode or build a real
            ``openai.OpenAI`` client, and emits a one-time INFO log line
            per unique model name.

        Args:
            model_cfg: A :class:`fhe_evolve.config.LLMModelConfig`
                instance (annotated as ``Optional[dict]`` for historical
                reasons; in practice it's never None and always carries
                the dataclass attributes accessed below).

        Returns:
            None (constructor).

        Raises:
            ValueError: when ``manual_mode=True`` but
                ``_manual_queue_dir`` was not injected by the controller.
            AttributeError: if ``model_cfg`` lacks any of the required
                attributes (``name``, ``system_message``, etc.). This
                indicates a stale config and should surface loudly.

        Called by:
            - :class:`LLMEnsemble.__init__` (default factory).
            - ``tests/test_reasoning_effort_config.py`` (direct
              instantiation in unit tests).

        Calls:
            - ``openai.OpenAI(...)`` constructor.
            - ``Path.mkdir`` (manual mode setup).
        """
        # Core identity / sampling parameters — read directly off the
        # config; no defaults here, the dataclass owns the defaults.
        self.model = model_cfg.name
        self.system_message = model_cfg.system_message
        self.temperature = model_cfg.temperature
        self.top_p = model_cfg.top_p
        self.max_tokens = model_cfg.max_tokens
        # Network / retry policy. ``timeout`` is per-request; ``retries``
        # is honored both at the SDK level (``max_retries``) AND inside
        # ``_call_api_with_retries`` (see comment there for why this is
        # belt-and-braces).
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries
        self.retry_delay = model_cfg.retry_delay
        self.api_base = model_cfg.api_base
        self.api_key = model_cfg.api_key
        # ``getattr`` with a default, because older configs may not have
        # these fields (they were added later). Keeps the constructor
        # tolerant to older serialized configs from checkpoint resume.
        self.random_seed = getattr(model_cfg, "random_seed", None)
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)

        # Manual-mode flag. ``is True`` is intentional — we want the
        # exact boolean True, not just any truthy value, because some
        # config paths set this to a sentinel string.
        self.manual_mode = getattr(model_cfg, "manual_mode", False) is True
        self.manual_queue_dir: Optional[Path] = None

        if self.manual_mode:
            # Manual queue directory must be injected by the controller
            # (it's typically a per-run directory under the working dir).
            # We refuse to guess a default to avoid accidental writes
            # outside the run.
            qdir = getattr(model_cfg, "_manual_queue_dir", None)
            if not qdir:
                raise ValueError(
                    "Manual mode is enabled but manual_queue_dir is missing. "
                    "This should be injected by the FHEEvolve controller."
                )
            # Resolve home / symlinks once so the path is canonical for
            # the rest of the run. ``mkdir(parents=True, exist_ok=True)``
            # makes startup idempotent across restarts.
            self.manual_queue_dir = Path(str(qdir)).expanduser().resolve()
            self.manual_queue_dir.mkdir(parents=True, exist_ok=True)
            # No SDK client in manual mode — all "calls" are file I/O.
            self.client = None
        else:
            # The OpenAI SDK accepts max_retries=int. We pass through
            # whatever the config asked for; ``None`` becomes 0 to keep
            # the SDK's expectation (it doesn't accept None).
            max_retries = self.retries if self.retries is not None else 0
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
                max_retries=max_retries,
            )

        # Dedupe the "Initialized model X" log line across many client
        # instances in the same process (workers re-create clients on
        # every iteration). The ``_initialized_models`` set is stuck
        # onto the logger object so it survives multiple constructions.
        if not hasattr(logger, "_initialized_models"):
            logger._initialized_models = set()
        if self.model not in logger._initialized_models:
            logger.info("Initialized OpenAI LLM with model: %s", self.model)
            logger._initialized_models.add(self.model)

    async def generate(self, prompt: str, **kwargs) -> str:
        """Single-prompt generation; thin wrapper over :meth:`generate_with_context`.

        WHAT:
            Wraps the raw prompt as the sole ``role="user"`` turn,
            attaches the constructor-default system message, and forwards
            to the full-context method.

        Args:
            prompt: Raw prompt string.
            **kwargs: Same kwargs accepted by :meth:`generate_with_context`.

        Returns:
            str: Final assistant text.

        Raises:
            Whatever :meth:`generate_with_context` raises.

        Called by:
            - :meth:`LLMEnsemble.generate`.

        Calls:
            - :meth:`generate_with_context`.
        """
        return await self.generate_with_context(
            system_message=self.system_message,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Main entry point: dispatches to manual / tool-loop / plain modes.

        WHAT:
            Builds the full message list (system + user turns), pulls the
            retry/tool-related kwargs, and routes to one of three paths:

            1. **Manual mode** (``self.manual_mode``): writes a task to
               disk and waits for a human-supplied answer. ``tools`` are
               ignored with a warning.
            2. **Tool-calling loop** (non-empty ``tools`` kwarg): runs
               :meth:`_generate_with_tool_loop`.
            3. **Plain path** (no tools, not manual): builds API params
               and calls the API with retry handling.

        Args:
            system_message: System-role instruction.
            messages: Pre-built ``[{"role", "content"}, ...]`` turns.
            **kwargs: Optional overrides:
              - ``retries``, ``retry_delay``: override constructor values.
              - ``tools``: ``List[LLMToolSpec | dict]``.
              - ``tool_executor``: required when ``tools`` is provided.
              - ``tool_context``: optional :class:`LLMToolCallContext`.
              - ``max_tool_rounds``: cap on tool rounds (default 3,
                clamped to >= 0).
              - ``timeout``: per-request timeout in seconds.
              - Sampling overrides (``temperature``, ``top_p``,
                ``max_tokens``, ``seed``, ``reasoning_effort``,
                ``verbosity``).

        Returns:
            str: The final assistant text after any tool rounds.

        Raises:
            ValueError: if ``tools`` provided but ``tool_executor`` is
                None.
            asyncio.TimeoutError: when retries are exhausted on timeout.
            openai.* errors: bubbled from the SDK on terminal failures.

        Called by:
            - :class:`LLMEnsemble.generate_with_context` (the most common
              caller).
            - :meth:`generate` (one-shot wrapper).

        Calls:
            - :meth:`_normalize_tools`,
            - :meth:`_build_api_params`,
            - :meth:`_call_api_with_retries`,
            - :meth:`_extract_response_text`,
            - :meth:`_generate_with_tool_loop` (when tools present),
            - :meth:`_manual_wait_for_answer` (manual mode).
        """
        # Build the final wire-format message list. We always prepend
        # the system message; callers don't need to.
        formatted_messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_message}
        ]
        formatted_messages.extend(messages)

        # Per-call override of retry parameters. The ``or 0`` / ``or 0.0``
        # is needed because ``kwargs.get(..., self.X)`` can still return
        # ``None`` if the constructor itself stored None.
        retries = int(kwargs.get("retries", self.retries) or 0)
        retry_delay = float(kwargs.get("retry_delay", self.retry_delay) or 0.0)

        # Tool-calling parameters
        # ``tools`` may be either a list of :class:`LLMToolSpec` or a
        # list of pre-built OpenAI tool dicts; ``_normalize_tools``
        # handles either.
        tools = kwargs.get("tools")
        tool_executor: Optional[LLMToolExecutor] = kwargs.get("tool_executor")
        tool_context: Optional[LLMToolCallContext] = kwargs.get("tool_context")
        # Default ``max_tool_rounds`` is 3 — empirically chosen to allow
        # the model to: (1) call verify_syntax, (2) call
        # verify_random_semantics on a fix, (3) emit the final answer.
        # Clamped to >= 0 to handle malformed input gracefully.
        max_tool_rounds = max(0, int(kwargs.get("max_tool_rounds", 3) or 3))

        # Manual mode ignores tools
        # When a human is in the loop, tool-calling makes no sense — the
        # human just types the answer. We log a warning so that
        # accidental config combinations are debuggable.
        if self.manual_mode:
            if tools:
                logger.warning("Tool use requested in manual mode; tools ignored.")
            params = self._build_api_params(formatted_messages, kwargs, tools=None)
            return await self._manual_wait_for_answer(params, timeout=kwargs.get("timeout"))

        timeout = kwargs.get("timeout", self.timeout)

        # Route to tool-calling loop if tools are provided
        normalized_tools = self._normalize_tools(tools)
        if normalized_tools:
            # ``tool_executor`` is mandatory whenever tools are exposed —
            # otherwise the model could emit tool calls we have no way to
            # service, leading to an infinite loop.
            if tool_executor is None:
                raise ValueError("tools were provided but tool_executor is missing")
            return await self._generate_with_tool_loop(
                messages=formatted_messages,
                kwargs=kwargs,
                tools=normalized_tools,
                tool_executor=tool_executor,
                tool_context=tool_context,
                max_tool_rounds=max_tool_rounds,
                timeout=timeout,
                retries=retries,
                retry_delay=retry_delay,
            )

        # Standard path: no tools
        # Single API round-trip; build params, call with retries, extract
        # the assistant text.
        params = self._build_api_params(formatted_messages, kwargs, tools=None)
        response = await self._call_api_with_retries(params, timeout, retries, retry_delay)
        return self._extract_response_text(response)

    async def generate_n_with_context(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        n: int,
        **kwargs,
    ) -> List[str]:
        """Single API call that returns ``n`` completions for one prompt.

        Uses the OpenAI Chat Completions ``n=N`` parameter so the prompt
        tokens are paid once and only the output tokens scale with N.
        For N candidates this is roughly ``1×prompt + N×output`` instead
        of the ``N×prompt + N×output`` cost of N separate calls.

        Tools and manual mode are not supported in this path — the worker
        falls back to per-candidate :meth:`generate_with_context` when
        either is in play.

        Args:
            system_message: System-role instruction.
            messages: Pre-built ``[{"role", "content"}, ...]`` user turns.
            n: Number of completions to draw. ``n <= 1`` returns a list
                of length ``max(0, n)`` (degenerate cases handled).
            **kwargs: Same sampling overrides as :meth:`generate_with_context`
                (``temperature``, ``top_p``, ``max_tokens``, ``seed``, ...).
                ``tools`` are explicitly rejected.

        Returns:
            ``List[str]`` of length ``n`` (or 1 when ``n <= 1``).

        Raises:
            ValueError: If ``tools`` is provided or manual mode is on —
                the caller must use the per-candidate path instead.
            openai.* errors: Bubbled from the SDK on terminal failures.
        """
        if kwargs.get("tools"):
            raise ValueError(
                "generate_n_with_context does not support tools — "
                "use per-candidate generate_with_context loops when tools are enabled"
            )
        if self.manual_mode:
            raise ValueError(
                "generate_n_with_context does not support manual mode"
            )

        n = max(1, int(n))

        formatted_messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_message}
        ]
        formatted_messages.extend(messages)

        retries = int(kwargs.get("retries", self.retries) or 0)
        retry_delay = float(kwargs.get("retry_delay", self.retry_delay) or 0.0)
        timeout = kwargs.get("timeout", self.timeout)

        params = self._build_api_params(formatted_messages, kwargs, tools=None)
        if n > 1:
            params["n"] = n
        response = await self._call_api_with_retries(params, timeout, retries, retry_delay)

        choices = getattr(response, "choices", None) or []
        if not choices:
            return []
        out: List[str] = []
        for choice in choices[:n]:
            message = getattr(choice, "message", None)
            content = getattr(message, "content", None) if message is not None else None
            out.append(_normalize_content_text(content))
        return out

    # ------- API params & helpers -------

    def _is_openai_reasoning_model(self) -> bool:
        """True iff ``self.model`` matches a known reasoning-class prefix.

        WHAT:
            Lower-cases the configured model id and checks whether it
            starts with any entry in :data:`OPENAI_REASONING_MODEL_PREFIXES`.
            Used to switch between the ``max_tokens`` schema (chat
            models) and the ``max_completion_tokens`` schema (reasoning
            models).

        Args:
            (none).

        Returns:
            bool: True for o1/o3/o4/gpt-5/gpt-oss families.

        Raises:
            None.

        Called by:
            - :meth:`_build_api_params`.
        """
        return str(self.model).lower().startswith(OPENAI_REASONING_MODEL_PREFIXES)

    def _normalize_tools(self, tools: Any) -> List[Dict[str, Any]]:
        """Convert a heterogeneous tools list into OpenAI-format dicts.

        WHAT:
            Accepts a list mixing :class:`LLMToolSpec` instances and
            pre-built OpenAI tool dicts; returns a uniform list of dicts
            ready to put under the ``tools`` API parameter. Empty / None
            input returns ``[]``.

        Args:
            tools: Any iterable; in practice
                ``Optional[List[Union[LLMToolSpec, dict]]]``.

        Returns:
            List[Dict[str, Any]]: Normalized list (possibly empty).

        Raises:
            TypeError: if any entry is neither :class:`LLMToolSpec` nor
                ``dict``.

        Called by:
            - :meth:`generate_with_context`.
        """
        if not tools:
            return []
        normalized: List[Dict[str, Any]] = []
        for item in tools:
            if isinstance(item, LLMToolSpec):
                # Defer to the spec's own conversion routine — keeps the
                # OpenAI-schema mapping in one place.
                normalized.append(item.to_openai_tool())
            elif isinstance(item, dict):
                # Pre-built dict; trust the caller. (We don't deep-copy
                # because the OpenAI SDK doesn't mutate it.)
                normalized.append(item)
            else:
                raise TypeError(f"Unsupported tool descriptor type: {type(item).__name__}")
        return normalized

    def _build_api_params(
        self,
        messages: List[Dict[str, Any]],
        kwargs: Dict[str, Any],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Assemble the dict passed to ``client.chat.completions.create``.

        WHAT:
            Switches between two parameter schemas based on whether the
            current model is a reasoning model:

            - **Reasoning models**: ``max_completion_tokens`` (NOT
              ``max_tokens``), optional ``reasoning_effort``, optional
              ``verbosity``. ``temperature`` / ``top_p`` are NOT sent
              because OpenAI rejects them.
            - **Chat models**: ``temperature``, ``top_p``, ``max_tokens``;
              ``reasoning_effort`` is included if explicitly set (some
              third-party providers accept it).

            Also applies the ``seed`` (if configured), suppressing it for
            Google AI Studio (which doesn't accept ``seed``), and
            attaches ``tools`` + ``tool_choice="auto"`` when tools are
            supplied.

        Args:
            messages: Final wire-format chat messages.
            kwargs: Per-call kwargs forwarded by the caller.
            tools: Already-normalized OpenAI tool dicts, or None.

        Returns:
            Dict[str, Any]: The kwargs dict to splat into
            ``create(**params)``.

        Raises:
            None.

        Called by:
            - :meth:`generate_with_context` (plain and tool-loop paths),
            - :meth:`_generate_with_tool_loop` (per round + final
              forced completion).

        Calls:
            - :meth:`_is_openai_reasoning_model`.
        """
        is_reasoning = self._is_openai_reasoning_model()

        if is_reasoning:
            # Reasoning-model schema. Note: NO temperature / top_p —
            # OpenAI's o-series rejects these parameters, so passing them
            # is a hard error.
            params: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                # Reasoning models budget tokens including their internal
                # chain-of-thought, hence the renamed parameter.
                "max_completion_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            # ``reasoning_effort`` ∈ {"low", "medium", "high"} on OpenAI;
            # only include if explicitly set so we don't override a
            # provider-side default.
            re_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if re_effort is not None:
                params["reasoning_effort"] = re_effort
            # ``verbosity`` is a newer OpenAI parameter for the o-series;
            # only include when explicitly passed by the caller.
            if "verbosity" in kwargs:
                params["verbosity"] = kwargs["verbosity"]
        else:
            # Standard chat-model schema.
            #
            # Codex-family models (OpenAI's coding-specialised checkpoints
            # such as ``gpt-5-codex``) degrade on code generation above
            # ~0.8 temperature — the adaptive controller may push to its
            # configured ``temp_max`` during the explore wing, so we cap
            # *Codex specifically* here to keep it in its well-behaved
            # range regardless of what the controller asks for. Other
            # models receive the requested temperature unchanged so the
            # adaptive signal is preserved across the ensemble.
            _temp = kwargs.get("temperature", self.temperature)
            if _temp is not None and "codex" in (self.model or "").lower():
                _temp = min(float(_temp), 0.8)
            params = {
                "model": self.model,
                "messages": messages,
                "temperature": _temp,
                "top_p": kwargs.get("top_p", self.top_p),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            # Some chat-class endpoints (e.g. third-party hosted reasoning
            # checkpoints) also honor ``reasoning_effort``; pass it
            # through if the user set it explicitly.
            re_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if re_effort is not None:
                params["reasoning_effort"] = re_effort

        # ``seed`` enables (best-effort) deterministic sampling on the
        # provider side. Falls back to the client's configured seed.
        seed = kwargs.get("seed", self.random_seed)
        if seed is not None:
            # Google AI Studio's OpenAI-compatible endpoint rejects the
            # ``seed`` parameter; suppress it there to avoid 400 errors.
            if self.api_base == "https://generativelanguage.googleapis.com/v1beta/openai/":
                logger.warning("Skipping seed for Google AI Studio (unsupported).")
            else:
                params["seed"] = seed

        if tools:
            # ``tool_choice="auto"`` lets the model decide whether to call
            # a tool or return text. ``"required"`` would force a tool
            # call — we don't want that because the final mutation must
            # be free-form text.
            params["tools"] = tools
            params["tool_choice"] = "auto"

        return params

    async def _call_api_completion(self, params: Dict[str, Any]) -> Any:
        """Call the OpenAI Chat Completions API once, returning the raw response.

        WHAT:
            Dispatches the synchronous SDK call onto the asyncio default
            executor (a thread pool) so we don't block the event loop.
            Has a special case for ``unittest.mock`` mocks, which would
            deadlock on ``run_in_executor`` because their callable
            wraps a (non-thread-safe) Mock object that re-enters asyncio.

        Args:
            params: Pre-built kwargs from :meth:`_build_api_params`.

        Returns:
            Raw OpenAI ``ChatCompletion`` response object (provider SDK
            class). Caller is expected to read ``.choices[0].message``.

        Raises:
            RuntimeError: if called when ``self.client`` is None
                (i.e. manual mode wasn't bypassed earlier — programming
                error).
            openai.* exceptions: bubbled up untranslated.

        Called by:
            - :meth:`_call_api_with_retries`,
            - :meth:`_call_api` (legacy).

        Calls:
            - ``self.client.chat.completions.create(**params)``,
            - :py:meth:`asyncio.AbstractEventLoop.run_in_executor`.
        """
        if self.client is None:
            raise RuntimeError("OpenAI client is not initialized (manual_mode?)")

        create_fn = self.client.chat.completions.create
        # Inspect the *type* module of the bound method so we can detect
        # ``MagicMock`` / ``AsyncMock`` patches without importing
        # ``unittest.mock`` here.
        create_mod = getattr(type(create_fn), "__module__", "")

        # Avoid thread-executor deadlock with unittest.mock objects
        # Mock objects executed via ``run_in_executor`` can re-enter the
        # event loop in some test setups, deadlocking the worker thread.
        # When we detect a mock, call it inline — the test is presumably
        # synchronous-or-faking-async anyway.
        if isinstance(create_mod, str) and create_mod.startswith("unittest.mock"):
            response = create_fn(**params)
        else:
            # Real path: offload the synchronous SDK call to a worker
            # thread so the event loop stays responsive (e.g. for parallel
            # `asyncio.gather` over many prompts).
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, lambda: create_fn(**params))

        # Two debug log lines: one for the request params (helpful when
        # debugging schema mismatches with new providers), one for the
        # rendered response text. Kept at DEBUG level to avoid leaking
        # prompt content into INFO logs.
        logger.debug("API parameters: %s", params)
        logger.debug("API response: %s", _normalize_content_text(response.choices[0].message.content))
        return response

    async def _call_api_with_retries(
        self, params: Dict[str, Any],
        timeout: Optional[Union[int, float]],
        retries: int, retry_delay: float,
    ) -> Any:
        """Call the API up to ``retries+1`` times, sleeping ``retry_delay`` between attempts.

        WHAT:
            Wraps :meth:`_call_api_completion` in a per-attempt
            ``asyncio.wait_for`` (when ``timeout`` is set) and a try/except
            that handles both timeouts and arbitrary exceptions. Retries
            are scheduled with a fixed (non-exponential) delay; this
            complements (not replaces) the SDK's own
            ``max_retries`` retry layer, which handles 429/5xx with
            exponential backoff.

            The function logs each retry at WARNING and the final failure
            at ERROR. After exhaustion, re-raises the *last* exception.

        Args:
            params: API kwargs.
            timeout: Per-attempt timeout in seconds. None disables the
                outer wait_for (the SDK's own ``timeout`` config still
                applies).
            retries: Number of *additional* attempts after the first.
                (Total attempts = ``retries + 1``.)
            retry_delay: Seconds to ``asyncio.sleep`` between attempts.

        Returns:
            Raw ChatCompletion response on success.

        Raises:
            asyncio.TimeoutError: if all attempts time out.
            Exception: the last exception raised by
                :meth:`_call_api_completion` if all attempts fail with a
                non-timeout error.

        Called by:
            - :meth:`generate_with_context` (plain path),
            - :meth:`_generate_with_tool_loop` (per round + forced final).

        Calls:
            - :meth:`_call_api_completion`,
            - :py:func:`asyncio.wait_for`,
            - :py:func:`asyncio.sleep`.
        """
        last_error: Optional[Exception] = None
        # Range of size ``retries + 1`` so ``retries=0`` means exactly
        # one attempt with no retry.
        for attempt in range(retries + 1):
            try:
                if timeout is None:
                    return await self._call_api_completion(params)
                # Outer wrapper enforces a hard wall-clock timeout that
                # supersedes whatever the SDK does (e.g. when the SDK
                # itself is hung in DNS).
                return await asyncio.wait_for(self._call_api_completion(params), timeout=float(timeout))
            except asyncio.TimeoutError as exc:
                last_error = exc
                if attempt < retries:
                    logger.warning("Timeout on attempt %d/%d. Retrying...", attempt + 1, retries + 1)
                    # Fixed (not exponential) backoff — matches what the
                    # config exposes; for exponential, increase
                    # ``retry_delay`` config-side or rely on the SDK's
                    # built-in 429/5xx retries.
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error("All %d attempts failed with timeout", retries + 1)
            except Exception as exc:
                # Catch-all for any non-timeout failure (rate limit beyond
                # SDK retries, schema validation error, network blip,
                # etc.). We retry on these too.
                last_error = exc
                if attempt < retries:
                    logger.warning("Error on attempt %d/%d: %s. Retrying...", attempt + 1, retries + 1, exc)
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error("All %d attempts failed: %s", retries + 1, exc)

        # Defensive: the loop must have set ``last_error`` at least once
        # if it got here without returning.
        assert last_error is not None
        raise last_error

    def _extract_response_text(self, response: Any) -> str:
        """Pull ``response.choices[0].message.content`` and normalize to str.

        WHAT:
            Single-line helper; convenient seam in case providers ever
            return a different envelope shape.

        Args:
            response: Raw ChatCompletion response.

        Returns:
            str: Normalized text via :func:`_normalize_content_text`.

        Raises:
            AttributeError / IndexError if ``response`` doesn't follow
            the OpenAI shape — those are programmer errors / provider
            bugs, not user-facing.

        Called by:
            - :meth:`generate_with_context`,
            - :meth:`_generate_with_tool_loop`,
            - :meth:`_call_api`.

        Calls:
            - :func:`_normalize_content_text`.
        """
        return _normalize_content_text(response.choices[0].message.content)

    # ------- Backward-compatible _call_api -------

    async def _call_api(self, params: Dict[str, Any]) -> str:
        """Backward-compatible: returns text directly.

        WHAT:
            Older call sites used a single ``_call_api`` that returned
            text. New code uses the separated
            ``_call_api_completion`` + ``_extract_response_text`` pair.
            Kept for backward compatibility (some tests / external code
            may still call this).

        Args:
            params: API kwargs.

        Returns:
            str: Final assistant text.

        Raises:
            Whatever :meth:`_call_api_completion` raises.

        Called by:
            - (no in-tree callers; backward-compat shim).
        """
        response = await self._call_api_completion(params)
        return self._extract_response_text(response)

    # ------- Tool-calling loop -------

    async def _execute_tool(
        self,
        tool_call: Any,
        allowed_tool_names: Sequence[str],
        tool_executor: LLMToolExecutor,
        tool_context: Optional[LLMToolCallContext],
        tool_call_timeout: Optional[Union[int, float]],
    ) -> Dict[str, Any]:
        """Validate, parse, and run a single tool call from the model.

        WHAT:
            Performs four guarded steps:
              1. Reject unknown tool names with a structured error
                 message (the LLM gets to see the error and can recover
                 in the next round).
              2. JSON-decode the model-supplied ``function.arguments``;
                 reject non-object payloads.
              3. Invoke the executor (sync or async — both supported).
              4. Wrap the result (or any exception) in
                 ``{"ok": True/False, "tool": ..., "result"|"error": ...}``
                 and serialize to a JSON string for the tool message.

        Args:
            tool_call: Raw tool-call object from the OpenAI response
                (has ``.id``, ``.function.name``, ``.function.arguments``).
            allowed_tool_names: Tool names declared in this round's
                ``tools=[...]`` (anything else is rejected).
            tool_executor: User-supplied :data:`LLMToolExecutor` callable.
            tool_context: Optional context forwarded to the executor.
            tool_call_timeout: Per-call timeout; falls back to the
                generation timeout when None upstream.

        Returns:
            Dict[str, Any]: A ``role="tool"`` message ready to append to
            the conversation. Always returns — failures are encoded into
            the message body, not raised.

        Raises:
            None — every failure is converted into a structured
            ``ok: False`` tool message so the LLM sees the error and can
            self-correct.

        Called by:
            - :meth:`_generate_with_tool_loop` (one call per tool the
              model emits in a round).

        Calls:
            - User's ``tool_executor``,
            - :py:func:`asyncio.wait_for` (when timeout set),
            - :func:`_safe_json_dumps`.
        """
        # ``tool_call`` is the SDK's model object; we use ``getattr`` with
        # defaults to be tolerant of any dict-vs-object differences across
        # SDK versions.
        call_id = getattr(tool_call, "id", None)
        function = getattr(tool_call, "function", None)
        tool_name = str(getattr(function, "name", "") or "")
        raw_arguments = getattr(function, "arguments", "{}")

        if tool_name not in allowed_tool_names:
            # Unknown / hallucinated tool — return a structured error so
            # the LLM can pick a real tool name on the next round.
            return {
                "role": "tool",
                "tool_call_id": call_id,
                "content": _safe_json_dumps({"ok": False, "error": f"Unknown tool '{tool_name}'", "tool": tool_name}),
            }

        try:
            # The OpenAI tool-call spec requires arguments to be a JSON
            # object (dict). We default to ``"{}"`` for empty/missing.
            parsed_args = json.loads(raw_arguments or "{}")
            if not isinstance(parsed_args, dict):
                raise ValueError("Tool arguments must decode to a JSON object")
        except Exception as exc:
            return {
                "role": "tool",
                "tool_call_id": call_id,
                "content": _safe_json_dumps({"ok": False, "error": f"Failed to parse tool arguments: {exc}", "tool": tool_name}),
            }

        # Inner helper that calls the executor. We support both sync and
        # async executors transparently: detect coroutine / future and
        # ``await`` if needed, otherwise return the value directly.
        async def _invoke() -> Any:
            result = tool_executor(tool_name, parsed_args, tool_context)
            if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
                return await result
            return result

        try:
            if tool_call_timeout is None:
                # No per-tool timeout — rely on the outer generation
                # timeout to bound the whole loop.
                result = await _invoke()
            else:
                # Per-tool timeout (e.g. for a verify_random_semantics
                # call that might take longer than usual).
                result = await asyncio.wait_for(_invoke(), timeout=float(tool_call_timeout))
            payload = {"ok": True, "tool": tool_name, "result": result}
        except Exception as exc:
            # ``logger.exception`` includes the traceback at ERROR level,
            # which is invaluable for debugging tool implementations.
            logger.exception("Tool execution failed | tool=%s error=%s", tool_name, exc)
            payload = {"ok": False, "tool": tool_name, "error": str(exc)}

        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": _safe_json_dumps(payload),
        }

    @staticmethod
    def _assistant_message_with_tool_calls(message: Any) -> Dict[str, Any]:
        """Serialize an assistant response (with tool calls) into a chat-message dict.

        WHAT:
            The OpenAI tool-call protocol requires the assistant's
            tool-call message to be re-included in subsequent requests
            (so the model can correlate its prior tool calls with the
            tool responses). This helper converts the SDK response object
            back into the wire-format dict needed for the next round.

        Args:
            message: ``response.choices[0].message`` from the SDK.

        Returns:
            Dict[str, Any]: A ``role="assistant"`` message dict; if the
            assistant emitted any tool calls, a ``tool_calls`` key is
            attached carrying the serialized list. The ``content`` is
            normalized to a plain string (often empty when only tool
            calls were emitted).

        Raises:
            None.

        Called by:
            - :meth:`_generate_with_tool_loop`.
        """
        entry: Dict[str, Any] = {
            "role": "assistant",
            # Even when only tool calls are emitted, ``content`` is
            # typically present (empty string or None) — normalize so
            # downstream JSON serializers get a consistent shape.
            "content": _normalize_content_text(getattr(message, "content", "")),
        }
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            return entry

        # Re-serialize each tool call into its dict form. We can't pass
        # the raw SDK objects back to the API — they're not JSON-
        # serializable.
        serialized: List[Dict[str, Any]] = []
        for call in tool_calls:
            fn = getattr(call, "function", None)
            serialized.append({
                "id": getattr(call, "id", None),
                "type": getattr(call, "type", "function"),
                "function": {
                    "name": getattr(fn, "name", ""),
                    "arguments": getattr(fn, "arguments", "{}"),
                },
            })
        entry["tool_calls"] = serialized
        return entry

    async def _generate_with_tool_loop(
        self,
        messages: List[Dict[str, Any]],
        kwargs: Dict[str, Any],
        tools: List[Dict[str, Any]],
        tool_executor: LLMToolExecutor,
        tool_context: Optional[LLMToolCallContext],
        max_tool_rounds: int,
        timeout: Optional[Union[int, float]],
        retries: int,
        retry_delay: float,
    ) -> str:
        """
        Multi-round tool-calling loop.

        The LLM can call verify_syntax / verify_random_semantics during generation.
        Tool results are appended to the conversation and the LLM continues until
        it returns a final text response (no more tool calls) or max_tool_rounds
        is exceeded.

        WHAT (in detail):
            Each round:
              1. Build params (including ``tools`` so the model can call them).
              2. POST to chat completions with retries.
              3. Append the assistant message (with any tool calls) back
                 into the conversation.
              4. If no tool calls: return its text — DONE.
              5. If at the round cap: append a "stop calling tools, give
                 me the final answer" user message, drop the ``tools``
                 list, fire ONE more completion, return its text.
              6. Otherwise: execute every tool call, append each tool
                 result message, increment ``tool_round``, loop.

        Args:
            messages: Initial conversation (system + user already
                prepended).
            kwargs: Original kwargs (passed through to ``_build_api_params``
                so sampling overrides apply on every round).
            tools: Normalized OpenAI tool dicts.
            tool_executor: User's executor callable.
            tool_context: Optional context.
            max_tool_rounds: Hard cap on rounds; defaults to 3 in
                :meth:`generate_with_context`. Prevents infinite loops
                when a model can't satisfy the task.
            timeout: Per-API-call timeout (seconds).
            retries: Per-API-call retry budget.
            retry_delay: Seconds between API retries.

        Returns:
            str: Final assistant text.

        Raises:
            Whatever :meth:`_call_api_with_retries` raises (after
            exhausting retries on the final completion).

        Called by:
            - :meth:`generate_with_context` when ``tools`` is non-empty.

        Calls:
            - :meth:`_build_api_params`,
            - :meth:`_call_api_with_retries`,
            - :meth:`_assistant_message_with_tool_calls`,
            - :meth:`_execute_tool`,
            - :meth:`_extract_response_text`.
        """
        # Defensive copy — we mutate ``conversation`` in place, must not
        # leak that into the caller's list.
        conversation: List[Dict[str, Any]] = list(messages)
        # Build the allow-list of tool names the model is permitted to
        # call. Used by ``_execute_tool`` to reject hallucinations.
        allowed_tool_names = {
            str(tool.get("function", {}).get("name", ""))
            for tool in tools if isinstance(tool, dict)
        }
        # Optional tighter timeout for individual tool calls (defaults to
        # the same per-API timeout — usually fine).
        tool_call_timeout = kwargs.get("tool_call_timeout", timeout)

        tool_round = 0
        while True:
            # Each round: tools are still attached so the model is free
            # to call more (until we hit the cap below).
            params = self._build_api_params(conversation, kwargs, tools=tools)
            response = await self._call_api_with_retries(params, timeout, retries, retry_delay)

            message = response.choices[0].message
            # Echo the assistant turn back into ``conversation`` — this
            # is REQUIRED by the OpenAI tool protocol. Without it the
            # next request will fail validation because the tool
            # responses won't have a corresponding tool-call to refer to.
            conversation.append(self._assistant_message_with_tool_calls(message))

            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                # Model returned plain text → done.
                return _normalize_content_text(getattr(message, "content", ""))

            if tool_round >= max_tool_rounds:
                # Cap reached — force the model to stop using tools and
                # emit a final answer. The natural-language nudge plus
                # dropping ``tools`` from the next request is what makes
                # this work.
                logger.warning(
                    "Max tool rounds reached for model=%s (max=%d). Forcing final completion.",
                    self.model, max_tool_rounds,
                )
                conversation.append({
                    "role": "user",
                    "content": "Stop calling tools. Return the final candidate expression only.",
                })
                # Note: ``tools=None`` here — without this the model
                # would just call tools again.
                final_params = self._build_api_params(conversation, kwargs, tools=None)
                final_response = await self._call_api_with_retries(final_params, timeout, retries, retry_delay)
                return self._extract_response_text(final_response)

            tool_round += 1
            # Execute every tool call from this round serially. We don't
            # parallelize because: (a) the local executors are very fast,
            # (b) ordering matters for the tool-call -> tool-response
            # pairing in the conversation.
            for tc in tool_calls:
                tool_message = await self._execute_tool(
                    tool_call=tc,
                    # ``sorted`` for stable presentation in error
                    # messages; the membership check itself is O(n).
                    allowed_tool_names=sorted(allowed_tool_names),
                    tool_executor=tool_executor,
                    tool_context=tool_context,
                    tool_call_timeout=tool_call_timeout,
                )
                conversation.append(tool_message)

    # ------- Manual mode -------

    async def _manual_wait_for_answer(
        self, params: Dict[str, Any], timeout: Optional[Union[int, float]]
    ) -> str:
        """Human-in-the-loop "API call": file-based task queue.

        WHAT:
            Writes the prompt to ``<queue>/<uuid>.json`` (atomically),
            then polls every 500ms for a sibling ``<uuid>.answer.json``
            file. When the human operator drops the answer file in the
            queue, this method reads its ``"answer"`` field and returns
            it as the LLM response. If the answer file is malformed
            JSON, the loop silently continues (operator can fix it).

            File layout (task):
                ``{ id, created_at, model, display_prompt, messages,
                    meta: { max_tokens, ... } }``

            File layout (answer, written by the human):
                ``{ "answer": "<final response text>" }``

        Args:
            params: Same params dict that would have been sent to the
                API; we serialize the relevant pieces into the task file.
            timeout: Optional wall-clock deadline. If exceeded, raises
                ``asyncio.TimeoutError`` and the task file is left in
                place for forensic inspection.

        Returns:
            str: The ``"answer"`` field from the answer JSON, or the
            empty string if missing/null.

        Raises:
            RuntimeError: if ``manual_queue_dir`` is None (programming
                error — should never happen because the constructor
                refuses to enter manual mode without it).
            asyncio.TimeoutError: when ``timeout`` is exceeded.

        Called by:
            - :meth:`generate_with_context` (manual-mode branch).

        Calls:
            - :func:`_build_display_prompt`,
            - :func:`_iso_now`,
            - :func:`_atomic_write_json`,
            - :py:func:`asyncio.sleep`.
        """
        if self.manual_queue_dir is None:
            raise RuntimeError("manual_queue_dir is not initialized")

        # Generate a fresh uuid for this request so concurrent workers
        # don't collide on filenames.
        task_id = str(uuid.uuid4())
        messages = params.get("messages", [])
        # Pre-render a human-readable form so the operator doesn't have
        # to scrape the raw messages array themselves.
        display_prompt = _build_display_prompt(messages)

        # Capture every relevant sampling parameter into ``meta`` so the
        # operator can reproduce the request via a real LLM if needed.
        task_payload: Dict[str, Any] = {
            "id": task_id,
            "created_at": _iso_now(),
            "model": params.get("model"),
            "display_prompt": display_prompt,
            "messages": messages,
            "meta": {
                "max_tokens": params.get("max_tokens"),
                "max_completion_tokens": params.get("max_completion_tokens"),
                "temperature": params.get("temperature"),
                "top_p": params.get("top_p"),
                "reasoning_effort": params.get("reasoning_effort"),
                "verbosity": params.get("verbosity"),
            },
        }

        task_path = self.manual_queue_dir / f"{task_id}.json"
        answer_path = self.manual_queue_dir / f"{task_id}.answer.json"

        _atomic_write_json(task_path, task_payload)
        logger.info("[manual_mode] Task enqueued: %s", task_path)

        # Wall-clock start; we use ``time.time()`` (not the event-loop
        # clock) to mirror the timeout's wall-clock semantics.
        start = time.time()
        # 500ms is a comfortable polling interval — fast enough to feel
        # responsive, slow enough to keep CPU/disk load negligible.
        poll_interval = 0.5

        while True:
            if answer_path.exists():
                try:
                    data = json.loads(answer_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    # Malformed JSON — the operator may be mid-write or
                    # using a non-UTF-8 editor. Warn and keep polling
                    # rather than failing the iteration.
                    logger.warning("[manual_mode] Failed to parse answer for %s: %s", task_id, exc)
                    await asyncio.sleep(poll_interval)
                    continue
                logger.info("[manual_mode] Answer received for %s", task_id)
                # Tolerant retrieval: missing or null -> empty string.
                return str(data.get("answer") or "")

            if timeout is not None and (time.time() - start) > float(timeout):
                raise asyncio.TimeoutError(
                    f"Manual mode timed out after {timeout}s waiting for task {task_id}"
                )
            await asyncio.sleep(poll_interval)
