"""Map PydanticAI ``agent.iter()`` events to SSE-ready event tuples.

This is the bridge between the agent runtime (token deltas, tool calls)
and the transport-agnostic :mod:`server.stream` primitive. The exported
:func:`run_agent_stream` is an ``EventProducer`` as defined in
:mod:`server.stream`: it yields ``(event_name, payload)`` tuples and
honours the ``cancel_event`` parameter so both client-abort and the
``stream/cancel`` registry can stop it mid-generation.

Event translation
-----------------

| PydanticAI event              | Emitted SSE event                       |
| ----------------------------- | --------------------------------------- |
| ``PartStartEvent`` (text)     | nothing (wait for delta)                |
| ``PartStartEvent`` (thinking) | ``thinking`` with empty delta (cursor)  |
| ``PartStartEvent`` (tool)     | ``tool_call`` with partial args         |
| ``PartDeltaEvent`` Text       | ``token`` ``{"delta": "..."}``          |
| ``PartDeltaEvent`` Thinking   | ``thinking`` ``{"delta": "..."}``       |
| ``PartDeltaEvent`` ToolCall   | ``tool_call`` ``{"args_delta": "..."}`` |
| ``FunctionToolCallEvent``     | ``tool_call`` ``{id, tool, args}``      |
| ``FunctionToolResultEvent``   | ``tool_result`` ``{id, result, error}`` |
| ``FinalResultEvent``          | nothing (handled by token deltas)       |
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator

from pydantic_ai import Agent
from pydantic_ai.messages import (
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
)

log = logging.getLogger(__name__)

# Sentinel queued after the worker finishes (clean or failed) so the
# consumer generator knows to stop. Using an object() avoids clashing
# with any legitimate event payload.
_WORKER_DONE = object()


async def run_agent_stream(
    agent: Agent,
    user_prompt: str,
    *,
    cancel_event: asyncio.Event,
    mcp_toolset=None,
) -> AsyncIterator[tuple[str, Any]]:
    """Drive one ``agent.iter()`` run and yield SSE event tuples.

    A worker task owns the whole lifecycle (MCP toolset enter/exit + the
    pydantic-ai iteration) so anyio's task-local cancel scopes stay in one
    task. The public generator just drains a queue, which is safe to pump
    from the per-``__anext__`` tasks that ``stream_iter`` creates.

    ``mcp_toolset`` (if provided) is entered for the duration of the run so
    tool calls work.
    """
    queue: asyncio.Queue[Any] = asyncio.Queue()

    async def _worker() -> None:
        try:
            if mcp_toolset is not None:
                async with mcp_toolset:
                    async for ev in _iter_agent(agent, user_prompt, cancel_event):
                        await queue.put(ev)
            else:
                async for ev in _iter_agent(agent, user_prompt, cancel_event):
                    await queue.put(ev)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("agent worker failed")
            await queue.put(
                ("error", {"message": str(exc), "kind": exc.__class__.__name__})
            )
        finally:
            await queue.put(_WORKER_DONE)

    worker = asyncio.create_task(_worker())
    try:
        while True:
            item = await queue.get()
            if item is _WORKER_DONE:
                break
            yield item
    finally:
        if not worker.done():
            cancel_event.set()
            worker.cancel()
            try:
                await worker
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass


async def _iter_agent(
    agent: Agent,
    user_prompt: str,
    cancel_event: asyncio.Event,
) -> AsyncIterator[tuple[str, Any]]:
    # Track open tool calls so we can correlate PartDelta updates with the
    # eventual FunctionToolCallEvent / Result. Key = tool_call_id.
    open_tool_calls: dict[str, dict[str, Any]] = {}

    try:
        async with agent.iter(user_prompt) as run:
            async for node in run:
                if cancel_event.is_set():
                    break

                if Agent.is_model_request_node(node):
                    # node.stream(ctx) is an @asynccontextmanager yielding an
                    # AgentStream iterator; it is NOT itself an async iterator.
                    async with node.stream(run.ctx) as event_stream:
                        async for event in event_stream:
                            if cancel_event.is_set():
                                break
                            async for sse in _translate_model_event(event, open_tool_calls):
                                yield sse

                elif Agent.is_call_tools_node(node):
                    async with node.stream(run.ctx) as event_stream:
                        async for event in event_stream:
                            if cancel_event.is_set():
                                break
                            async for sse in _translate_tool_event(event, open_tool_calls):
                                yield sse

                elif Agent.is_end_node(node):
                    # Final node: nothing extra to emit. Token deltas and
                    # tool results already carried all the user-visible
                    # content; the caller will see `done` from stream_iter.
                    pass
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("agent run failed")
        yield (
            "error",
            {
                "message": str(exc),
                "kind": exc.__class__.__name__,
            },
        )


async def _translate_model_event(
    event: Any,
    open_tool_calls: dict[str, dict[str, Any]],
) -> AsyncIterator[tuple[str, Any]]:
    if isinstance(event, PartStartEvent):
        part = event.part
        if isinstance(part, TextPart):
            if part.content:
                yield ("token", {"delta": part.content})
        elif isinstance(part, ThinkingPart):
            # Emit an empty thinking delta so the UI can switch into a
            # "Thinking..." state even before any content streams.
            yield ("thinking", {"delta": part.content or ""})
        elif isinstance(part, ToolCallPart):
            tc_id = part.tool_call_id or f"tc-{event.index}"
            open_tool_calls[tc_id] = {
                "id": tc_id,
                "tool": part.tool_name,
                "args_buffer": "",
            }
            yield (
                "tool_call",
                {
                    "id": tc_id,
                    "tool": part.tool_name,
                    "args": part.args if not isinstance(part.args, str) else None,
                    "partial": True,
                },
            )

    elif isinstance(event, PartDeltaEvent):
        delta = event.delta
        if isinstance(delta, TextPartDelta):
            if delta.content_delta:
                yield ("token", {"delta": delta.content_delta})
        elif isinstance(delta, ThinkingPartDelta):
            if delta.content_delta:
                yield ("thinking", {"delta": delta.content_delta})
        elif isinstance(delta, ToolCallPartDelta):
            if delta.tool_call_id and delta.args_delta is not None:
                rec = open_tool_calls.setdefault(
                    delta.tool_call_id,
                    {"id": delta.tool_call_id, "tool": delta.tool_name_delta, "args_buffer": ""},
                )
                if isinstance(delta.args_delta, str):
                    rec["args_buffer"] += delta.args_delta
                yield (
                    "tool_call",
                    {
                        "id": delta.tool_call_id,
                        "tool": rec.get("tool"),
                        "args_delta": delta.args_delta
                        if isinstance(delta.args_delta, str)
                        else None,
                        "partial": True,
                    },
                )

    elif isinstance(event, FinalResultEvent):
        # FinalResultEvent carries the typed output marker. We don't emit
        # anything separate - the caller reconstructs the output from the
        # accumulated token deltas. If a caller needs the typed output
        # object, it should use the non-streaming endpoint.
        return


async def _translate_tool_event(
    event: Any,
    open_tool_calls: dict[str, dict[str, Any]],
) -> AsyncIterator[tuple[str, Any]]:
    if isinstance(event, FunctionToolCallEvent):
        part = event.part
        tc_id = part.tool_call_id or f"tc-{id(part)}"
        # Args are now fully resolved (JSON or dict).
        args: Any = part.args
        if isinstance(args, str):
            # Keep it as a string so the UI can render raw; the tool runner
            # will parse it.
            pass
        yield (
            "tool_call",
            {
                "id": tc_id,
                "tool": part.tool_name,
                "args": args,
                "partial": False,
            },
        )

    elif isinstance(event, FunctionToolResultEvent):
        result = event.result
        tc_id = getattr(result, "tool_call_id", None) or f"tc-{id(result)}"
        content = getattr(result, "content", None)
        is_error = bool(getattr(result, "is_error", False))
        yield (
            "tool_result",
            {
                "id": tc_id,
                "result": None if is_error else content,
                "error": content if is_error else None,
            },
        )
