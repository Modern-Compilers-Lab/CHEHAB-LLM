"""
OpenAI API interface for LLMs.

Supports:
- Standard chat completions with retry logic
- Tool-calling loop for mutation-time verification (verify_syntax, verify_random_semantics)
- Manual mode (human-in-the-loop) via task queue directory
- OpenAI reasoning models (o1, o3, gpt-5) with max_completion_tokens
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from fhe_evolve.llm.base import (
    LLMInterface,
    LLMToolCallContext,
    LLMToolExecutor,
    LLMToolSpec,
)

logger = logging.getLogger(__name__)

OPENAI_REASONING_MODEL_PREFIXES = (
    "o1-", "o1", "o3-", "o3", "o4-",
    "gpt-5-", "gpt-5", "gpt-oss-120b", "gpt-oss-20b",
)


def _langfuse_is_configured() -> bool:
    """Enable Langfuse only when the env-based client config is present."""
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY")) and bool(
        os.environ.get("LANGFUSE_SECRET_KEY")
    )


try:
    if _langfuse_is_configured():
        from langfuse.openai import openai
    else:
        import openai
except ImportError:
    import openai


def _iso_now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _build_display_prompt(messages: List[Dict[str, Any]]) -> str:
    chunks: List[str] = []
    for m in messages:
        role = str(m.get("role", "user")).upper()
        content = m.get("content", "")
        if content is None:
            content = ""
        chunks.append(f"### {role}\n{content}\n")
    return "\n".join(chunks).rstrip() + "\n"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _normalize_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text", "")) if isinstance(item, dict) and item.get("type") == "text" else str(item)
            for item in content
        )
    return str(content)


def _safe_json_dumps(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return json.dumps({"ok": False, "error": f"Non-serializable tool result: {type(value).__name__}"})


class OpenAILLM(LLMInterface):
    """LLM interface using OpenAI-compatible APIs with optional tool-calling."""

    def __init__(self, model_cfg: Optional[dict] = None):
        self.model = model_cfg.name
        self.system_message = model_cfg.system_message
        self.temperature = model_cfg.temperature
        self.top_p = model_cfg.top_p
        self.max_tokens = model_cfg.max_tokens
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries
        self.retry_delay = model_cfg.retry_delay
        self.api_base = model_cfg.api_base
        self.api_key = model_cfg.api_key
        self.random_seed = getattr(model_cfg, "random_seed", None)
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)

        self.manual_mode = getattr(model_cfg, "manual_mode", False) is True
        self.manual_queue_dir: Optional[Path] = None

        if self.manual_mode:
            qdir = getattr(model_cfg, "_manual_queue_dir", None)
            if not qdir:
                raise ValueError(
                    "Manual mode is enabled but manual_queue_dir is missing. "
                    "This should be injected by the FHEEvolve controller."
                )
            self.manual_queue_dir = Path(str(qdir)).expanduser().resolve()
            self.manual_queue_dir.mkdir(parents=True, exist_ok=True)
            self.client = None
        else:
            max_retries = self.retries if self.retries is not None else 0
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
                max_retries=max_retries,
            )

        if not hasattr(logger, "_initialized_models"):
            logger._initialized_models = set()
        if self.model not in logger._initialized_models:
            logger.info("Initialized OpenAI LLM with model: %s", self.model)
            logger._initialized_models.add(self.model)

    async def generate(self, prompt: str, **kwargs) -> str:
        return await self.generate_with_context(
            system_message=self.system_message,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        formatted_messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_message}
        ]
        formatted_messages.extend(messages)

        retries = int(kwargs.get("retries", self.retries) or 0)
        retry_delay = float(kwargs.get("retry_delay", self.retry_delay) or 0.0)

        # Tool-calling parameters
        tools = kwargs.get("tools")
        tool_executor: Optional[LLMToolExecutor] = kwargs.get("tool_executor")
        tool_context: Optional[LLMToolCallContext] = kwargs.get("tool_context")
        max_tool_rounds = max(0, int(kwargs.get("max_tool_rounds", 3) or 3))

        # Manual mode ignores tools
        if self.manual_mode:
            if tools:
                logger.warning("Tool use requested in manual mode; tools ignored.")
            params = self._build_api_params(formatted_messages, kwargs, tools=None)
            return await self._manual_wait_for_answer(params, timeout=kwargs.get("timeout"))

        timeout = kwargs.get("timeout", self.timeout)

        # Route to tool-calling loop if tools are provided
        normalized_tools = self._normalize_tools(tools)
        if normalized_tools:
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
        params = self._build_api_params(formatted_messages, kwargs, tools=None)
        response = await self._call_api_with_retries(params, timeout, retries, retry_delay)
        return self._extract_response_text(response)

    # ------- API params & helpers -------

    def _is_openai_reasoning_model(self) -> bool:
        return str(self.model).lower().startswith(OPENAI_REASONING_MODEL_PREFIXES)

    def _normalize_tools(self, tools: Any) -> List[Dict[str, Any]]:
        if not tools:
            return []
        normalized: List[Dict[str, Any]] = []
        for item in tools:
            if isinstance(item, LLMToolSpec):
                normalized.append(item.to_openai_tool())
            elif isinstance(item, dict):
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
        is_reasoning = self._is_openai_reasoning_model()

        if is_reasoning:
            params: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_completion_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            re_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if re_effort is not None:
                params["reasoning_effort"] = re_effort
            if "verbosity" in kwargs:
                params["verbosity"] = kwargs["verbosity"]
        else:
            params = {
                "model": self.model,
                "messages": messages,
                "temperature": kwargs.get("temperature", self.temperature),
                "top_p": kwargs.get("top_p", self.top_p),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            re_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if re_effort is not None:
                params["reasoning_effort"] = re_effort

        seed = kwargs.get("seed", self.random_seed)
        if seed is not None:
            if self.api_base == "https://generativelanguage.googleapis.com/v1beta/openai/":
                logger.warning("Skipping seed for Google AI Studio (unsupported).")
            else:
                params["seed"] = seed

        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        return params

    async def _call_api_completion(self, params: Dict[str, Any]) -> Any:
        if self.client is None:
            raise RuntimeError("OpenAI client is not initialized (manual_mode?)")

        create_fn = self.client.chat.completions.create
        create_mod = getattr(type(create_fn), "__module__", "")

        # Avoid thread-executor deadlock with unittest.mock objects
        if isinstance(create_mod, str) and create_mod.startswith("unittest.mock"):
            response = create_fn(**params)
        else:
            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(None, lambda: create_fn(**params))

        logger.debug("API parameters: %s", params)
        logger.debug("API response: %s", _normalize_content_text(response.choices[0].message.content))
        return response

    async def _call_api_with_retries(
        self, params: Dict[str, Any],
        timeout: Optional[Union[int, float]],
        retries: int, retry_delay: float,
    ) -> Any:
        last_error: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                if timeout is None:
                    return await self._call_api_completion(params)
                return await asyncio.wait_for(self._call_api_completion(params), timeout=float(timeout))
            except asyncio.TimeoutError as exc:
                last_error = exc
                if attempt < retries:
                    logger.warning("Timeout on attempt %d/%d. Retrying...", attempt + 1, retries + 1)
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error("All %d attempts failed with timeout", retries + 1)
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    logger.warning("Error on attempt %d/%d: %s. Retrying...", attempt + 1, retries + 1, exc)
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error("All %d attempts failed: %s", retries + 1, exc)

        assert last_error is not None
        raise last_error

    def _extract_response_text(self, response: Any) -> str:
        return _normalize_content_text(response.choices[0].message.content)

    # ------- Backward-compatible _call_api -------

    async def _call_api(self, params: Dict[str, Any]) -> str:
        """Backward-compatible: returns text directly."""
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
        call_id = getattr(tool_call, "id", None)
        function = getattr(tool_call, "function", None)
        tool_name = str(getattr(function, "name", "") or "")
        raw_arguments = getattr(function, "arguments", "{}")

        if tool_name not in allowed_tool_names:
            return {
                "role": "tool",
                "tool_call_id": call_id,
                "content": _safe_json_dumps({"ok": False, "error": f"Unknown tool '{tool_name}'", "tool": tool_name}),
            }

        try:
            parsed_args = json.loads(raw_arguments or "{}")
            if not isinstance(parsed_args, dict):
                raise ValueError("Tool arguments must decode to a JSON object")
        except Exception as exc:
            return {
                "role": "tool",
                "tool_call_id": call_id,
                "content": _safe_json_dumps({"ok": False, "error": f"Failed to parse tool arguments: {exc}", "tool": tool_name}),
            }

        async def _invoke() -> Any:
            result = tool_executor(tool_name, parsed_args, tool_context)
            if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
                return await result
            return result

        try:
            if tool_call_timeout is None:
                result = await _invoke()
            else:
                result = await asyncio.wait_for(_invoke(), timeout=float(tool_call_timeout))
            payload = {"ok": True, "tool": tool_name, "result": result}
        except Exception as exc:
            logger.exception("Tool execution failed | tool=%s error=%s", tool_name, exc)
            payload = {"ok": False, "tool": tool_name, "error": str(exc)}

        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": _safe_json_dumps(payload),
        }

    @staticmethod
    def _assistant_message_with_tool_calls(message: Any) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "role": "assistant",
            "content": _normalize_content_text(getattr(message, "content", "")),
        }
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            return entry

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
        """
        conversation: List[Dict[str, Any]] = list(messages)
        allowed_tool_names = {
            str(tool.get("function", {}).get("name", ""))
            for tool in tools if isinstance(tool, dict)
        }
        tool_call_timeout = kwargs.get("tool_call_timeout", timeout)

        tool_round = 0
        while True:
            params = self._build_api_params(conversation, kwargs, tools=tools)
            response = await self._call_api_with_retries(params, timeout, retries, retry_delay)

            message = response.choices[0].message
            conversation.append(self._assistant_message_with_tool_calls(message))

            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                return _normalize_content_text(getattr(message, "content", ""))

            if tool_round >= max_tool_rounds:
                logger.warning(
                    "Max tool rounds reached for model=%s (max=%d). Forcing final completion.",
                    self.model, max_tool_rounds,
                )
                conversation.append({
                    "role": "user",
                    "content": "Stop calling tools. Return the final candidate expression only.",
                })
                final_params = self._build_api_params(conversation, kwargs, tools=None)
                final_response = await self._call_api_with_retries(final_params, timeout, retries, retry_delay)
                return self._extract_response_text(final_response)

            tool_round += 1
            for tc in tool_calls:
                tool_message = await self._execute_tool(
                    tool_call=tc,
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
        if self.manual_queue_dir is None:
            raise RuntimeError("manual_queue_dir is not initialized")

        task_id = str(uuid.uuid4())
        messages = params.get("messages", [])
        display_prompt = _build_display_prompt(messages)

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

        start = time.time()
        poll_interval = 0.5

        while True:
            if answer_path.exists():
                try:
                    data = json.loads(answer_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    logger.warning("[manual_mode] Failed to parse answer for %s: %s", task_id, exc)
                    await asyncio.sleep(poll_interval)
                    continue
                logger.info("[manual_mode] Answer received for %s", task_id)
                return str(data.get("answer") or "")

            if timeout is not None and (time.time() - start) > float(timeout):
                raise asyncio.TimeoutError(
                    f"Manual mode timed out after {timeout}s waiting for task {task_id}"
                )
            await asyncio.sleep(poll_interval)
