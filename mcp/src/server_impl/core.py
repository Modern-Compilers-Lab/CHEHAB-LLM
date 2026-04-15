"""Core JSON-RPC/MCP server implementation."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError as PydanticValidationError

from adapter.chehab_runner_impl import ChehabRunner
from config import ServerConfig
from constants import ACCEPTED_PROTOCOL_VERSIONS, SERVER_NAME, SERVER_VERSION, SUPPORTED_PROTOCOL_VERSION
from errors import JsonRpcError, ToolExecutionError, ValidationError
from jobs import JobManager
from jsonrpc import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    RESOURCE_NOT_FOUND,
    make_error,
    make_result,
)
from prompts import PromptProvider
from resources import ResourceProvider
from schema_models import BackgroundToolAcceptedOutput, ToolErrorOutput

from .completion import CompletionMixin
from .responses import require_dict, tool_error, tool_success
from .tool_registry import build_tool_registry
from .types import ToolSpec


class ChehabMCPServer(CompletionMixin):
    """MCP server with tools/resources/prompts for CHEHAB compiler workflows."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.runner = ChehabRunner(config)
        self.jobs = JobManager(
            max_workers=config.max_workers,
            max_error_length=config.max_error_message_length,
            shutdown_timeout_seconds=config.job_shutdown_timeout_seconds,
        )
        self.resources = ResourceProvider(self.runner, self.jobs)
        self.prompts = PromptProvider()
        self._initialize_received = False
        self._initialized = False
        self._tools = self._build_tool_registry()

    def close(self) -> None:
        self.jobs.shutdown()

    def _build_tool_registry(self) -> dict[str, ToolSpec]:
        return build_tool_registry(self)

    def handle_jsonrpc_message(self, message: Any) -> list[dict[str, Any]]:
        """Handle one JSON-RPC message (single or batch) and return responses."""
        if isinstance(message, list):
            if not message:
                return [make_error(None, INVALID_REQUEST, "Invalid Request")]
            responses: list[dict[str, Any]] = []
            for item in message:
                response = self._handle_single(item)
                if response is not None:
                    responses.append(response)
            return responses

        response = self._handle_single(message)
        return [response] if response is not None else []

    def _handle_single(self, message: Any) -> dict[str, Any] | None:
        try:
            self._validate_message(message)
            method = message["method"]
            params = message.get("params", {})
            request_id = message.get("id")
            is_notification = "id" not in message

            if method == "initialize":
                if self._initialize_received:
                    raise JsonRpcError(INVALID_REQUEST, "initialize already received.")
                result = self._handle_initialize(params)
                self._initialize_received = True
                if is_notification:
                    return None
                return make_result(request_id, result)

            if method == "notifications/initialized":
                if not self._initialize_received:
                    raise JsonRpcError(
                        INVALID_REQUEST,
                        "notifications/initialized received before initialize.",
                    )
                self._initialized = True
                return None

            if method == "notifications/cancelled":
                self._handle_cancelled(params)
                return None

            if method == "ping":
                if is_notification:
                    return None
                return make_result(request_id, {})

            if not self._initialized:
                raise JsonRpcError(
                    INVALID_REQUEST,
                    "Server not initialized. Call initialize then notifications/initialized.",
                )

            if method == "tools/list":
                if is_notification:
                    return None
                return make_result(request_id, {"tools": self._list_tools()})

            if method == "tools/call":
                if is_notification:
                    return None
                return make_result(request_id, self._handle_tools_call(params))

            if method == "resources/list":
                if is_notification:
                    return None
                return make_result(request_id, {"resources": self.resources.list_resources()})

            if method == "resources/templates/list":
                if is_notification:
                    return None
                return make_result(request_id, {"resourceTemplates": self.resources.list_templates()})

            if method == "resources/read":
                if is_notification:
                    return None
                uri = require_dict(params).get("uri")
                if not isinstance(uri, str):
                    raise JsonRpcError(INVALID_PARAMS, "resources/read requires string params.uri")
                try:
                    content = self.resources.read_resource(uri)
                except (ValidationError, ValueError) as exc:
                    raise JsonRpcError(RESOURCE_NOT_FOUND, str(exc)) from exc
                return make_result(request_id, {"contents": [content.to_payload()]})

            if method == "prompts/list":
                if is_notification:
                    return None
                return make_result(request_id, {"prompts": self.prompts.list_prompts()})

            if method == "prompts/get":
                if is_notification:
                    return None
                param_map = require_dict(params)
                name = param_map.get("name")
                if not isinstance(name, str):
                    raise JsonRpcError(INVALID_PARAMS, "prompts/get requires string params.name")
                arguments = param_map.get("arguments", {})
                if not isinstance(arguments, dict):
                    raise JsonRpcError(INVALID_PARAMS, "prompts/get params.arguments must be object")
                try:
                    prompt = self.prompts.get_prompt(name, arguments)
                except ValueError as exc:
                    raise JsonRpcError(INVALID_PARAMS, str(exc)) from exc
                return make_result(request_id, prompt)

            if method == "completion/complete":
                if is_notification:
                    return None
                return make_result(request_id, self._handle_completion(params))

            raise JsonRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

        except JsonRpcError as exc:
            request_id = message.get("id") if isinstance(message, dict) else None
            # JSON-RPC 2.0: never respond to notifications (no "id" field).
            if isinstance(message, dict) and "id" not in message:
                return None
            return make_error(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # pylint: disable=broad-except
            request_id = message.get("id") if isinstance(message, dict) else None
            if isinstance(message, dict) and "id" not in message:
                return None
            return make_error(request_id, INTERNAL_ERROR, str(exc))

    def _handle_cancelled(self, params: Any) -> None:
        """Handle notifications/cancelled - best-effort cancel of a running job."""
        if not isinstance(params, dict):
            return
        request_id = params.get("requestId")
        reason = params.get("reason", "Client cancelled")
        # MCP cancellation targets a request id, but this server dispatches
        # long-running work via the background job system.  There is no 1:1
        # mapping from JSON-RPC request ids to jobs, so this is a no-op for
        # now.  Clients should use the chehab.cancel_job tool instead.
        _ = request_id, reason

    def _handle_initialize(self, params: Any) -> dict[str, Any]:
        param_map = require_dict(params)
        client_version = param_map.get("protocolVersion")
        accepted = ACCEPTED_PROTOCOL_VERSIONS
        if client_version is not None and client_version not in accepted:
            raise JsonRpcError(
                INVALID_PARAMS,
                f"Unsupported protocol version: {client_version!r}. "
                f"Server supports {SUPPORTED_PROTOCOL_VERSION!r}.",
            )
        # Respond with the client's requested version when it is accepted so the
        # client does not reject the handshake response (e.g. OpenAI Codex sends
        # the older 2025-06-18 version and expects it back).
        negotiated_version = client_version if client_version in accepted else SUPPORTED_PROTOCOL_VERSION
        return {
            "protocolVersion": negotiated_version,
            "serverInfo": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
            },
            "capabilities": {
                "tools": {
                    "listChanged": False,
                },
                "resources": {
                    "listChanged": False,
                    "subscribe": False,
                },
                "prompts": {
                    "listChanged": False,
                },
                "completions": {},
            },
            "instructions": (
                "CHEHAB MCP server exposes build/compile/run plus egraph and RL optimization workflows. "
                "Use tools for execution and resources for logs/artifacts."
            ),
        }

    def _list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for spec in self._tools.values():
            tools.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.args_model.model_json_schema(),
                    "outputSchema": self._tool_output_schema(spec),
                    "annotations": {
                        "readOnlyHint": spec.read_only,
                        "destructiveHint": spec.destructive,
                        "idempotentHint": spec.read_only,
                        "openWorldHint": spec.open_world,
                    },
                }
            )
        return tools

    def _handle_tools_call(self, params: Any) -> dict[str, Any]:
        param_map = require_dict(params)
        name = param_map.get("name")
        if not isinstance(name, str):
            raise JsonRpcError(INVALID_PARAMS, "tools/call requires string params.name")
        if name not in self._tools:
            raise JsonRpcError(INVALID_PARAMS, f"Unknown tool: {name}")

        spec = self._tools[name]
        arguments = param_map.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise JsonRpcError(INVALID_PARAMS, "tools/call params.arguments must be object")

        try:
            parsed = spec.args_model.model_validate(arguments)
        except PydanticValidationError as exc:
            raise JsonRpcError(
                INVALID_PARAMS,
                "Invalid tool arguments",
                data=_summarize_validation_errors(exc),
            ) from exc

        if hasattr(parsed, "timeout_seconds") and getattr(parsed, "timeout_seconds") is None:
            parsed = parsed.model_copy(update={"timeout_seconds": self.config.default_timeout_seconds})

        should_background = bool(getattr(parsed, "background", False))

        try:
            if should_background:
                job = self.jobs.submit(
                    tool_name=name,
                    params=parsed.model_dump(),
                    fn=lambda cancel_event: spec.handler(parsed, cancel_event),
                )
                payload = {
                    "job_id": job.job_id,
                    "status": job.status.value,
                    "background": True,
                }
                payload = BackgroundToolAcceptedOutput.model_validate(payload).model_dump()
                return tool_success(payload)

            payload = spec.handler(parsed, None)
            payload = spec.output_model.model_validate(payload).model_dump()
            return tool_success(payload)
        except PydanticValidationError as exc:
            payload = {
                "error": "Tool output did not match declared output schema",
                "tool": name,
                "details": _summarize_validation_errors(exc),
            }
            payload = ToolErrorOutput.model_validate(payload).model_dump()
            return tool_error(payload)
        except (ValidationError, ToolExecutionError, ValueError) as exc:
            payload = {
                "error": str(exc),
                "tool": name,
            }
            if isinstance(exc, ToolExecutionError):
                payload.update(exc.payload)
            payload = ToolErrorOutput.model_validate(payload).model_dump()
            return tool_error(payload)

    def _tool_output_schema(self, spec: ToolSpec) -> dict[str, Any]:
        variants = [spec.output_model.model_json_schema()]
        if spec.supports_background:
            variants.append(BackgroundToolAcceptedOutput.model_json_schema())
        variants.append(ToolErrorOutput.model_json_schema())
        return {"oneOf": variants}

    def _job_status(self, job_id: str) -> dict[str, Any]:
        record = self.jobs.get(job_id)
        if record is None:
            raise ValidationError(f"Unknown job id: {job_id}")
        return record.to_public_dict()

    def _cancel_job(self, job_id: str) -> dict[str, Any]:
        exists = self.jobs.get(job_id)
        if exists is None:
            raise ValidationError(f"Unknown job id: {job_id}")
        requested = self.jobs.cancel(job_id)
        record = self.jobs.get(job_id)
        payload = record.to_public_dict() if record is not None else {"job_id": job_id}
        payload["cancel_requested"] = requested
        return payload

    def _get_artifact(self, benchmark: str, artifact: str) -> dict[str, Any]:
        data = self.runner.get_benchmark_artifact(benchmark, artifact)
        return {
            "benchmark": benchmark,
            "artifact": artifact,
            "data": data,
        }

    @staticmethod
    def _validate_message(message: Any) -> None:
        if not isinstance(message, dict):
            raise JsonRpcError(INVALID_REQUEST, "Request must be a JSON object")
        if message.get("jsonrpc") != "2.0":
            raise JsonRpcError(INVALID_REQUEST, "jsonrpc must be '2.0'")
        method = message.get("method")
        if not isinstance(method, str):
            raise JsonRpcError(INVALID_REQUEST, "method must be a string")


_MAX_VALIDATION_ERRORS = 10


def _summarize_validation_errors(exc: PydanticValidationError) -> dict[str, Any]:
    errors = exc.errors()
    summary = [
        {
            "loc": list(entry.get("loc", ())),
            "msg": entry.get("msg", ""),
            "type": entry.get("type", ""),
        }
        for entry in errors[:_MAX_VALIDATION_ERRORS]
    ]
    data: dict[str, Any] = {"error_count": len(errors), "errors": summary}
    if len(errors) > _MAX_VALIDATION_ERRORS:
        data["truncated"] = len(errors) - _MAX_VALIDATION_ERRORS
    return data


__all__ = ["ChehabMCPServer"]
