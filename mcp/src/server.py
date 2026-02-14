"""CHEHAB MCP server implementation (stdio transport)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable

from pydantic import BaseModel, ValidationError as PydanticValidationError

from adapter.chehab_runner import ChehabRunner
from config import ServerConfig
from constants import ALLOWED_ARTIFACTS, DEFAULT_MAX_CONTENT_LENGTH, SERVER_NAME, SERVER_VERSION
from errors import JsonRpcError, ToolExecutionError, ValidationError
from jobs import JobManager
from jsonrpc import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RESOURCE_NOT_FOUND,
    make_error,
    make_result,
)
from prompts import PromptProvider
from resources import ResourceProvider
from schemas import (
    BackgroundToolAcceptedOutput,
    BuildArgs,
    BuildHEOutput,
    BuildOutput,
    BuildHEArgs,
    CancelJobArgs,
    CancelJobOutput,
    CollectDiagnosticsArgs,
    CompileBenchmarkOutput,
    CompileBenchmarkArgs,
    ConfigureBuildOutput,
    ConfigureBuildArgs,
    DiagnosticsOutput,
    EgraphOptimizeOutput,
    EgraphOptimizeArgs,
    GenerateIOOutput,
    GenerateIOArgs,
    GetArtifactOutput,
    GetArtifactArgs,
    JobRecordOutput,
    JobStatusArgs,
    ListBenchmarksOutput,
    ListBenchmarksArgs,
    ProjectDetailsArgs,
    ProjectDetailsOutput,
    RunHEOutput,
    RunVeclangExpressionArgs,
    RunVeclangExpressionOutput,
    RunHEArgs,
    SymbolLookupArgs,
    SymbolLookupOutput,
    ToolErrorOutput,
)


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


class ChehabMCPServer:
    """MCP server with tools/resources/prompts for CHEHAB compiler workflows."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.runner = ChehabRunner(config)
        self.jobs = JobManager(max_workers=config.max_workers)
        self.resources = ResourceProvider(self.runner, self.jobs)
        self.prompts = PromptProvider()
        self._initialized = False
        self._tools = self._build_tool_registry()

    def close(self) -> None:
        self.jobs.shutdown()

    def _build_tool_registry(self) -> dict[str, ToolSpec]:
        return {
            "chehab.list_benchmarks": ToolSpec(
                name="chehab.list_benchmarks",
                description="List available CHEHAB benchmark targets.",
                args_model=ListBenchmarksArgs,
                handler=lambda _args, _cancel: {"benchmarks": self.runner.list_benchmarks()},
                output_model=ListBenchmarksOutput,
                read_only=True,
                destructive=False,
                open_world=False,
            ),
            "chehab.configure_build": ToolSpec(
                name="chehab.configure_build",
                description="Run CMake configure for CHEHAB root project.",
                args_model=ConfigureBuildArgs,
                handler=lambda args, cancel: self.runner.configure_build(
                    cmake_args=args.cmake_args,
                    build_dir=args.build_dir,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=ConfigureBuildOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.build": ToolSpec(
                name="chehab.build",
                description="Build the configured CHEHAB project.",
                args_model=BuildArgs,
                handler=lambda args, cancel: self.runner.build(
                    target=args.target,
                    jobs=args.jobs,
                    build_dir=args.build_dir,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=BuildOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.generate_io": ToolSpec(
                name="chehab.generate_io",
                description="Generate benchmark IO fixtures using benchmark generator script.",
                args_model=GenerateIOArgs,
                handler=lambda args, cancel: self.runner.generate_io(
                    benchmark=args.benchmark,
                    slot_count=args.slot_count,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=GenerateIOOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.compile_benchmark": ToolSpec(
                name="chehab.compile_benchmark",
                description="Run benchmark executable to trigger CHEHAB compilation phase and collect metrics.",
                args_model=CompileBenchmarkArgs,
                handler=lambda args, cancel: self.runner.compile_benchmark(
                    benchmark=args.benchmark,
                    vectorize_code=args.vectorize_code,
                    slot_count=args.slot_count,
                    optimization_method=args.optimization_method,
                    window=args.window,
                    call_quantifier=args.call_quantifier,
                    cse=args.cse,
                    const_folding=args.const_folding,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=CompileBenchmarkOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.build_he": ToolSpec(
                name="chehab.build_he",
                description="Build generated homomorphic code in benchmark HE folder.",
                args_model=BuildHEArgs,
                handler=lambda args, cancel: self.runner.build_he(
                    benchmark=args.benchmark,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=BuildHEOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.run_he": ToolSpec(
                name="chehab.run_he",
                description="Run the generated HE executable and parse runtime/noise metrics.",
                args_model=RunHEArgs,
                handler=lambda args, cancel: self.runner.run_he(
                    benchmark=args.benchmark,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=RunHEOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.egraph_optimize": ToolSpec(
                name="chehab.egraph_optimize",
                description="Run Rust egraph optimizer on one expression/input file.",
                args_model=EgraphOptimizeArgs,
                handler=lambda args, cancel: self.runner.egraph_optimize(
                    vector_width=args.vector_width,
                    initial_ruleset=args.initial_ruleset,
                    input_file=args.input_file,
                    expression=args.expression,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=EgraphOptimizeOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.run_veclang_expression": ToolSpec(
                name="chehab.run_veclang_expression",
                description="Execute a VecLang expression through CHEHAB codegen and SEAL runtime.",
                args_model=RunVeclangExpressionArgs,
                handler=lambda args, cancel: self.runner.run_veclang_expression(
                    expression=args.expression,
                    vector_width=args.vector_width,
                    initial_ruleset=args.initial_ruleset,
                    input_slot_count=args.input_slot_count,
                    default_input_value=args.default_input_value,
                    input_values=args.input_values,
                    timeout_seconds=args.timeout_seconds,
                    cancel_event=cancel,
                ),
                output_model=RunVeclangExpressionOutput,
                read_only=False,
                destructive=False,
                open_world=True,
            ),
            "chehab.project_details": ToolSpec(
                name="chehab.project_details",
                description="Read workspace/compiler project details and build readiness summary.",
                args_model=ProjectDetailsArgs,
                handler=lambda _args, _cancel: self.runner.project_details(),
                output_model=ProjectDetailsOutput,
                read_only=True,
                destructive=False,
                open_world=False,
            ),
            "chehab.collect_diagnostics": ToolSpec(
                name="chehab.collect_diagnostics",
                description="Collect read-only diagnostics for project layout and benchmark build readiness.",
                args_model=CollectDiagnosticsArgs,
                handler=lambda args, _cancel: self.runner.collect_diagnostics(args.benchmark),
                output_model=DiagnosticsOutput,
                read_only=True,
                destructive=False,
                open_world=False,
            ),
            "chehab.symbol_lookup": ToolSpec(
                name="chehab.symbol_lookup",
                description="Search source files for a symbol and return exact match locations.",
                args_model=SymbolLookupArgs,
                handler=lambda args, _cancel: self.runner.symbol_lookup(args.symbol, args.limit),
                output_model=SymbolLookupOutput,
                read_only=True,
                destructive=False,
                open_world=False,
            ),
            "chehab.job_status": ToolSpec(
                name="chehab.job_status",
                description="Get status for a background tool call.",
                args_model=JobStatusArgs,
                handler=lambda args, _cancel: self._job_status(args.job_id),
                output_model=JobRecordOutput,
                read_only=True,
                destructive=False,
                open_world=False,
            ),
            "chehab.cancel_job": ToolSpec(
                name="chehab.cancel_job",
                description="Request cancellation for a background tool call.",
                args_model=CancelJobArgs,
                handler=lambda args, _cancel: self._cancel_job(args.job_id),
                output_model=CancelJobOutput,
                read_only=False,
                destructive=True,
                open_world=False,
            ),
            "chehab.get_artifact": ToolSpec(
                name="chehab.get_artifact",
                description="Read benchmark artifact (logs, metrics, generated source).",
                args_model=GetArtifactArgs,
                handler=lambda args, _cancel: self._get_artifact(args.benchmark, args.artifact),
                output_model=GetArtifactOutput,
                read_only=True,
                destructive=False,
                open_world=False,
            ),
        }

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

            if method == "notifications/initialized":
                self._initialized = True
                return None

            if method == "initialize":
                result = self._handle_initialize(params)
                if request_id is None:
                    return None
                return make_result(request_id, result)

            if method == "ping":
                if request_id is None:
                    return None
                return make_result(request_id, {})

            if not self._initialized:
                raise JsonRpcError(
                    INVALID_REQUEST,
                    "Server not initialized. Call initialize then notifications/initialized.",
                )

            if method == "tools/list":
                if request_id is None:
                    return None
                return make_result(request_id, {"tools": self._list_tools()})

            if method == "tools/call":
                if request_id is None:
                    return None
                return make_result(request_id, self._handle_tools_call(params))

            if method == "resources/list":
                if request_id is None:
                    return None
                return make_result(request_id, {"resources": self.resources.list_resources()})

            if method == "resources/templates/list":
                if request_id is None:
                    return None
                return make_result(request_id, {"resourceTemplates": self.resources.list_templates()})

            if method == "resources/read":
                if request_id is None:
                    return None
                uri = _require_dict(params).get("uri")
                if not isinstance(uri, str):
                    raise JsonRpcError(INVALID_PARAMS, "resources/read requires string params.uri")
                try:
                    content = self.resources.read_resource(uri)
                except (ValidationError, ValueError) as exc:
                    raise JsonRpcError(RESOURCE_NOT_FOUND, str(exc)) from exc
                return make_result(request_id, {"contents": [content.to_payload()]})

            if method == "prompts/list":
                if request_id is None:
                    return None
                return make_result(request_id, {"prompts": self.prompts.list_prompts()})

            if method == "prompts/get":
                if request_id is None:
                    return None
                param_map = _require_dict(params)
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
                if request_id is None:
                    return None
                return make_result(request_id, self._handle_completion(params))

            raise JsonRpcError(METHOD_NOT_FOUND, f"Method not found: {method}")

        except JsonRpcError as exc:
            request_id = message.get("id") if isinstance(message, dict) else None
            return make_error(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # pylint: disable=broad-except
            request_id = message.get("id") if isinstance(message, dict) else None
            return make_error(request_id, INTERNAL_ERROR, str(exc))

    def _handle_initialize(self, params: Any) -> dict[str, Any]:
        param_map = _require_dict(params)
        _ = param_map.get("protocolVersion")
        return {
            "protocolVersion": self.config.protocol_version,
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
                "CHEHAB MCP server exposes build/compile/run and egraph optimization workflows. "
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
        param_map = _require_dict(params)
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
            raise JsonRpcError(INVALID_PARAMS, "Invalid tool arguments", data=exc.errors()) from exc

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
                return _tool_success(payload)

            payload = spec.handler(parsed, None)
            payload = spec.output_model.model_validate(payload).model_dump()
            return _tool_success(payload)
        except PydanticValidationError as exc:
            payload = {
                "error": "Tool output did not match declared output schema",
                "tool": name,
                "details": exc.errors(),
            }
            payload = ToolErrorOutput.model_validate(payload).model_dump()
            return _tool_error(payload)
        except (ValidationError, ToolExecutionError, ValueError) as exc:
            payload = {
                "error": str(exc),
                "tool": name,
            }
            if isinstance(exc, ToolExecutionError):
                payload.update(exc.payload)
            payload = ToolErrorOutput.model_validate(payload).model_dump()
            return _tool_error(payload)

    def _tool_output_schema(self, spec: ToolSpec) -> dict[str, Any]:
        variants = [spec.output_model.model_json_schema()]
        if spec.supports_background:
            variants.append(BackgroundToolAcceptedOutput.model_json_schema())
        variants.append(ToolErrorOutput.model_json_schema())
        return {"oneOf": variants}

    def _handle_completion(self, params: Any) -> dict[str, Any]:
        param_map = _require_dict(params)
        ref = _require_dict(param_map.get("ref"))
        argument = _require_dict(param_map.get("argument"))

        argument_name = argument.get("name")
        if not isinstance(argument_name, str):
            raise JsonRpcError(INVALID_PARAMS, "completion/complete requires string argument.name")

        argument_value = argument.get("value", "")
        if argument_value is None:
            argument_value = ""
        if not isinstance(argument_value, str):
            raise JsonRpcError(INVALID_PARAMS, "completion/complete requires string argument.value")

        ref_type = ref.get("type")
        if ref_type == "ref/prompt":
            prompt_name = ref.get("name")
            if not isinstance(prompt_name, str):
                raise JsonRpcError(INVALID_PARAMS, "ref/prompt requires string ref.name")
            completion = self._complete_prompt_argument(prompt_name, argument_name, argument_value)
            return {"completion": completion}

        if ref_type == "ref/resource":
            uri = ref.get("uri")
            if not isinstance(uri, str):
                raise JsonRpcError(INVALID_PARAMS, "ref/resource requires string ref.uri")
            completion = self._complete_resource_argument(uri, argument_name, argument_value)
            return {"completion": completion}

        # Non-standard extension for clients that request tool argument completion.
        if ref_type == "ref/tool":
            tool_name = ref.get("name")
            if not isinstance(tool_name, str):
                raise JsonRpcError(INVALID_PARAMS, "ref/tool requires string ref.name")
            completion = self._complete_tool_argument(tool_name, argument_name, argument_value)
            return {"completion": completion}

        raise JsonRpcError(INVALID_PARAMS, f"Unsupported completion ref type: {ref_type!r}")

    def _complete_prompt_argument(self, prompt_name: str, argument_name: str, query: str) -> dict[str, Any]:
        prompt_names = {entry["name"] for entry in self.prompts.list_prompts() if isinstance(entry.get("name"), str)}
        if prompt_name not in prompt_names:
            raise JsonRpcError(INVALID_PARAMS, f"Unknown prompt: {prompt_name}")

        candidates: list[str] = []
        if argument_name == "benchmark":
            candidates = self.runner.list_benchmarks()
        elif prompt_name == "suggest_optimization_config" and argument_name == "optimization_method":
            candidates = ["egraph", "rl"]
        elif prompt_name == "suggest_optimization_config" and argument_name == "slot_count":
            candidates = ["1", "2", "4", "8", "16", "32"]

        return _rank_completion_candidates(candidates, query)

    def _complete_resource_argument(self, uri: str, argument_name: str, query: str) -> dict[str, Any]:
        candidates: list[str] = []
        if uri == "chehab://benchmark/{name}/artifact/{artifact}":
            if argument_name == "name":
                candidates = self.runner.list_benchmarks()
            elif argument_name == "artifact":
                candidates = sorted(ALLOWED_ARTIFACTS)
        elif uri == "chehab://jobs/{job_id}/log" and argument_name == "job_id":
            candidates = [record.job_id for record in self.jobs.list()]

        return _rank_completion_candidates(candidates, query)

    def _complete_tool_argument(self, tool_name: str, argument_name: str, query: str) -> dict[str, Any]:
        if tool_name not in self._tools:
            raise JsonRpcError(INVALID_PARAMS, f"Unknown tool: {tool_name}")

        candidates: list[str] = []
        if argument_name == "benchmark":
            candidates = self.runner.list_benchmarks()
        elif argument_name == "artifact" and tool_name == "chehab.get_artifact":
            candidates = sorted(ALLOWED_ARTIFACTS)
        elif argument_name == "optimization_method" and tool_name == "chehab.compile_benchmark":
            candidates = ["0", "1"]

        return _rank_completion_candidates(candidates, query)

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


def _rank_completion_candidates(candidates: list[str], query: str, limit: int = 100) -> dict[str, Any]:
    unique = sorted({item for item in candidates if item})
    if query:
        lower_query = query.lower()
        starts_with = [item for item in unique if item.lower().startswith(lower_query)]
        contains = [item for item in unique if lower_query in item.lower() and not item.lower().startswith(lower_query)]
        ordered = starts_with + contains
    else:
        ordered = unique

    total = len(ordered)
    values = ordered[:limit]
    return {
        "values": values,
        "total": total,
        "hasMore": total > len(values),
    }


def _tool_success(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, indent=2),
            }
        ],
        "structuredContent": payload,
        "isError": False,
    }


def _tool_error(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, indent=2),
            }
        ],
        "structuredContent": payload,
        "isError": True,
    }


def _require_dict(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise JsonRpcError(INVALID_PARAMS, "params must be an object")
    return value


def read_jsonrpc_message(stream, max_content_length: int | None = None) -> Any | None:
    """Read one Content-Length framed JSON-RPC message from stream."""
    headers: dict[str, str] = {}
    line = b""
    while True:
        line = stream.readline()
        if not line:
            return None
        # Tolerate accidental leading newlines from manual stdio tests/terminals.
        if line in (b"\r\n", b"\n"):
            continue
        break

    while True:
        if b":" not in line:
            raise ValueError("Malformed header line")
        key, raw_value = line.decode("utf-8", errors="replace").split(":", maxsplit=1)
        headers[key.strip().lower()] = raw_value.strip()

        line = stream.readline()
        if not line:
            raise ValueError("Unexpected EOF while reading headers")
        if line in (b"\r\n", b"\n"):
            break

    content_length = headers.get("content-length")
    if content_length is None:
        raise ValueError("Missing Content-Length header")
    try:
        content_length_int = int(content_length)
    except ValueError as exc:
        raise ValueError(f"Invalid Content-Length header: {content_length!r}") from exc
    if content_length_int < 0:
        raise ValueError("Content-Length must be non-negative")
    if max_content_length is not None and content_length_int > max_content_length:
        raise ValueError(f"Content-Length {content_length_int} exceeds max {max_content_length}")

    body = stream.read(content_length_int)
    if not body:
        return None
    return json.loads(body.decode("utf-8"))


def write_jsonrpc_message(stream, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    stream.write(header)
    stream.write(body)
    stream.flush()


def run_stdio_server(config: ServerConfig, stdin=None, stdout=None) -> None:
    server = ChehabMCPServer(config)
    stdin_stream = stdin if stdin is not None else sys.stdin.buffer
    stdout_stream = stdout if stdout is not None else sys.stdout.buffer

    try:
        while True:
            try:
                message = read_jsonrpc_message(stdin_stream, max_content_length=config.max_content_length)
            except (ValueError, json.JSONDecodeError) as exc:
                write_jsonrpc_message(
                    stdout_stream,
                    make_error(None, PARSE_ERROR, "Parse error", {"details": str(exc)}),
                )
                continue
            if message is None:
                break
            responses = server.handle_jsonrpc_message(message)
            for response in responses:
                write_jsonrpc_message(stdout_stream, response)
    finally:
        server.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CHEHAB MCP server")
    parser.add_argument("--workspace-root", default=".", help="Workspace root path")
    parser.add_argument("--build-dir", default="build", help="Build directory path (relative to workspace)")
    parser.add_argument("--egraphs-dir", default="egraphs", help="Egraphs directory path (relative to workspace)")
    parser.add_argument("--default-timeout", type=float, default=1800.0, help="Default command timeout seconds")
    parser.add_argument("--max-output-bytes", type=int, default=2_000_000, help="Max bytes captured per stream")
    parser.add_argument(
        "--max-content-length",
        type=int,
        default=DEFAULT_MAX_CONTENT_LENGTH,
        help="Max accepted JSON-RPC Content-Length bytes",
    )
    parser.add_argument("--max-workers", type=int, default=4, help="Background worker pool size")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    workspace_root = Path(args.workspace_root).resolve()
    build_dir = Path(args.build_dir)
    if not build_dir.is_absolute():
        build_dir = workspace_root / build_dir

    egraphs_dir = Path(args.egraphs_dir)
    if not egraphs_dir.is_absolute():
        egraphs_dir = workspace_root / egraphs_dir

    config = ServerConfig.create(
        workspace_root=workspace_root,
        build_dir=build_dir,
        egraphs_dir=egraphs_dir,
        default_timeout_seconds=args.default_timeout,
        max_output_bytes=args.max_output_bytes,
        max_content_length=args.max_content_length,
        max_workers=args.max_workers,
    )
    run_stdio_server(config)


if __name__ == "__main__":
    main()
