from __future__ import annotations

from pathlib import Path

from config import ServerConfig
from jsonrpc import INVALID_REQUEST, RESOURCE_NOT_FOUND
from server_impl import ChehabMCPServer


def _server(root: Path) -> ChehabMCPServer:
    config = ServerConfig.create(workspace_root=root)
    return ChehabMCPServer(config)


def _request(request_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        payload["params"] = params
    return payload


def _ok_command_result(cwd: Path) -> dict:
    return {
        "command": ["echo", "ok"],
        "cwd": str(cwd),
        "exit_code": 0,
        "stdout": "",
        "stderr": "",
        "duration_seconds": 0.01,
        "timed_out": False,
        "cancelled": False,
    }


def _initialize_session(server: ChehabMCPServer) -> None:
    response = server.handle_jsonrpc_message(_request(900, "initialize", {"protocolVersion": "2025-11-25"}))[0]
    assert response["result"]["serverInfo"]["name"] == "chehab-mcp"
    server.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})


def test_initialize(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    response = server.handle_jsonrpc_message(_request(1, "initialize", {"protocolVersion": "2025-11-25"}))[0]

    assert response["result"]["serverInfo"]["name"] == "chehab-mcp"
    assert "tools" in response["result"]["capabilities"]
    assert "completions" in response["result"]["capabilities"]

    server.close()


def test_empty_batch_returns_invalid_request(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    response = server.handle_jsonrpc_message([])[0]

    assert response["id"] is None
    assert response["error"]["code"] == INVALID_REQUEST

    server.close()


def test_requires_initialized_notification_before_calls(fake_workspace: Path) -> None:
    server = _server(fake_workspace)

    pre_init = server.handle_jsonrpc_message(_request(20, "tools/list"))[0]
    assert pre_init["error"]["code"] == INVALID_REQUEST

    init = server.handle_jsonrpc_message(_request(21, "initialize", {"protocolVersion": "2025-11-25"}))[0]
    assert init["result"]["serverInfo"]["name"] == "chehab-mcp"

    before_notification = server.handle_jsonrpc_message(_request(22, "tools/list"))[0]
    assert before_notification["error"]["code"] == INVALID_REQUEST

    server.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
    post_notification = server.handle_jsonrpc_message(_request(23, "tools/list"))[0]
    assert "result" in post_notification
    assert len(post_notification["result"]["tools"]) > 0

    server.close()


def test_ping_allowed_before_initialized_notification(fake_workspace: Path) -> None:
    server = _server(fake_workspace)

    pre_initialize_ping = server.handle_jsonrpc_message(_request(24, "ping"))[0]
    assert pre_initialize_ping["result"] == {}

    _ = server.handle_jsonrpc_message(_request(25, "initialize", {"protocolVersion": "2025-11-25"}))[0]
    pre_notification_ping = server.handle_jsonrpc_message(_request(26, "ping"))[0]
    assert pre_notification_ping["result"] == {}

    server.close()


def test_initialized_before_initialize_is_rejected(fake_workspace: Path) -> None:
    server = _server(fake_workspace)

    response = server.handle_jsonrpc_message(
        {"jsonrpc": "2.0", "id": 40, "method": "notifications/initialized", "params": {}}
    )[0]
    assert response["error"]["code"] == INVALID_REQUEST

    server.close()


def test_unsupported_protocol_version_is_rejected(fake_workspace: Path) -> None:
    server = _server(fake_workspace)

    response = server.handle_jsonrpc_message(
        _request(41, "initialize", {"protocolVersion": "1999-01-01"})
    )[0]
    assert "error" in response
    assert "Unsupported protocol version" in response["error"]["message"]

    server.close()


def test_tools_list_and_call(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    list_response = server.handle_jsonrpc_message(_request(1, "tools/list"))[0]
    names = [tool["name"] for tool in list_response["result"]["tools"]]
    assert "chehab.list_benchmarks" in names
    assert "chehab.rl_optimize" in names
    assert "chehab.run_veclang_expression" in names
    assert "chehab.run_veclang_expression_repeated" in names

    call_response = server.handle_jsonrpc_message(
        _request(2, "tools/call", {"name": "chehab.list_benchmarks", "arguments": {}})
    )[0]
    structured = call_response["result"]["structuredContent"]
    assert structured["benchmarks"] == ["box_blur"]

    server.close()


def test_tools_list_has_output_schema_and_open_world_hint(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    list_response = server.handle_jsonrpc_message(_request(28, "tools/list"))[0]
    tool_map = {tool["name"]: tool for tool in list_response["result"]["tools"]}

    assert "outputSchema" in tool_map["chehab.list_benchmarks"]
    assert "oneOf" in tool_map["chehab.list_benchmarks"]["outputSchema"]
    assert tool_map["chehab.list_benchmarks"]["annotations"]["openWorldHint"] is False
    assert tool_map["chehab.build"]["annotations"]["openWorldHint"] is True

    server.close()


def test_completion_for_prompt_and_resource_arguments(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    prompt_completion = server.handle_jsonrpc_message(
        _request(
            29,
            "completion/complete",
            {
                "ref": {"type": "ref/prompt", "name": "analyze_compile_failure"},
                "argument": {"name": "benchmark", "value": "box"},
            },
        )
    )[0]
    assert "box_blur" in prompt_completion["result"]["completion"]["values"]

    resource_completion = server.handle_jsonrpc_message(
        _request(
            30,
            "completion/complete",
            {
                "ref": {"type": "ref/resource", "uri": "chehab://benchmark/{name}/artifact/{artifact}"},
                "argument": {"name": "artifact", "value": "he-run"},
            },
        )
    )[0]
    values = resource_completion["result"]["completion"]["values"]
    assert "he-run-log" in values
    assert "he-run-metrics" in values

    server.close()


def test_introspection_tools(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    project_details = server.handle_jsonrpc_message(
        _request(31, "tools/call", {"name": "chehab.project_details", "arguments": {}})
    )[0]
    project_content = project_details["result"]["structuredContent"]
    assert project_content["benchmark_count"] == 1
    assert project_content["benchmarks"] == ["box_blur"]

    diagnostics = server.handle_jsonrpc_message(
        _request(
            32,
            "tools/call",
            {"name": "chehab.collect_diagnostics", "arguments": {"benchmark": "box_blur"}},
        )
    )[0]
    diagnostic_codes = [entry["code"] for entry in diagnostics["result"]["structuredContent"]["diagnostics"]]
    assert "no_compile_run_recorded" in diagnostic_codes

    symbol_lookup = server.handle_jsonrpc_message(
        _request(
            33,
            "tools/call",
            {"name": "chehab.symbol_lookup", "arguments": {"symbol": "add_executable", "limit": 10}},
        )
    )[0]
    assert symbol_lookup["result"]["structuredContent"]["matches"]

    server.close()


def test_compile_tool_and_resource(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    compile_response = server.handle_jsonrpc_message(
        _request(
            10,
            "tools/call",
            {
                "name": "chehab.compile_benchmark",
                "arguments": {
                    "benchmark": "box_blur",
                    "slot_count": 4,
                    "optimization_method": 0,
                    "background": False,
                },
            },
        )
    )[0]

    assert compile_response["result"]["isError"] is False
    assert compile_response["result"]["structuredContent"]["metrics"]["depth"] == 8

    resource_response = server.handle_jsonrpc_message(
        _request(11, "resources/read", {"uri": "chehab://benchmark/box_blur/artifact/compile-metrics"})
    )[0]
    text = resource_response["result"]["contents"][0]["text"]
    assert '"depth": 8' in text

    server.close()


def test_missing_resource_returns_resource_not_found(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    response = server.handle_jsonrpc_message(
        _request(27, "resources/read", {"uri": "chehab://benchmark/does_not_exist/artifact/compile-log"})
    )[0]
    assert response["error"]["code"] == RESOURCE_NOT_FOUND

    server.close()


def test_run_veclang_expression_tool(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    observed: dict[str, int] = {}

    def fake_run(**kwargs):
        observed["vector_width"] = kwargs["vector_width"]
        observed["initial_ruleset"] = kwargs["initial_ruleset"]
        return {
            "mode": "veclang_seal_execution",
            "run_id": "abc123",
            "run_root": str(fake_workspace / "build" / "veclang_runs" / "abc123"),
            "bench_dir": str(fake_workspace / "build" / "veclang_runs" / "abc123" / "bench"),
            "vectorized_expression": "(VecAdd (Vec x1 x3) (Vec x2 x4))",
            "egraph_result": _ok_command_result(fake_workspace),
            "egraph_metadata": {
                "slot_count": 4,
                "vector_size": 4,
                "stop_reached": 1,
                "egraph_iteration": 2,
            },
            "inputs": ["x1", "x2", "x3", "x4"],
            "codegen_result": _ok_command_result(fake_workspace),
            "he_build_results": [_ok_command_result(fake_workspace), _ok_command_result(fake_workspace)],
            "he_run_result": _ok_command_result(fake_workspace),
            "he_metrics": {"execution_time_ms": 12.5, "remaining_noise_budget": 33},
        }

    server.runner.run_veclang_expression = fake_run  # type: ignore[method-assign]

    response = server.handle_jsonrpc_message(
        _request(
            12,
            "tools/call",
            {
                "name": "chehab.run_veclang_expression",
                "arguments": {
                    "expression": "(Vec (+ x1 x2) (+ x3 x4))",
                    "vector_width": 4,
                    "initial_ruleset": 2,
                    "input_slot_count": 1,
                    "default_input_value": 2,
                    "background": False,
                },
            },
        )
    )[0]

    assert response["result"]["isError"] is False
    structured = response["result"]["structuredContent"]
    assert structured["mode"] == "veclang_seal_execution"
    assert structured["he_metrics"]["remaining_noise_budget"] == 33
    assert observed["vector_width"] == 4
    assert observed["initial_ruleset"] == 2

    server.close()


def test_rl_optimize_tool(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    observed: dict[str, str] = {}

    def fake_run(**kwargs):
        observed["tokenizer_type"] = kwargs["tokenizer_type"]
        return {
            "input": str(fake_workspace / "input.expr"),
            "output": str(fake_workspace / ".mcp_tmp" / "rl_vectorized.txt"),
            "tokenizer_type": kwargs["tokenizer_type"],
            "optimized_expression": "(VecAdd (Vec x1 x3) (Vec x2 x4))",
            "vector_sizes": [4, 4],
            "result": _ok_command_result(fake_workspace),
        }

    server.runner.rl_optimize = fake_run  # type: ignore[method-assign]

    response = server.handle_jsonrpc_message(
        _request(
            34,
            "tools/call",
            {
                "name": "chehab.rl_optimize",
                "arguments": {
                    "expression": "(Vec (+ x1 x2) (+ x3 x4))",
                    "tokenizer_type": "dynamic",
                    "background": False,
                },
            },
        )
    )[0]

    assert response["result"]["isError"] is False
    structured = response["result"]["structuredContent"]
    assert structured["optimized_expression"] == "(VecAdd (Vec x1 x3) (Vec x2 x4))"
    assert structured["vector_sizes"] == [4, 4]
    assert observed["tokenizer_type"] == "dynamic"

    server.close()


def test_run_veclang_expression_repeated_tool(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    observed: dict[str, int] = {}

    def fake_run(**kwargs):
        observed["execution_runs"] = kwargs["execution_runs"]
        return {
            "mode": "veclang_seal_execution_repeated",
            "run_id": "rep123",
            "run_root": str(fake_workspace / "build" / "veclang_runs" / "rep123"),
            "bench_dir": str(fake_workspace / "build" / "veclang_runs" / "rep123" / "bench"),
            "vectorized_expression": "(VecAdd (Vec x1 x3) (Vec x2 x4))",
            "egraph_result": _ok_command_result(fake_workspace),
            "egraph_metadata": {
                "slot_count": 4,
                "vector_size": 4,
                "stop_reached": 1,
                "egraph_iteration": 2,
            },
            "inputs": ["x1", "x2", "x3", "x4"],
            "codegen_result": _ok_command_result(fake_workspace),
            "he_build_results": [_ok_command_result(fake_workspace), _ok_command_result(fake_workspace)],
            "execution_runs": kwargs["execution_runs"],
            "he_run_results": [_ok_command_result(fake_workspace), _ok_command_result(fake_workspace)],
            "he_metrics_runs": [
                {"execution_time_ms": 10.0, "remaining_noise_budget": 33},
                {"execution_time_ms": 12.0, "remaining_noise_budget": 31},
            ],
            "he_metrics_mean": {"execution_time_ms": 11.0, "remaining_noise_budget": 32.0},
        }

    server.runner.run_veclang_expression_repeated = fake_run  # type: ignore[method-assign]

    response = server.handle_jsonrpc_message(
        _request(
            35,
            "tools/call",
            {
                "name": "chehab.run_veclang_expression_repeated",
                "arguments": {
                    "expression": "(Vec (+ x1 x2) (+ x3 x4))",
                    "vector_width": 4,
                    "initial_ruleset": 2,
                    "input_slot_count": 1,
                    "default_input_value": 2,
                    "execution_runs": 2,
                    "background": False,
                },
            },
        )
    )[0]

    assert response["result"]["isError"] is False
    structured = response["result"]["structuredContent"]
    assert structured["mode"] == "veclang_seal_execution_repeated"
    assert structured["he_metrics_mean"]["execution_time_ms"] == 11.0
    assert observed["execution_runs"] == 2

    server.close()


def test_tool_timeout_uses_server_default(fake_workspace: Path) -> None:
    config = ServerConfig.create(workspace_root=fake_workspace, default_timeout_seconds=77.5)
    server = ChehabMCPServer(config)
    _initialize_session(server)

    observed: dict[str, float] = {}

    def fake_build(**kwargs):
        observed["timeout_seconds"] = kwargs["timeout_seconds"]
        return {
            "build_dir": str(fake_workspace / "build"),
            "target": kwargs.get("target"),
            "result": _ok_command_result(fake_workspace),
        }

    server.runner.build = fake_build  # type: ignore[method-assign]

    response = server.handle_jsonrpc_message(
        _request(
            13,
            "tools/call",
            {
                "name": "chehab.build",
                "arguments": {},
            },
        )
    )[0]

    assert response["result"]["isError"] is False
    assert observed["timeout_seconds"] == 77.5

    server.close()


def test_tool_timeout_explicit_value_overrides_default(fake_workspace: Path) -> None:
    config = ServerConfig.create(workspace_root=fake_workspace, default_timeout_seconds=77.5)
    server = ChehabMCPServer(config)
    _initialize_session(server)

    observed: dict[str, float] = {}

    def fake_build(**kwargs):
        observed["timeout_seconds"] = kwargs["timeout_seconds"]
        return {
            "build_dir": str(fake_workspace / "build"),
            "target": kwargs.get("target"),
            "result": _ok_command_result(fake_workspace),
        }

    server.runner.build = fake_build  # type: ignore[method-assign]

    response = server.handle_jsonrpc_message(
        _request(
            14,
            "tools/call",
            {
                "name": "chehab.build",
                "arguments": {"timeout_seconds": 12.0},
            },
        )
    )[0]

    assert response["result"]["isError"] is False
    assert observed["timeout_seconds"] == 12.0

    server.close()
