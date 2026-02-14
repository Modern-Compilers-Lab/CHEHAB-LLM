from __future__ import annotations

from pathlib import Path

from config import ServerConfig
from jsonrpc import INVALID_REQUEST
from server import ChehabMCPServer


def _server(root: Path) -> ChehabMCPServer:
    config = ServerConfig.create(workspace_root=root)
    return ChehabMCPServer(config)


def _request(request_id: int, method: str, params: dict | None = None) -> dict:
    payload = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        payload["params"] = params
    return payload


def _initialize_session(server: ChehabMCPServer) -> None:
    response = server.handle_jsonrpc_message(_request(900, "initialize", {"protocolVersion": "2025-11-25"}))[0]
    assert response["result"]["serverInfo"]["name"] == "chehab-mcp"
    server.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})


def test_initialize(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    response = server.handle_jsonrpc_message(_request(1, "initialize", {"protocolVersion": "2025-11-25"}))[0]

    assert response["result"]["serverInfo"]["name"] == "chehab-mcp"
    assert "tools" in response["result"]["capabilities"]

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


def test_tools_list_and_call(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    list_response = server.handle_jsonrpc_message(_request(1, "tools/list"))[0]
    names = [tool["name"] for tool in list_response["result"]["tools"]]
    assert "chehab.list_benchmarks" in names
    assert "chehab.run_veclang_expression" in names

    call_response = server.handle_jsonrpc_message(
        _request(2, "tools/call", {"name": "chehab.list_benchmarks", "arguments": {}})
    )[0]
    structured = call_response["result"]["structuredContent"]
    assert structured["benchmarks"] == ["box_blur"]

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


def test_run_veclang_expression_tool(fake_workspace: Path) -> None:
    server = _server(fake_workspace)
    _initialize_session(server)

    def fake_run(**kwargs):
        return {
            "mode": "veclang_seal_execution",
            "vectorized_expression": "(VecAdd (Vec x1 x3) (Vec x2 x4))",
            "egraph_metadata": {"slot_count": 2, "vector_size": 2, "stop_reached": 1, "egraph_iteration": 6},
            "he_metrics": {"execution_time_ms": 12.5, "remaining_noise_budget": 33},
            "kwargs_echo": kwargs,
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
    assert structured["kwargs_echo"]["vector_width"] == 4

    server.close()


def test_tool_timeout_uses_server_default(fake_workspace: Path) -> None:
    config = ServerConfig.create(workspace_root=fake_workspace, default_timeout_seconds=77.5)
    server = ChehabMCPServer(config)
    _initialize_session(server)

    def fake_build(**kwargs):
        return {"timeout_seconds": kwargs["timeout_seconds"]}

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
    assert response["result"]["structuredContent"]["timeout_seconds"] == 77.5

    server.close()


def test_tool_timeout_explicit_value_overrides_default(fake_workspace: Path) -> None:
    config = ServerConfig.create(workspace_root=fake_workspace, default_timeout_seconds=77.5)
    server = ChehabMCPServer(config)
    _initialize_session(server)

    def fake_build(**kwargs):
        return {"timeout_seconds": kwargs["timeout_seconds"]}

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
    assert response["result"]["structuredContent"]["timeout_seconds"] == 12.0

    server.close()
