from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from config import ServerConfig
from jsonrpc import PARSE_ERROR
from server_impl import (
    read_jsonrpc_message,
    read_jsonrpc_message_auto,
    run_stdio_server,
    write_jsonrpc_message,
    write_jsonrpc_message_ndjson,
)
from server_impl.stdio import FRAMING_CONTENT_LENGTH, FRAMING_NDJSON


def test_stdio_frame_roundtrip() -> None:
    payload = {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}

    output = io.BytesIO()
    write_jsonrpc_message(output, payload)
    output.seek(0)

    decoded = read_jsonrpc_message(output)
    assert decoded == payload


def test_stdio_frame_roundtrip_with_leading_blank_lines() -> None:
    payload = {"jsonrpc": "2.0", "id": 2, "result": {"ok": True}}

    framed = io.BytesIO()
    write_jsonrpc_message(framed, payload)
    framed_value = framed.getvalue()

    output = io.BytesIO(b"\n\r\n" + framed_value)
    decoded = read_jsonrpc_message(output)
    assert decoded == payload


def test_run_stdio_server_recovers_from_parse_error(fake_workspace: Path) -> None:
    config = ServerConfig.create(workspace_root=fake_workspace)

    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0.1"},
        },
    }

    framed_init = io.BytesIO()
    write_jsonrpc_message(framed_init, init_req)

    # First frame has valid Content-Length but invalid JSON body.
    stdin_stream = io.BytesIO(b"Content-Length: 4\r\n\r\nnope" + framed_init.getvalue())
    stdout_stream = io.BytesIO()
    run_stdio_server(config, stdin=stdin_stream, stdout=stdout_stream)

    stdout_stream.seek(0)
    parse_error_msg = read_jsonrpc_message(stdout_stream)
    init_response_msg = read_jsonrpc_message(stdout_stream)

    assert parse_error_msg["error"]["code"] == PARSE_ERROR
    assert parse_error_msg["id"] is None
    assert init_response_msg["result"]["serverInfo"]["name"] == "chehab-mcp"


def test_read_jsonrpc_message_rejects_oversized_content_length() -> None:
    stream = io.BytesIO(b"Content-Length: 5\r\n\r\nabcde")
    with pytest.raises(ValueError, match="exceeds max"):
        read_jsonrpc_message(stream, max_content_length=4)


def test_auto_framing_detects_ndjson() -> None:
    payload = {"jsonrpc": "2.0", "id": 42, "result": {"ok": True}}
    stream = io.BytesIO(json.dumps(payload).encode("utf-8") + b"\n")
    message, framing = read_jsonrpc_message_auto(stream)
    assert message == payload
    assert framing == FRAMING_NDJSON


def test_auto_framing_detects_content_length() -> None:
    payload = {"jsonrpc": "2.0", "id": 7, "result": {"ok": True}}
    framed = io.BytesIO()
    write_jsonrpc_message(framed, payload)
    framed.seek(0)
    message, framing = read_jsonrpc_message_auto(framed)
    assert message == payload
    assert framing == FRAMING_CONTENT_LENGTH


def test_ndjson_writer_roundtrip() -> None:
    payload = {"jsonrpc": "2.0", "id": 9, "result": {"x": 1}}
    stream = io.BytesIO()
    write_jsonrpc_message_ndjson(stream, payload)
    stream.seek(0)
    message, framing = read_jsonrpc_message_auto(stream)
    assert message == payload
    assert framing == FRAMING_NDJSON


def test_run_stdio_server_responds_in_ndjson_when_client_uses_ndjson(fake_workspace: Path) -> None:
    config = ServerConfig.create(workspace_root=fake_workspace)

    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0.1"},
        },
    }

    stdin_stream = io.BytesIO(json.dumps(init_req).encode("utf-8") + b"\n")
    stdout_stream = io.BytesIO()
    run_stdio_server(config, stdin=stdin_stream, stdout=stdout_stream)

    stdout_stream.seek(0)
    msg, framing = read_jsonrpc_message_auto(stdout_stream)
    assert framing == FRAMING_NDJSON
    assert msg["result"]["serverInfo"]["name"] == "chehab-mcp"
