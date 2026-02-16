from __future__ import annotations

from pathlib import Path

import pytest

from config import ServerConfig
from server_impl.http import create_app


def test_http_mcp_initialize_accepts_jsonrpc(fake_workspace: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    app = create_app(ServerConfig.create(workspace_root=fake_workspace))
    request_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-11-25"},
    }

    with TestClient(app) as client:
        response = client.post("/mcp", json=request_payload)

    assert response.status_code == 200
    payload = response.json()
    assert payload["result"]["serverInfo"]["name"] == "chehab-mcp"
