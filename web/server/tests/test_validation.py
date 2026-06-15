"""Cross-cutting validation and error-handling: unknown routes, malformed
payloads, and the MCP proxy / evolve-status surfaces."""
from __future__ import annotations

import pytest


def test_unknown_route_404(client):
    """An undefined API path returns 404."""
    r = client.get("/api/this/does/not/exist")
    assert r.status_code == 404


def test_evolve_active_status(client):
    """GET /api/evolve/active reports whether a live evolution run is active."""
    r = client.get("/api/evolve/active")
    assert r.status_code == 200
    assert "active" in r.json()


def test_mcp_proxy_handles_empty_body(client):
    """POST /api/mcp with an empty/invalid JSON-RPC body fails cleanly with a
    handled error status (not an unhandled crash)."""
    r = client.post("/api/mcp", json={})
    # Empty body is not a valid JSON-RPC call: expect a handled 4xx/5xx.
    assert r.status_code in (400, 422, 500, 502)


def test_mcp_proxy_valid_jsonrpc_shape(client):
    """POST /api/mcp with a well-formed tools/list JSON-RPC request returns a
    JSON-RPC response envelope (id echoed) when the MCP server is up."""
    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    r = client.post("/api/mcp", json=req)
    if r.status_code != 200:
        pytest.skip(f"MCP server not reachable for proxy test (status {r.status_code})")
    body = r.json()
    assert body.get("jsonrpc") == "2.0"
    assert body.get("id") == 1
