"""Health and service-status endpoints."""
from __future__ import annotations


def test_health_ok(client):
    """GET /api/health returns status ok."""
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_openapi_served(client):
    """GET /openapi.json exposes the API schema with many routes."""
    r = client.get("/openapi.json")
    assert r.status_code == 200
    body = r.json()
    assert body.get("openapi", "").startswith("3.")
    assert len(body.get("paths", {})) >= 40


def test_agent_status_shape(client):
    """GET /api/agent/status reports tooling/key availability flags."""
    r = client.get("/api/agent/status")
    assert r.status_code == 200
    body = r.json()
    for key in ("workspace_root", "agent_installed", "pydantic_ai_available",
                "z3_available", "benchmark_count", "default_model"):
        assert key in body, f"missing {key}"
    assert isinstance(body["benchmark_count"], int)
