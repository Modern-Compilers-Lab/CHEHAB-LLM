"""Agent (Solution 1) contract: provider listing, stream status, and request
validation on the POST endpoints (without invoking a live model)."""
from __future__ import annotations

import pytest


def test_stream_providers_listing(client):
    """GET /api/agent/stream/providers lists coding-agent providers + models."""
    r = client.get("/api/agent/stream/providers")
    assert r.status_code == 200
    providers = r.json().get("providers")
    assert isinstance(providers, list) and providers
    p = providers[0]
    assert "name" in p and "models" in p


def test_stream_status(client):
    """GET /api/agent/stream/status answers with the live-stream status."""
    r = client.get("/api/agent/stream/status")
    assert r.status_code == 200
    assert isinstance(r.json(), dict)


def test_classify_requires_body(client):
    """POST /api/agent/classify rejects an empty body with 422."""
    r = client.post("/api/agent/classify", json={})
    assert r.status_code == 422


def test_verify_veclang_requires_body(client):
    """POST /api/agent/verify-veclang rejects an empty body with 422."""
    r = client.post("/api/agent/verify-veclang", json={})
    assert r.status_code == 422


def test_verify_veclang_accepts_valid_expression(client):
    """POST /api/agent/verify-veclang parses a valid expression and reports its
    head and arity (local parse, no LLM)."""
    r = client.post("/api/agent/verify-veclang", json={"expression": "(+ a b)"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["head"] == "+"
    assert body["arity"] == 2


def test_verify_veclang_rejects_malformed_expression(client):
    """A syntactically broken expression parses to ok=False with an error."""
    r = client.post("/api/agent/verify-veclang", json={"expression": "(+ a b"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["error"]
