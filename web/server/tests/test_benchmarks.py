"""The /api/benchmarks catalogue and the agentic-variant listing."""
from __future__ import annotations

import pytest


def test_benchmarks_grouped_by_solution(client):
    """GET /api/benchmarks groups benchmarks under solution keys."""
    r = client.get("/api/benchmarks")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, dict) and body, "expected non-empty solution map"
    # At least one known solution group present.
    assert any(k in body for k in ("3-agentic", "4-evolve", "2-grpo", "1-mcp"))


def test_benchmark_entries_have_name_and_expression(client):
    """Each benchmark entry carries at least a name and an expression."""
    r = client.get("/api/benchmarks")
    groups = r.json()
    sample = next((v for v in groups.values() if v), None)
    assert sample, "no benchmark entries found in any group"
    entry = sample[0]
    assert "name" in entry
    assert "expression" in entry


def test_agentic_variants_listing(client):
    """GET /api/agentic/variants lists model/exec variants with trace counts."""
    r = client.get("/api/agentic/variants")
    assert r.status_code == 200
    variants = r.json().get("variants")
    assert isinstance(variants, list) and variants
    v = variants[0]
    for key in ("id", "label", "model_id", "exec_mode", "benchmark_count"):
        assert key in v, f"variant missing {key}"


def test_agent_list_benchmarks(client):
    """GET /api/agent/list-benchmarks returns the base benchmark name list."""
    r = client.get("/api/agent/list-benchmarks")
    assert r.status_code == 200
    names = r.json().get("benchmarks")
    assert isinstance(names, list) and "box_blur" in names
