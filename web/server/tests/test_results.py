"""Cached per-solution results: listing, single fetch, and 404 handling."""
from __future__ import annotations

import pytest


def _first_benchmark(client, solution: str):
    r = client.get(f"/api/results/{solution}")
    if r.status_code != 200:
        return None
    items = r.json()
    if not items:
        return None
    return items[0].get("benchmark_name") or items[0].get("name")


def test_results_listing_for_agentic(client):
    """GET /api/results/3-agentic returns a list of cached result records."""
    r = client.get("/api/results/3-agentic")
    assert r.status_code == 200
    items = r.json()
    assert isinstance(items, list) and items
    assert "benchmark_name" in items[0]


def test_results_single_benchmark(client):
    """GET /api/results/{solution}/{benchmark} returns one record."""
    bench = _first_benchmark(client, "3-agentic")
    if not bench:
        pytest.skip("no cached agentic results available")
    r = client.get(f"/api/results/3-agentic/{bench}")
    assert r.status_code == 200
    assert (r.json().get("benchmark_name") == bench)


def test_results_unknown_solution_404(client):
    """GET /api/results/<bad-solution> is rejected with 404."""
    r = client.get("/api/results/not-a-solution")
    assert r.status_code == 404


def test_results_unknown_benchmark_404(client):
    """GET /api/results/3-agentic/<bad-benchmark> is rejected with 404."""
    r = client.get("/api/results/3-agentic/zzz_does_not_exist")
    assert r.status_code == 404
