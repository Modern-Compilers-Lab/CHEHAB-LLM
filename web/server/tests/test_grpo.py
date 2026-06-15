"""GRPO endpoints: cached theater data (always available) and the live-backend
proxy (graceful degradation when the HPC tunnel is down)."""
from __future__ import annotations

import pytest


# --------------------------- cached / theater ------------------------------ #
def test_grpo_cached_variants(client):
    """GET /api/grpo/cached/variants lists the cached GRPO model variants."""
    r = client.get("/api/grpo/cached/variants")
    assert r.status_code == 200
    variants = r.json()
    assert isinstance(variants, list) and variants
    assert {"version", "kind", "available"} <= set(variants[0])


def test_grpo_cached_benchmarks(client):
    """GET /api/grpo/cached/benchmarks returns the cached benchmark name list."""
    r = client.get("/api/grpo/cached/benchmarks")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body.get("benchmarks"), list) and body["benchmarks"]


def test_grpo_cached_single_benchmark(client):
    """GET /api/grpo/cached/{benchmark} returns the initial expression + trace."""
    bm = client.get("/api/grpo/cached/benchmarks").json()["benchmarks"][0]
    r = client.get(f"/api/grpo/cached/{bm}")
    assert r.status_code == 200
    body = r.json()
    assert body.get("name") == bm
    assert "initial_expr" in body


def test_grpo_he_metrics(client):
    """GET /api/grpo/he_metrics/{benchmark} returns HE execution metrics or
    an availability flag (never an error)."""
    bm = client.get("/api/grpo/cached/benchmarks").json()["benchmarks"][0]
    r = client.get(f"/api/grpo/he_metrics/{bm}")
    assert r.status_code == 200
    assert "available" in r.json()


# --------------------------- live-backend proxy ---------------------------- #
def test_grpo_status_degrades_gracefully(client):
    """GET /api/grpo/status always answers 200 and reports reachability,
    whether or not the HPC GRPO backend is tunnelled in."""
    r = client.get("/api/grpo/status")
    assert r.status_code == 200
    body = r.json()
    assert "reachable" in body and "backend_url" in body


def test_grpo_variants_proxy_no_crash(client):
    """GET /api/grpo/variants returns loaded models (live) or an error field
    (backend down) but never a 5xx crash."""
    r = client.get("/api/grpo/variants")
    assert r.status_code == 200
    body = r.json()
    assert "loaded" in body


def test_grpo_models_reflects_backend_state(client):
    """GET /api/grpo/models returns model entries when the backend is up, or a
    clean error payload / 5xx detail when it is unreachable."""
    r = client.get("/api/grpo/models")
    # Up -> 200 with a list/dict; down -> handled error (200 w/ detail or 5xx).
    assert r.status_code in (200, 502, 503)
