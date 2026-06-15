"""Theater-mode replay: SSE streams for Solution 3, and the Solution 4
evolution metadata / summary / checkpoint endpoints."""
from __future__ import annotations

import pytest

from ._sse import read_sse


# ------------------------------ Solution 3 SSE ----------------------------- #
def test_agentic_replay_sse_stream(client):
    """GET /api/replay/3-agentic/{benchmark} streams well-formed SSE trace
    frames, each with an index/total and a tool entry."""
    bm = "box_blur_16"
    events = read_sse(client, f"/api/replay/3-agentic/{bm}?speed=200",
                      max_events=3, max_seconds=20)
    assert events, "no SSE frames received"
    first = events[0]
    assert first.get("event") in ("trace", "start", "meta", "done")
    # At least one frame should carry a structured trace payload.
    payloads = [e["data"] for e in events if isinstance(e.get("data"), dict)]
    assert payloads, "no JSON SSE payloads decoded"
    assert any("index" in p or "total" in p or "tool" in str(p) for p in payloads)


# ------------------------------ Solution 4 meta ---------------------------- #
def test_evolve_configs_v2(client):
    """GET /api/replay/4-evolve/configs?version=v2 lists configs w/ counts."""
    r = client.get("/api/replay/4-evolve/configs?version=v2")
    assert r.status_code == 200
    body = r.json()
    assert body.get("version") == "v2"
    assert isinstance(body.get("configs"), list) and body["configs"]
    assert {"label", "benchmark_count"} <= set(body["configs"][0])


def test_evolve_benchmarks_v2(client):
    """GET /api/replay/4-evolve/benchmarks?version=v2 lists cached benchmarks."""
    r = client.get("/api/replay/4-evolve/benchmarks?version=v2")
    assert r.status_code == 200
    assert isinstance(r.json().get("benchmarks"), list) and r.json()["benchmarks"]


def test_evolve_summary_and_checkpoint(client):
    """The Solution 4 summary and checkpoint endpoints return JSON for a
    known cached benchmark."""
    bms = client.get("/api/replay/4-evolve/benchmarks?version=v2").json()["benchmarks"]
    bm = bms[0]
    rs = client.get(f"/api/replay/4-evolve/{bm}/summary?version=v2")
    rc = client.get(f"/api/replay/4-evolve/{bm}/checkpoint?version=v2")
    assert rs.status_code == 200 and isinstance(rs.json(), dict)
    assert rc.status_code == 200 and isinstance(rc.json(), dict)


def test_evolve_replay_bad_version_rejected(client):
    """A replay request with an invalid version is rejected with 422."""
    r = client.get("/api/replay/4-evolve/box_blur_16/summary?version=v9")
    assert r.status_code == 422
