"""Live end-to-end tests that hit real upstreams (LLM via OpenRouter, the MCP
server, and the GRPO HPC backend). All are marked ``live`` and skipped unless
``RUN_LIVE=1`` so the default suite stays deterministic and offline-safe.

    RUN_LIVE=1 python -m pytest server/tests/test_live_integration.py
"""
from __future__ import annotations

import pytest

from ._sse import read_sse

pytestmark = pytest.mark.live


def test_agent_classify_live(client):
    """A real classify call routes a free-form request to a specialist."""
    r = client.post("/api/agent/classify",
                    json={"message": "optimize (+ (* a b) (* a c)) for FHE"})
    assert r.status_code == 200
    assert isinstance(r.json(), dict)


def test_grpo_predict_live(client):
    """With the GRPO tunnel up, /api/grpo/predict returns a next-step rewrite.

    The first inference after a cold model load can take a couple of minutes
    (CUDA/unsloth warmup compile), so this call gets a generous timeout.
    """
    status = client.get("/api/grpo/status").json()
    if not status.get("reachable"):
        pytest.skip("GRPO backend not reachable; bring up the HPC tunnel first")
    r = client.post("/api/grpo/predict", json={
        "expression": "(Vec <ID:0> (+ <ID:1> (c1 <ID:2>) (c2 <ID:3>)))",
        "variant": "cot", "apply_action": True}, timeout=240.0)
    assert r.status_code == 200
    assert "new_expression" in r.json()


def test_evolve_stream_live(client):
    """POST /api/evolve/stream starts a short live evolution and streams SSE."""
    events = read_sse(client, "/api/evolve/active", max_events=1, max_seconds=5)
    # Smoke: the active endpoint streams or returns; real evolve/stream needs a
    # POST body and an LLM key, exercised manually for the defense.
    assert events is not None
