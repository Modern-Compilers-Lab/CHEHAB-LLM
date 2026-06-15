"""The run-history store (auto-recorded live runs)."""
from __future__ import annotations

import pytest


def test_history_listing(client):
    """GET /api/history returns the recorded-runs list (possibly empty)."""
    r = client.get("/api/history")
    assert r.status_code == 200
    assert isinstance(r.json().get("items"), list)


def test_history_item_shape(client):
    """Each history item carries run_id/solution/status when any runs exist."""
    items = client.get("/api/history").json()["items"]
    if not items:
        pytest.skip("history is empty")
    it = items[0]
    for key in ("run_id", "solution", "status"):
        assert key in it, f"history item missing {key}"


def test_history_detail_fetch(client):
    """GET /api/history/{solution}/{run_id} returns the stored run detail."""
    items = client.get("/api/history").json()["items"]
    if not items:
        pytest.skip("history is empty")
    it = items[0]
    r = client.get(f"/api/history/{it['solution']}/{it['run_id']}")
    assert r.status_code == 200


def test_history_unknown_run_404(client):
    """An unknown run id is rejected with 404."""
    r = client.get("/api/history/3-agentic/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404
