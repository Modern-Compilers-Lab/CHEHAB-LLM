"""The cross-solution comparison endpoints."""
from __future__ import annotations


def test_compare_all_shape(client):
    """GET /api/compare/all returns per-benchmark variant rows with FHE metrics."""
    r = client.get("/api/compare/all")
    assert r.status_code == 200
    benches = r.json().get("benchmarks")
    assert isinstance(benches, list) and benches
    b = benches[0]
    assert "name" in b and "variants" in b
    assert isinstance(b["variants"], list) and b["variants"]
    v = b["variants"][0]
    # FHE-relevant metrics should be present on a comparison row.
    for key in ("variant_id", "exec_ms", "noise_budget", "total_ops"):
        assert key in v, f"compare variant missing {key}"


def test_compare_includes_baselines(client):
    """The comparison spans the egraph/RL baselines, not just the LLM methods."""
    r = client.get("/api/compare/all")
    ids = {
        v.get("variant_id")
        for b in r.json()["benchmarks"]
        for v in b["variants"]
    }
    assert "egraph" in ids, f"expected egraph baseline among {sorted(ids)[:8]}..."


def test_compare_grpo_shape(client):
    """GET /api/compare/grpo summarises the best GRPO variant per benchmark."""
    r = client.get("/api/compare/grpo")
    assert r.status_code == 200
    benches = r.json().get("benchmarks")
    assert isinstance(benches, list) and benches
    b = benches[0]
    for key in ("name", "best_variant_id", "initial_cost", "final_cost"):
        assert key in b, f"compare/grpo row missing {key}"
