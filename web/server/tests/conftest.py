"""Pytest fixtures, markers, and the self-documenting test reporter.

The backend test suite runs over HTTP against a *running* CHEHAB backend (the
Docker stack, by default ``http://localhost:8000``). Bring it up first:

    docker compose up -d         # from the repo root
    cd web && python -m pytest server/tests

Override the target with ``CHEHAB_TEST_BASE_URL``. Live tests that need the
LLM/MCP/GRPO upstreams are marked ``live`` and skipped unless ``RUN_LIVE=1``.

After every run this writes two artifacts next to the tests:

  * ``TEST_REPORT.md``  - one row per test: name, what it checks, result,
                          duration. The human-readable replacement for the
                          old Excel test sheet.
  * ``test_report.json`` - the same data, machine-readable.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

BASE_URL = os.environ.get("CHEHAB_TEST_BASE_URL", "http://localhost:8000").rstrip("/")
RUN_LIVE = os.environ.get("RUN_LIVE") == "1"
_REPORT_DIR = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Markers
# --------------------------------------------------------------------------- #
def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "live: test exercises a real upstream (LLM/MCP/GRPO); "
        "skipped unless RUN_LIVE=1.")
    config._chehab_results = []  # type: ignore[attr-defined]


def pytest_collection_modifyitems(config: pytest.Config, items) -> None:
    if RUN_LIVE:
        return
    skip_live = pytest.mark.skip(reason="live upstream test; set RUN_LIVE=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


# --------------------------------------------------------------------------- #
# Shared HTTP client against the running backend
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def base_url() -> str:
    return BASE_URL


@pytest.fixture(scope="session")
def backend_up() -> bool:
    """True if the backend health endpoint answers. Tests skip cleanly if not."""
    try:
        r = httpx.get(f"{BASE_URL}/api/health", timeout=5.0)
        return r.status_code == 200
    except Exception:
        return False


@pytest.fixture(scope="session")
def client(backend_up: bool) -> httpx.Client:
    if not backend_up:
        pytest.skip(
            f"backend not reachable at {BASE_URL}; run `docker compose up -d` first")
    with httpx.Client(base_url=BASE_URL, timeout=30.0) as c:
        yield c


# --------------------------------------------------------------------------- #
# Self-documenting report: capture each test's docstring + outcome
# --------------------------------------------------------------------------- #
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call":
        # Record setup-phase skips (e.g. backend down) too, but only once.
        if not (report.when == "setup" and report.outcome == "skipped"):
            return
    doc = (item.function.__doc__ or "").strip().split("\n")[0] if hasattr(
        item, "function") else ""
    results = item.session.config._chehab_results  # type: ignore[attr-defined]
    results.append({
        "test": item.nodeid.split("::", 1)[-1],
        "file": Path(str(item.fspath)).name,
        "description": doc,
        "outcome": report.outcome,
        "duration_s": round(getattr(report, "duration", 0.0), 3),
        "longrepr": (str(report.longrepr)[:500]
                     if report.outcome == "failed" else ""),
    })


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    results = session.config._chehab_results  # type: ignore[attr-defined]
    if not results:
        return
    counts = {"passed": 0, "failed": 0, "skipped": 0}
    for r in results:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    total = len(results)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")

    # JSON
    (_REPORT_DIR / "test_report.json").write_text(
        json.dumps({"generated_at": stamp, "base_url": BASE_URL,
                    "counts": counts, "total": total, "results": results},
                   indent=2), encoding="utf-8")

    # Markdown
    icon = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}
    lines = [
        "# CHEHAB Web Backend - Test Report",
        "",
        f"Generated: {stamp}  |  Target: `{BASE_URL}`",
        "",
        f"**{counts['passed']} passed, {counts['failed']} failed, "
        f"{counts['skipped']} skipped** out of {total} tests.",
        "",
        "| # | Result | Test | What it checks | Time (s) |",
        "|--:|--------|------|----------------|---------:|",
    ]
    for i, r in enumerate(results, 1):
        desc = r["description"] or "_(no description)_"
        lines.append(
            f"| {i} | {icon.get(r['outcome'], r['outcome'])} | "
            f"`{r['test']}` | {desc} | {r['duration_s']} |")
    failed = [r for r in results if r["outcome"] == "failed"]
    if failed:
        lines += ["", "## Failures", ""]
        for r in failed:
            lines += [f"### `{r['test']}`", "", f"{r['description']}", "",
                      "```", r["longrepr"], "```", ""]
    (_REPORT_DIR / "TEST_REPORT.md").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8")
