"""HTTP proxy to the GRPO backend.

The GRPO model is served as a separate FastAPI process (``grpo-backend/``),
typically running on an HPC compute node. This router proxies a small set of
endpoints to it so the frontend only needs to talk to the main web service.

Routing target is resolved, in order:
    1. ``CHEHAB_GRPO_URL`` env var (e.g. ``http://cn123:8100``)
    2. ``.server_info`` file written by the SLURM launcher (if the web
       service runs on a host that shares filesystem with the compute node)
    3. ``http://127.0.0.1:8100`` — the default when running both services on
       the same machine for local development.

Streaming endpoints forward Server-Sent Events byte-for-byte so the web UI
can render live optimization traces without any re-parsing here.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..config import WORKSPACE_ROOT
from ..sessions import RecordRequest, SessionRecorder

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/grpo", tags=["grpo"])


def _default_grpo_url() -> str:
    # 1) explicit env
    url = os.environ.get("CHEHAB_GRPO_URL")
    if url:
        return url.rstrip("/")
    # 2) sbatch-written hostinfo
    info_file = WORKSPACE_ROOT / "grpo-backend" / ".server_info"
    if info_file.exists():
        kv: dict[str, str] = {}
        for line in info_file.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        node = kv.get("node")
        port = kv.get("port")
        if node and port:
            return f"http://{node}:{port}"
    # 3) localhost fallback
    return "http://127.0.0.1:8100"


GRPO_URL: str = _default_grpo_url()
GRPO_TIMEOUT = httpx.Timeout(connect=5.0, read=3600.0, write=60.0, pool=5.0)

# Cached GRPO sweep results — used by theater mode so the UI can replay a
# benchmark without needing the SLURM-hosted backend. Keyed by
# (version, kind) where version is the training generation and kind is
# whether the model was trained with chain-of-thought prompting.
GRPO_CACHED_DIRS: dict[tuple[str, str], str] = {
    ("v1", "cot"): "v1-cod-stable",
    ("v1", "no_cot"): "v1-nocod",
    ("v2", "cot"): "v2-cod-structural",
    # v2 no-CoT was never trained — surface this via the /cached/variants
    # endpoint so the UI can disable that combo.
}


async def _forward_json(method: str, path: str, json_body: Any | None = None) -> dict[str, Any]:
    url = f"{GRPO_URL}{path}"
    headers: dict[str, str] = {}
    token = os.environ.get("CHEHAB_GRPO_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=GRPO_TIMEOUT) as client:
        try:
            resp = await client.request(method, url, json=json_body, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"GRPO backend unreachable at {GRPO_URL}: {exc}",
            ) from exc
    if resp.status_code >= 400:
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text
        raise HTTPException(status_code=resp.status_code, detail=detail)
    return resp.json()


async def _forward_stream(
    path: str,
    json_body: dict[str, Any],
    *,
    record: RecordRequest | None = None,
) -> StreamingResponse:
    url = f"{GRPO_URL}{path}"
    headers: dict[str, str] = {"accept": "text/event-stream"}
    token = os.environ.get("CHEHAB_GRPO_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    recorder: SessionRecorder | None = None
    if record is not None:
        try:
            recorder = SessionRecorder(
                solution=record.solution, agent=record.agent or "grpo", request=record
            )
            await recorder.begin()
        except Exception:  # noqa: BLE001
            log.exception("grpo: session recorder failed to start")
            recorder = None

    async def _gen() -> AsyncIterator[bytes]:
        terminal = "completed"
        try:
            async with httpx.AsyncClient(timeout=GRPO_TIMEOUT) as client:
                try:
                    async with client.stream(
                        "POST", url, json=json_body, headers=headers
                    ) as resp:
                        if resp.status_code >= 400:
                            body = await resp.aread()
                            chunk = f"event: error\ndata: {body.decode(errors='replace')}\n\n".encode()
                            terminal = "error"
                            if recorder is not None:
                                await recorder.write_event(
                                    "error",
                                    {"message": body.decode(errors="replace"), "kind": "proxy_error"},
                                )
                            yield chunk
                            return
                        if recorder is not None:
                            async for chunk in _tee_sse(resp.aiter_raw(), recorder):
                                yield chunk
                        else:
                            async for chunk in resp.aiter_raw():
                                if chunk:
                                    yield chunk
                except httpx.HTTPError as exc:
                    terminal = "error"
                    msg = f"event: error\ndata: {{\"error\":\"proxy_error\",\"detail\":\"{exc}\"}}\n\n".encode()
                    if recorder is not None:
                        await recorder.write_event(
                            "error", {"message": str(exc), "kind": "proxy_error"}
                        )
                    yield msg
        finally:
            if recorder is not None:
                try:
                    await recorder.finalize(status=terminal)
                except Exception:  # noqa: BLE001
                    log.exception("grpo: session recorder failed to finalize")

    return StreamingResponse(_gen(), media_type="text/event-stream")


async def _tee_sse(
    raw_chunks: AsyncIterator[bytes], recorder: SessionRecorder
) -> AsyncIterator[bytes]:
    """Forward raw SSE bytes verbatim while parsing event/data pairs into the recorder."""

    buf = b""
    async for chunk in raw_chunks:
        if not chunk:
            continue
        yield chunk
        buf += chunk
        while True:
            sep_idx = buf.find(b"\n\n")
            if sep_idx < 0:
                # leave incomplete frame in buffer
                break
            frame = buf[:sep_idx].decode("utf-8", errors="replace")
            buf = buf[sep_idx + 2 :]
            event_name = "message"
            data_lines: list[str] = []
            for line in frame.split("\n"):
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))
            if not data_lines:
                continue
            data = "\n".join(data_lines)
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                payload = {"raw": data}
            try:
                await recorder.write_event(event_name, payload)
            except Exception:  # noqa: BLE001
                log.exception("grpo: tee failed to record %s", event_name)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@router.get("/status")
async def status() -> dict[str, Any]:
    """Aggregated health + readiness from the backend.

    Returns the resolved backend URL so the UI can show the user which SLURM
    job it's currently pointing at, plus a flattened ``variants`` list for
    quick UI rendering (``[{variant, loaded, model_dir}, ...]``).
    """
    out: dict[str, Any] = {"backend_url": GRPO_URL, "reachable": False}
    try:
        out["health"] = await _forward_json("GET", "/health")
        out["reachable"] = True
    except HTTPException as exc:
        out["health"] = {"error": exc.detail}
    try:
        ready = await _forward_json("GET", "/readiness")
        out["readiness"] = ready
        # Convenience flattening for the UI:
        out["variants"] = ready.get("variants", [])
        out["default_variant"] = ready.get("default_variant")
        out["ready"] = ready.get("ready", False)
    except HTTPException as exc:
        out["readiness"] = {"error": exc.detail}
        out["variants"] = []
        out["ready"] = False
    return out


@router.get("/variants")
async def variants() -> dict[str, Any]:
    """Return the list of loaded variants only. Cheaper than /status."""
    try:
        models = await _forward_json("GET", "/v1/models")
    except HTTPException as exc:
        return {"loaded": [], "error": exc.detail}
    loaded = []
    if isinstance(models, list):
        for m in models:
            if isinstance(m, dict) and m.get("variant"):
                loaded.append({
                    "variant": m["variant"],
                    "model_dir": m.get("model_dir"),
                    "is_adapter": m.get("is_adapter"),
                })
    return {"loaded": loaded}


@router.get("/models")
async def list_models() -> list[dict[str, Any]]:
    data = await _forward_json("GET", "/v1/models")
    # backend returns a list
    return data if isinstance(data, list) else []


@router.post("/models/load")
async def load_model(request: Request) -> dict[str, Any]:
    body = await request.json()
    return await _forward_json("POST", "/v1/models/load", body)


@router.post("/predict")
async def predict(request: Request) -> dict[str, Any]:
    body = await request.json()
    return await _forward_json("POST", "/v1/predict", body)


@router.post("/predict/stream")
async def predict_stream(request: Request):
    body = await request.json()
    return await _forward_stream(
        "/v1/predict/stream",
        body,
        record=RecordRequest(
            solution="2-grpo",
            agent="grpo:predict",
            prompt=body.get("expression") if isinstance(body, dict) else None,
            benchmark=body.get("benchmark") if isinstance(body, dict) else None,
            slot_count=body.get("slot_count") if isinstance(body, dict) else None,
            model=body.get("variant") if isinstance(body, dict) else None,
            extra={k: v for k, v in (body.items() if isinstance(body, dict) else []) if k in {"max_steps", "temperature"}},
        ),
    )


@router.post("/optimize")
async def optimize(request: Request) -> dict[str, Any]:
    body = await request.json()
    return await _forward_json("POST", "/v1/optimize", body)


@router.get("/cached/variants")
def cached_variants() -> list[dict[str, Any]]:
    """Enumerate the (version, kind) GRPO runs the UI can replay.

    The frontend uses this to populate the theater-mode toggle buttons and
    to gray out combinations that don't have a cached result on disk.
    """
    out: list[dict[str, Any]] = []
    for (version, kind), dirname in GRPO_CACHED_DIRS.items():
        path = WORKSPACE_ROOT / "results" / "grpo" / dirname / "opt_loop_multi.json"
        out.append(
            {
                "version": version,
                "kind": kind,
                "directory": dirname,
                "available": path.exists(),
            }
        )
    return out


@router.get("/cached/benchmarks")
def cached_benchmark_names(
    version: str = "v1", kind: str = "cot"
) -> dict[str, Any]:
    """Return the set of benchmarks present in the cached GRPO run for the
    requested ``(version, kind)``. The theater-mode benchmark dropdown uses
    this to hide options without a cached run on disk."""
    dir_name = GRPO_CACHED_DIRS.get((version, kind))
    if dir_name is None:
        return {"version": version, "kind": kind, "benchmarks": []}
    path = WORKSPACE_ROOT / "results" / "grpo" / dir_name / "opt_loop_multi.json"
    if not path.exists():
        return {"version": version, "kind": kind, "benchmarks": []}
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {"version": version, "kind": kind, "benchmarks": []}
    names = sorted(
        {
            entry.get("name")
            for entry in data.get("benchmarks", [])
            if isinstance(entry.get("name"), str)
        }
    )
    return {"version": version, "kind": kind, "benchmarks": list(names)}


@router.get("/cached/{benchmark}")
def cached_run(
    benchmark: str, version: str = "v1", kind: str = "cot"
) -> dict[str, Any]:
    """Return the cached GRPO optimization run for a benchmark.

    Reads ``results/grpo/<dir>/opt_loop_multi.json`` (where ``<dir>`` is
    resolved from ``(version, kind)``) and returns the matching benchmark
    entry. Used by theater mode to replay runs without contacting the
    SLURM backend.
    """
    dir_name = GRPO_CACHED_DIRS.get((version, kind))
    if dir_name is None:
        raise HTTPException(
            status_code=400,
            detail=f"No cached results for version={version!r} kind={kind!r}",
        )
    path = WORKSPACE_ROOT / "results" / "grpo" / dir_name / "opt_loop_multi.json"
    if not path.exists():
        raise HTTPException(
            status_code=404, detail=f"No cached GRPO results at {path}"
        )
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read cache: {exc}") from exc
    for entry in data.get("benchmarks", []):
        if entry.get("name") == benchmark:
            return entry
    raise HTTPException(
        status_code=404,
        detail=f"Benchmark {benchmark!r} not present in {version}/{kind} cached results",
    )


@router.get("/he_metrics/{benchmark}")
def he_metrics(benchmark: str, version: str = "v1", kind: str = "cot") -> dict[str, Any]:
    """Return the cached HE-execution metrics for a (benchmark, version, kind).

    The GRPO opt_loop sweep itself only records proxy cost; real HE-exec
    numbers (execution_time_ms, remaining_noise_budget, multiplicative
    depth) are produced by a separate compile-and-run pass and stored
    in ``results/full_comparison_2026-05-11.csv``. Theater mode reads this
    endpoint to surface the metrics next to the cost banner."""
    import csv as _csv

    csv_path = WORKSPACE_ROOT / "results" / "full_comparison_2026-05-11.csv"
    if not csv_path.exists():
        return {"available": False, "error": "csv_missing"}

    # variant id in the CSV follows the underscore convention used by the
    # 2026-05-11 sweep — translate (version, kind) -> csv variant id.
    csv_variant = {
        ("v1", "cot"): "grpo_v1_cod_stable",
        ("v1", "no_cot"): "grpo_v1_nocod",
        ("v2", "cot"): "grpo_v2_cod_structural",
    }.get((version, kind))
    if csv_variant is None:
        return {"available": False, "error": f"no variant for {version}/{kind}"}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            if (row.get("benchmark") or "").strip() != benchmark:
                continue
            if (row.get("variant") or "").strip() != csv_variant:
                continue
            def _f(k: str) -> float | None:
                v = row.get(k)
                if v is None or v == "" or v == "N/A":
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None
            def _i(k: str) -> int | None:
                fv = _f(k)
                return int(fv) if fv is not None else None
            exec_s = _f("execution_time (s)")
            return {
                "available": True,
                "benchmark": benchmark,
                "variant": csv_variant,
                "execution_time_ms": exec_s * 1000.0 if exec_s is not None else None,
                "compile_time_s": _f("compile_time (s)"),
                "remaining_noise_budget": _i("Remaining_noise_budget"),
                "multiplicative_depth": _i("Multplicative Depth"),
                "total_depth": _i("Depth"),
                "timed_out": (row.get("timed_out") or "0") != "0",
                "error": row.get("error") if row.get("error") and row.get("error") != "N/A" else None,
            }
    return {"available": False, "error": f"no row for {benchmark}/{csv_variant}"}


@router.post("/optimize/stream")
async def optimize_stream(request: Request):
    body = await request.json()
    return await _forward_stream(
        "/v1/optimize/stream",
        body,
        record=RecordRequest(
            solution="2-grpo",
            agent="grpo:optimize",
            prompt=body.get("expression") if isinstance(body, dict) else None,
            benchmark=body.get("benchmark") if isinstance(body, dict) else None,
            slot_count=body.get("slot_count") if isinstance(body, dict) else None,
            model=body.get("variant") if isinstance(body, dict) else None,
            extra={k: v for k, v in (body.items() if isinstance(body, dict) else []) if k in {"max_steps", "temperature"}},
        ),
    )
