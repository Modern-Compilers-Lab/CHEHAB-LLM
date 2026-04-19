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

import os
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..config import WORKSPACE_ROOT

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
GRPO_TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=60.0, pool=5.0)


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


async def _forward_stream(path: str, json_body: dict[str, Any]) -> StreamingResponse:
    url = f"{GRPO_URL}{path}"
    headers: dict[str, str] = {"accept": "text/event-stream"}
    token = os.environ.get("CHEHAB_GRPO_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    async def _gen():
        async with httpx.AsyncClient(timeout=GRPO_TIMEOUT) as client:
            try:
                async with client.stream("POST", url, json=json_body, headers=headers) as resp:
                    if resp.status_code >= 400:
                        body = await resp.aread()
                        yield f"event: error\ndata: {body.decode(errors='replace')}\n\n".encode()
                        return
                    async for chunk in resp.aiter_raw():
                        if chunk:
                            yield chunk
            except httpx.HTTPError as exc:
                yield f"event: error\ndata: {{\"error\":\"proxy_error\",\"detail\":\"{exc}\"}}\n\n".encode()

    return StreamingResponse(_gen(), media_type="text/event-stream")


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
    return await _forward_stream("/v1/predict/stream", body)


@router.post("/optimize")
async def optimize(request: Request) -> dict[str, Any]:
    body = await request.json()
    return await _forward_json("POST", "/v1/optimize", body)


@router.post("/optimize/stream")
async def optimize_stream(request: Request):
    body = await request.json()
    return await _forward_stream("/v1/optimize/stream", body)
