"""Multi-iteration optimize endpoints (sync + SSE stream)."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from ..deps import get_engine, require_auth
from ..engine import GRPOEngine
from ..schemas import OptimizeRequest, OptimizeResponse

log = logging.getLogger(__name__)
router = APIRouter(tags=["optimize"], dependencies=[Depends(require_auth)])

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-optimize")


@router.post("/optimize", response_model=OptimizeResponse)
async def optimize(
    req: OptimizeRequest,
    engine: GRPOEngine = Depends(get_engine),
) -> OptimizeResponse:
    variant = engine.resolve_variant(req.variant)
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            _executor, functools.partial(engine.optimize, variant, req)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/optimize/stream")
async def optimize_stream(
    req: OptimizeRequest,
    engine: GRPOEngine = Depends(get_engine),
):
    variant = engine.resolve_variant(req.variant)
    loop = asyncio.get_running_loop()

    async def _agen() -> AsyncIterator[str]:
        yield _sse("start", {
            "expression": req.expression,
            "variant": variant,
            "max_iters": req.max_iters,
        })
        t0 = time.time()
        try:
            resp: OptimizeResponse = await loop.run_in_executor(
                _executor, functools.partial(engine.optimize, variant, req)
            )
            for step in resp.steps:
                yield _sse("step", step.model_dump(mode="json"))
            yield _sse("result", resp.model_dump(mode="json"))
        except ValueError as exc:
            yield _sse("error", {"error": "bad_request", "detail": str(exc)})
        except RuntimeError as exc:
            yield _sse("error", {"error": "not_ready", "detail": str(exc)})
        except Exception as exc:  # noqa: BLE001
            log.exception("optimize_stream failed")
            yield _sse("error", {"error": "internal", "detail": str(exc)})
        finally:
            yield _sse("done", {"elapsed_seconds": time.time() - t0})

    return StreamingResponse(_agen(), media_type="text/event-stream")


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
