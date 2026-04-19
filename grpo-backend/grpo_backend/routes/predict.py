"""Single-step inference endpoints (sync + SSE stream)."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from ..deps import get_engine, require_auth
from ..engine import GRPOEngine
from ..schemas import PredictRequest, PredictResponse

log = logging.getLogger(__name__)
router = APIRouter(tags=["predict"], dependencies=[Depends(require_auth)])

# One worker per endpoint; engine's GPU lock handles cross-endpoint serialization.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-predict")


@router.post("/predict", response_model=PredictResponse)
async def predict(
    req: PredictRequest,
    engine: GRPOEngine = Depends(get_engine),
) -> PredictResponse:
    variant = engine.resolve_variant(req.variant)
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            _executor, functools.partial(engine.predict, variant, req)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/predict/stream")
async def predict_stream(
    req: PredictRequest,
    engine: GRPOEngine = Depends(get_engine),
):
    variant = engine.resolve_variant(req.variant)
    loop = asyncio.get_running_loop()

    async def _agen():
        yield _sse("start", {"expression": req.expression, "variant": variant})
        try:
            resp: PredictResponse = await loop.run_in_executor(
                _executor, functools.partial(engine.predict, variant, req)
            )
            yield _sse("result", resp.model_dump(mode="json"))
        except ValueError as exc:
            yield _sse("error", {"error": "bad_request", "detail": str(exc)})
        except RuntimeError as exc:
            yield _sse("error", {"error": "not_ready", "detail": str(exc)})
        except Exception as exc:  # noqa: BLE001
            log.exception("predict_stream failed")
            yield _sse("error", {"error": "internal", "detail": str(exc)})
        finally:
            yield _sse("done", {})

    return StreamingResponse(_agen(), media_type="text/event-stream")


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
