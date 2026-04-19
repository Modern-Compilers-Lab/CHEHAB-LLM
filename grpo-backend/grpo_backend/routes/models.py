"""Model lifecycle endpoints (list + load per variant)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..deps import get_engine, require_auth
from ..engine import GRPOEngine
from ..schemas import LoadRequest, ModelInfo

router = APIRouter(tags=["models"], dependencies=[Depends(require_auth)])


@router.get("/models", response_model=list[ModelInfo])
def list_models(engine: GRPOEngine = Depends(get_engine)) -> list[ModelInfo]:
    """Return **both** variants currently loaded (may be 0, 1, or 2 entries)."""
    return engine.all_infos()


@router.post("/models/load", response_model=ModelInfo)
def load_model(
    req: LoadRequest,
    engine: GRPOEngine = Depends(get_engine),
) -> ModelInfo:
    """Load (or swap) the ``cot`` or ``no_cot`` slot.

    Omit ``model_dir`` to use the configured default
    (``GRPO_MODEL_DIR_COT`` / ``GRPO_MODEL_DIR_NO_COT``).
    """
    try:
        return engine.load(
            variant=req.variant,
            model_dir=req.model_dir,
            base_model=req.base_model,
            tokenizer_path=req.tokenizer_path,
            load_in_4bit=req.load_in_4bit,
            torch_dtype=req.torch_dtype,
            device_map=req.device_map,
            force=req.force,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
