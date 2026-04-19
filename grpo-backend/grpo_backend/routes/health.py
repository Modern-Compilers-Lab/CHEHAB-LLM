"""Health + readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from .. import __version__
from ..config import Settings, get_settings
from ..deps import get_engine, get_keepalive_state
from ..engine import GRPOEngine
from ..keepalive import KeepaliveState
from ..schemas import HealthResponse, ReadinessResponse, VariantReadiness

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        cuda_count = int(torch.cuda.device_count()) if cuda_available else 0
    except Exception:
        cuda_available = False
        cuda_count = 0
    return HealthResponse(
        status="ok",
        version=__version__,
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
        repo_root=settings.repo_root,
    )


@router.get("/readiness", response_model=ReadinessResponse)
def readiness(
    engine: GRPOEngine = Depends(get_engine),
    state: KeepaliveState | None = Depends(get_keepalive_state),
) -> ReadinessResponse:
    # Only report enabled variants. A disabled one should be invisible to
    # the UI so the picker doesn't offer something the backend will refuse.
    variants_out: list[VariantReadiness] = []
    for v in engine.enabled_variants():
        info = engine.info(v)
        variants_out.append(
            VariantReadiness(
                variant=v,
                loaded=info is not None,
                model_dir=info.model_dir if info else None,
            )
        )
    any_loaded = any(vr.loaded for vr in variants_out)
    keepalive_running = bool(state and (state.heartbeat_running or state.nvidia_smi_running))
    return ReadinessResponse(
        ready=any_loaded,
        default_variant=engine.default_variant(),
        variants=variants_out,
        keepalive_running=keepalive_running,
        gpu_utilization_percent=state.last_gpu_utilization_percent if state else None,
        gpu_memory_mib=state.last_gpu_memory_mib if state else None,
        last_heartbeat_unix=state.last_heartbeat_unix if state else None,
    )
