"""FastAPI entrypoint for the GRPO backend.

Run locally:
    uvicorn grpo_backend.main:app --host 0.0.0.0 --port 8100

Run on HPC (SLURM):
    sbatch grpo-backend/scripts/grpo_backend_server.sbatch

On startup we:
  1. Load the model (if ``GRPO_PRELOAD_ON_STARTUP`` is true — default).
  2. Start the keepalive threads (heartbeat matmul + nvidia-smi logger) so
     the SLURM idle-killer doesn't terminate the job between requests.

On shutdown we stop the keepalive cleanly; model VRAM is freed when the
process exits.
"""

from __future__ import annotations

# Import unsloth before *anything* that might pull in transformers/peft. See
# the long comment at the top of engine.py for the rationale (translates
# ``load_in_4bit=True`` on from_pretrained → BitsAndBytesConfig). Safe to
# fail on dev machines without a GPU.
try:
    import unsloth as _unsloth  # noqa: F401
except Exception:
    pass

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

# Load .env early so pydantic_settings picks up env overrides.
_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
if _ENV_PATH.exists():
    load_dotenv(dotenv_path=_ENV_PATH, override=False)

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from . import __version__  # noqa: E402
from .config import cors_origin_list, get_settings  # noqa: E402
from .deps import set_engine, set_keepalive_state  # noqa: E402
from .engine import GRPOEngine  # noqa: E402
from .keepalive import start_keepalive, stop_keepalive  # noqa: E402
from .routes import health as health_routes  # noqa: E402
from .routes import models as models_routes  # noqa: E402
from .routes import optimize as optimize_routes  # noqa: E402
from .routes import predict as predict_routes  # noqa: E402

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log.info("=" * 72)
    log.info("grpo-backend v%s starting on %s:%d", __version__, settings.host, settings.port)
    log.info("=" * 72)
    log.info("repo_root=%s", settings.repo_root)
    log.info(
        "enable_cot=%s enable_no_cot=%s enable_cot_v2=%s",
        settings.enable_cot, settings.enable_no_cot, settings.enable_cot_v2,
    )
    log.info("model_dir_cot=%s", settings.model_dir_cot if settings.enable_cot else "(disabled)")
    log.info("model_dir_no_cot=%s", settings.model_dir_no_cot if settings.enable_no_cot else "(disabled)")
    log.info("model_dir_cot_v2=%s", settings.model_dir_cot_v2 if settings.enable_cot_v2 else "(disabled)")
    log.info("default_variant=%s preload=%s", settings.default_variant, settings.preload_on_startup)

    engine = GRPOEngine(settings)
    set_engine(engine)

    enabled = settings.enabled_variants()
    if not enabled:
        log.error(
            "Both variants are disabled (GRPO_ENABLE_COT=false AND "
            "GRPO_ENABLE_NO_COT=false). Nothing to serve. Enable at least "
            "one and restart."
        )
    else:
        configured = settings.configured_variants()
        if not configured:
            log.warning(
                "Variants %s are enabled but none have a model_dir set. "
                "Server will run but /v1/predict and /v1/optimize will "
                "return 503 until POST /v1/models/load succeeds.",
                enabled,
            )
        elif settings.preload_on_startup:
            for variant in configured:
                try:
                    info = engine.load(variant)  # type: ignore[arg-type]
                    log.info("[%s] preloaded: %s (adapter=%s, %.2fs)",
                             variant, info.model_dir, info.is_adapter, info.load_seconds or 0.0)
                except Exception as exc:
                    log.error("[%s] preload failed: %s. POST /v1/models/load to retry.", variant, exc)

    ka_state = start_keepalive(engine, settings)
    set_keepalive_state(ka_state)

    try:
        yield
    finally:
        log.info("grpo-backend shutting down...")
        stop_keepalive(ka_state)
        log.info("grpo-backend shutdown complete.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="GRPO FHE Optimizer API",
        version=__version__,
        description=(
            "HTTP serving layer for the GRPO-trained FHE expression-rewriter "
            "model. Exposes single-step prediction (`/v1/predict`) and the "
            "full multi-iteration optimization loop (`/v1/optimize`) backed "
            "by the same inference code as `test_grpo_opt_loop.py`. Intended "
            "to run as a SLURM job on Jubail; keeps the GPU busy via a small "
            "heartbeat matmul to prevent idle-timeout kills."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origin_list(settings),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Optional Prometheus metrics (already in unsloth_env).
    try:
        from prometheus_fastapi_instrumentator import Instrumentator
        Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
        log.info("Prometheus /metrics endpoint enabled.")
    except Exception as exc:  # pragma: no cover - optional
        log.info("prometheus-fastapi-instrumentator not available (%s); skipping /metrics.", exc)

    # Generic exception handler so clients always get JSON, not HTML.
    @app.exception_handler(Exception)
    async def _unhandled(_req: Request, exc: Exception):  # noqa: D401
        log.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content={"error": "internal", "detail": repr(exc)},
        )

    # Health is unprefixed so liveness probes work even if the prefix changes.
    app.include_router(health_routes.router)

    prefix = settings.api_prefix.rstrip("/")
    app.include_router(models_routes.router, prefix=prefix)
    app.include_router(predict_routes.router, prefix=prefix)
    app.include_router(optimize_routes.router, prefix=prefix)

    return app


app = create_app()


def _cli() -> None:
    """Run the server from ``python -m grpo_backend.main``."""
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "grpo_backend.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        # Do NOT reload in production; weights would reload every edit and
        # OOM the GPU.
        reload=os.environ.get("GRPO_DEV_RELOAD", "false").lower() in {"1", "true", "yes"},
    )


if __name__ == "__main__":
    _cli()
