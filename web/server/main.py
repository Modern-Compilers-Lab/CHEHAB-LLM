import logging
from pathlib import Path

from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    datefmt="%H:%M:%S",
)

# Load .env from the web/ directory (parent of server/), before importing routes
# so CHEHAB_* env vars are visible to any module-level reads.
_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from .routes import (  # noqa: E402
    agent,
    benchmarks,
    compare,
    evolve_stream,
    grpo,
    history,
    mcp_proxy,
    replay,
)

app = FastAPI(title="CHEHAB Web API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(benchmarks.router)
app.include_router(replay.router)
app.include_router(mcp_proxy.router)
app.include_router(agent.router)
app.include_router(evolve_stream.router)
app.include_router(grpo.router)
app.include_router(history.router)
app.include_router(compare.router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "env_file": str(_ENV_PATH) if _ENV_PATH.exists() else "not found"}
