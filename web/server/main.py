import json
import logging
import os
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


def _provision_opencode_auth() -> None:
    """Write opencode's ``auth.json`` from ``OPENROUTER_API_KEY`` so the live
    FHE-Agentic ``opencode`` provider (Kimi and Claude-via-OpenRouter) is
    authenticated with no manual step. Makes the stack portable: build on any
    machine, set ``OPENROUTER_API_KEY`` in ``web/.env``, and live opencode runs
    work. The named volume persists this across restarts; rewriting on startup
    keeps it in sync with the current key and self-heals a fresh/empty volume.
    """
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return
    try:
        auth_dir = Path.home() / ".local" / "share" / "opencode"
        auth_dir.mkdir(parents=True, exist_ok=True)
        auth_file = auth_dir / "auth.json"
        auth_file.write_text(json.dumps({"openrouter": {"type": "api", "key": key}}))
        auth_file.chmod(0o644)
        logging.getLogger(__name__).info("Provisioned opencode auth.json for OpenRouter")
    except OSError as exc:
        logging.getLogger(__name__).warning("opencode auth provisioning failed: %s", exc)


_provision_opencode_auth()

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
