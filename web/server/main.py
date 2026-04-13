from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import benchmarks, replay, mcp_proxy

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


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
