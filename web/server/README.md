# CHEHAB Web API

FastAPI backend that exposes cached benchmark results, SSE replay streams, and proxies the MCP server.

## Install

```bash
cd web/server
python -m venv .venv
. .venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

## Run

```bash
cd web
python -m uvicorn server.main:app --reload --port 8000
```

Health check: `GET http://localhost:8000/api/health`

## Endpoints

- `GET /api/benchmarks` — benchmarks grouped by solution
- `GET /api/results/{solution}` — all cached results for a solution
- `GET /api/results/{solution}/{benchmark}` — single benchmark result
- `GET /api/replay/3-agentic/{benchmark}?speed=10` — SSE stream of Solution 3 tool trace
- `GET /api/replay/4-evolve/{benchmark}?speed=50` — SSE stream of Solution 4 evolution trace
- `GET /api/replay/4-evolve/{benchmark}/summary` — Solution 4 evolution summary
- `GET /api/replay/4-evolve/{benchmark}/checkpoint` — Solution 4 checkpoint graph data
- `POST /api/mcp` — proxy JSON-RPC requests to the MCP server

Set `CHEHAB_MCP_URL` to override the MCP upstream URL (default `http://127.0.0.1:8765/mcp`).
