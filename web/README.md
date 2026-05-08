# CHEHAB Web Interface

Unified demo UI for the four LLM-based FHE optimization approaches, plus a cross-solution comparison against the egraph and RL baselines.

## Stack

- **Frontend**: Next.js 14 (App Router), TypeScript, Tailwind CSS, shadcn/ui, D3.js v7
- **Backend**: FastAPI with SSE streaming, reads cached results from `../results/`

## Quick start

### 1. Backend

```bash
cd web
python -m pip install -r server/requirements.txt
python -m uvicorn server.main:app --host 127.0.0.1 --port 8000 --reload
```

Sanity check: `curl http://127.0.0.1:8000/api/health` -> `{"status":"ok"}`

### 2. Frontend

```bash
cd web
npm install
npm run dev -- --turbo --port 3021
```

Open http://localhost:3021.

Set `NEXT_PUBLIC_API_BASE` if the backend runs somewhere else (default `http://localhost:8000`).

## Routes

| Route | Purpose |
|-------|---------|
| `/` | Home — hero, four solution cards, compare CTA |
| `/solutions/1-mcp` | FHE-Assistant live chat |
| `/solutions/2-grpo` | GRPO rule-selection loop (live + theater) |
| `/solutions/3-agentic` | FHE-Agentic tool trace replay + verification + metrics |
| `/solutions/3-agentic/explorer` | Searchable table of all agentic benchmarks |
| `/solutions/4-evolve` | FHE-Evolve: evolution tree, convergence, MAP-Elites, islands |
| `/solutions/4-evolve/dashboard` | Full dashboard replacing the old Flask visualizer |
| `/compare` | 6-way side-by-side comparison |

## Project layout

```
web/
|-- app/                      # Next.js App Router pages
|   |-- layout.tsx
|   |-- page.tsx              # Home
|   |-- solutions/
|   |   |-- 1-mcp/page.tsx
|   |   |-- 2-grpo/page.tsx
|   |   |-- 3-agentic/
|   |   |   |-- page.tsx
|   |   |   `-- explorer/page.tsx
|   |   `-- 4-evolve/
|   |       |-- page.tsx
|   |       `-- dashboard/page.tsx
|   `-- compare/page.tsx
|-- components/
|   |-- ui/                   # shadcn primitives
|   |-- layout/               # Navbar, ThemeProvider, Footer
|   |-- shared/               # ChatPanel, MetricsCard, PlaybackControls, ...
|   |-- d3/                   # EvolutionTree, ConvergenceChart, MapElitesGrid
|   `-- solutions/            # Per-solution specific components
|-- lib/
|   |-- api.ts                # Backend API client
|   |-- types.ts              # TypeScript data models
|   |-- veclang.ts            # Simple VecLang syntax highlighter
|   |-- format.ts             # Number/duration/delta helpers
|   `-- hooks/
|       |-- use-replay.ts     # SSE replay state machine
|       |-- use-benchmarks.ts # Benchmark list loader
|       `-- use-d3.ts         # D3 container lifecycle
|-- server/                   # FastAPI backend
|   |-- main.py
|   |-- config.py
|   `-- routes/
|       |-- benchmarks.py
|       |-- replay.py
|       `-- mcp_proxy.py
`-- tailwind.config.ts
```

## Theater Mode (replay)

Solutions 3 and 4 play back cached JSONL traces over SSE. Each event respects the original timestamp delta divided by the chosen speed (1x / 10x / 50x / 200x / infinity). The UI streams progressive updates to chat messages and D3 panels so a cached run feels live. Solutions 1 and 2 run live by default; 2, 3, and 4 offer a dual-mode toggle in the header.

## Connecting the MCP server (Solution 1)

The backend exposes `POST /api/mcp` which proxies to the MCP JSON-RPC server. Set `CHEHAB_MCP_URL` to point at your running MCP server (default `http://127.0.0.1:8765/mcp`). Solution 1's chat handler stubs a response until the proxy is wired into the chat submit flow.
