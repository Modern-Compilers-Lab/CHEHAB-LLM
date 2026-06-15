# CHEHAB Web Application

The web application is the team's own demonstration and comparison surface for
the four LLM-based approaches to Fully Homomorphic Encryption (FHE) code
optimization. It is a single front door that lets a visitor run, replay, and
side-by-side compare every solution — [FHE-Assistant](fhe-assistant.md) (the
PydanticAI client of the [MCP server](mcp-server.md)),
[GRPO](sft-grpo.md) (a fine-tuned rule-selection model), [FHE-Agentic](fhe-agentic.md)
(CLI coding agents driving the optimizer), and [FHE-Evolve](fhe-evolve.md) (the
LLM-driven evolutionary optimizer) — against the egraph and RL baselines, all
through one consistent UI vocabulary.

The app is a two-process system: a **Next.js 14 (App Router, TypeScript)
frontend** under [web/](../web/) and a **FastAPI backend** under
[web/server/](../web/server/). The frontend never talks to the four solution
backends directly. Instead it speaks to the FastAPI service, which is the single
integration point: it reads cached run artifacts from `results/`, streams live
agent runs over Server-Sent Events (SSE), proxies to the MCP JSON-RPC server,
proxies to the SLURM-hosted GRPO inference backend, and shells out to (or
imports in-process) the agent / evolve / provider machinery. The whole thing is
a *thesis contribution surface*, not a production product: it is filesystem-
backed, single-worker, and has no auth.

> Throughout, file paths are relative to the repository root and link from
> `docs/`. The frontend lives under [web/](../web/); the backend under
> [web/server/](../web/server/). Note that the in-repo
> [web/README.md](../web/README.md) and [web/server/README.md](../web/server/README.md)
> describe an earlier, slimmer cut of the app; this document reflects the actual
> code as checked in (history, compare, GRPO proxy, providers, and the v1/v2
> evolve plumbing all post-date those READMEs).

---

## 1. What it does, in one paragraph

A visitor lands on a home page with four solution cards and a "Compare methods"
call to action. Each solution has its own page under
[web/app/solutions/](../web/app/solutions/): solution 1 (FHE-Assistant) runs the
PydanticAI agent live over SSE — token-by-token answers, thinking deltas, MCP
tool calls, and the deterministic Loop-1/Loop-2 workflows; solution 2 (GRPO)
runs live against a proxied SLURM backend or replays cached opt-loop runs;
solutions 3 (FHE-Agentic) and 4 (FHE-Evolve) offer a dual-mode toggle — a
**live** run (a CLI provider subprocess for agentic, an in-process `FHEEvolve`
run for evolve) or **theater mode**, which replays a cached JSONL trace over SSE
at a chosen speed so a recorded run feels live. A [compare view](../web/app/compare/)
renders a per-benchmark, per-variant table sourced from a single comparison CSV
plus the GRPO opt-loop JSONs. A [history view](../web/app/history/) lists every
streamed run (each is automatically mirrored to disk) and replays it instantly
from the saved event log. The backend ([web/server/](../web/server/)) is a
FastAPI app whose routers expose cached results, SSE replay streams, live agent
streams, the MCP proxy, the GRPO proxy, and the history API; the shared
[stream.py](../web/server/stream.py) primitive drives every live SSE stream with
keepalives, cancellation, and automatic session recording, while
[agent_producer.py](../web/server/agent_producer.py) translates PydanticAI agent
events into that SSE vocabulary and the [providers/](../web/server/providers/)
package translates each CLI agent's native output into the same vocabulary, so a
single frontend stream reader renders every backend uniformly.

---

## 2. Core concepts

### 2.1 The four solution surfaces

Each LLM approach has a dedicated route under
[web/app/solutions/](../web/app/solutions/) and is documented in its own sibling
file. The web app is a *presentation layer* over them.

| # | Route | Solution | Backend it drives | Sibling doc |
|---|-------|----------|-------------------|-------------|
| 1 | [solutions/1-mcp/](../web/app/solutions/1-mcp/) | **FHE-Assistant** | The PydanticAI agent (orchestrator + specialists) over the MCP server | [fhe-assistant.md](fhe-assistant.md), [mcp-server.md](mcp-server.md) |
| 2 | [solutions/2-grpo/](../web/app/solutions/2-grpo/) | **GRPO** | The SLURM-hosted GRPO inference backend (`grpo-backend/`), proxied | [sft-grpo.md](sft-grpo.md) |
| 3 | [solutions/3-agentic/](../web/app/solutions/3-agentic/) | **FHE-Agentic** | CLI coding agents (claude / codex / opencode) as subprocesses | [fhe-agentic.md](fhe-agentic.md) |
| 4 | [solutions/4-evolve/](../web/app/solutions/4-evolve/) | **FHE-Evolve** | The `FHEEvolve` controller, imported and run in-process | [fhe-evolve.md](fhe-evolve.md), [fhe-evolve-v1-vs-v2.md](fhe-evolve-v1-vs-v2.md) |

The four solution ids — `"1-mcp"`, `"2-grpo"`, `"3-agentic"`, `"4-evolve"` — are
the canonical keys threaded through the whole stack:
`SolutionId` in [web/lib/types.ts](../web/lib/types.ts), `VALID_SOLUTIONS` in
[sessions.py](../web/server/sessions.py), and the `SOLUTION_SOURCES` table in
[config.py](../web/server/config.py).

### 2.2 Live vs theater (replay)

Solutions differ in how they produce events:

- **Solution 1** is always live: the FastAPI backend runs the PydanticAI agent
  in-process and streams its events.
- **Solution 2** offers live (proxy to the GRPO backend) or theater (replay a
  cached `opt_loop_multi.json` run).
- **Solutions 3 and 4** offer a dual-mode toggle. *Live* runs a real subprocess
  (agentic) or an in-process evolutionary run (evolve). *Theater* replays a
  cached `tool_trace.jsonl` (agentic) or `evolution_trace.jsonl` (evolve) over
  SSE, with each event delayed by the original timestamp delta divided by the
  chosen playback speed (see [replay.py](../web/server/routes/replay.py)
  `_stream_entries` and the client-side [use-replay.ts](../web/lib/hooks/use-replay.ts)).

Theater mode is the key trick that makes a thesis demo reliable: a cached run is
re-emitted as a stream so the audience sees the same progressive D3 / chat
animation a live run would show, without needing the FHE toolchain, an API key,
or the SLURM cluster online.

### 2.3 The compare view

[web/app/compare/](../web/app/compare/) renders a per-benchmark table whose
columns are every *variant* of every *method* (egraph, RL, the three FHE-Agentic
model/exec variants, the GRPO cot/no-cot/v1/v2 variants, and the FHE-Evolve
v1/v2 ablation configs). It is sourced from a single wide comparison CSV
(`results/full_comparison_2026-05-11.csv`, falling back to the legacy
`all_methods.csv`) projected by [compare.py](../web/server/routes/compare.py),
plus pre-baked egraph/RL optimized expressions and a dedicated GRPO best-per-
benchmark roll-up. The compare page is the "did the LLM approaches beat the
baselines, and by how much" surface that ties the whole thesis together.

### 2.4 The history / session model

Every *live* SSE stream is automatically mirrored to disk under
`results/sessions/{solution}/{run_id}/` as a `meta.json` plus an
`events.jsonl`. This is implemented once, in [sessions.py](../web/server/sessions.py),
and wired into the stream driver via the `record` parameter of
[stream.py](../web/server/stream.py) `stream_iter` (and a parallel tee in the
GRPO proxy). The [history view](../web/app/history/) lists these records
newest-first and can replay any of them instantly (no timing delays) by
streaming the saved events back through the same SSE pipe and the same
client-side reducer the live page used. Runs are pruned oldest-first
(`DEFAULT_RETAIN = 200` per solution) to bound disk use. The store is
filesystem-only by design: a single developer's run volume fits in a flat
directory, and the JSONL replays cleanly to the browser over the existing SSE
plumbing.

### 2.5 Streaming responses (the SSE contract)

All live interactivity rides on a single, transport-agnostic SSE event
vocabulary defined in [stream.py](../web/server/stream.py) and mirrored by the
client reader [web/lib/stream.ts](../web/lib/stream.ts). The wire is a sequence
of SSE frames (`event: <name>\ndata: <json>\n\n`), with `:` comment frames as
keepalives. The terminal frame is always exactly one `done`.

| Event | Payload | Meaning |
|-------|---------|---------|
| `start` | `{request_id, agent, [session_id, solution]}` | Stream opened. |
| `thinking` | `{delta}` | Reasoning-token delta. |
| `token` | `{delta}` | User-visible output delta. |
| `tool_call` | `{id, tool, args?, args_delta?, partial}` | Agent initiated / is streaming a tool call. |
| `tool_result` | `{id, result, error}` | Tool returned. |
| `error` | `{message, kind}` | Non-fatal, UI-visible error. |
| `done` | `{reason: completed \| cancelled \| error}` | Terminal. Exactly one per stream. |

On top of this base set, the optimize-llm workflow adds Loop-2 events
(`baseline`, `iteration_start`, `proposer_start`, `proposer_candidates`,
`candidate_proposed`, `candidate_verified`, `candidate_rejected`,
`candidate_measured`, `iteration_end`, `selection_start`, `selection`,
`result`), FHE-Evolve adds (`evolve_baseline`, `iteration`, `checkpoint`,
`evolve_result`), and providers add `provider_session` for resumable sessions.
The full union is the discriminated `AgentStreamEvent` type in
[web/lib/stream.ts](../web/lib/stream.ts).

### 2.6 The frontend <-> backend contract

The frontend is the single client; the backend is the single integration point.

- Plain JSON GET/POST for catalog data and one-shot operations:
  [web/lib/api.ts](../web/lib/api.ts) (`jsonFetch` / `postJson`) wraps every
  REST endpoint into typed functions and namespaced clients (`agentApi`,
  `grpoApi`).
- POST-based SSE for live streams: the native `EventSource` only supports GET
  with no body, so [web/lib/stream.ts](../web/lib/stream.ts) `openAgentStream`
  uses `fetch` + a manual SSE frame parser. Cancellation is dual-channel: a
  client `AbortController` closing the fetch, and a backup
  `POST /api/agent/stream/cancel?request_id=...` for buffered-proxy cases.
- GET-based SSE for theater replay: [use-replay.ts](../web/lib/hooks/use-replay.ts)
  opens the replay URL with a native reader and two-phase playback (load at max
  speed, then reveal client-side at the chosen speed).

`NEXT_PUBLIC_API_BASE` (default `http://localhost:8000`) is the one knob that
points the frontend at the backend.

---

## 3. Architecture at a glance

```
                                Browser (Next.js 14, App Router)
                  app/page.tsx · solutions/{1-mcp,2-grpo,3-agentic,4-evolve} · compare · history
                  lib/api.ts (REST)  ·  lib/stream.ts (POST-SSE)  ·  lib/hooks/use-replay (GET-SSE)
                                              │
                                              │  http://localhost:8000  (NEXT_PUBLIC_API_BASE)
                                              ▼
        ┌─────────────────────────────────────────────────────────────────────────────────┐
        │                       FastAPI backend  (web/server/main.py)                       │
        │   CORS (localhost:*)  ·  routers below  ·  /api/health                             │
        ├───────────────┬───────────────┬───────────────┬───────────────┬──────────────────┤
        │ benchmarks.py │  replay.py    │  agent.py      │ evolve_stream │  grpo.py          │
        │ compare.py    │ (theater SSE) │ (live SSE +    │ .py (live     │ (proxy +          │
        │ history.py    │               │  one-shot)     │  evolve SSE)  │  cached replay)   │
        │ mcp_proxy.py  │               │                │               │                   │
        └──────┬────────┴──────┬────────┴───────┬────────┴──────┬────────┴────────┬─────────┘
               │               │                │               │                 │
   reads results/*     reads results/*   stream.py  +  agent_producer.py     httpx proxy
   (JSON/CSV/JSONL)    (JSONL traces)    sessions.py    providers/*               │
               │               │                │               │                 │
               ▼               ▼                ▼               ▼                 ▼
        ┌────────────┐  ┌────────────┐  ┌────────────────┐ ┌────────────┐ ┌──────────────┐
        │ cached     │  │ cached     │  │ ① FHE-Assistant│ │ ④ FHE-     │ │ ② GRPO       │
        │ aggregated │  │ tool/evol  │  │  PydanticAI    │ │  Evolve    │ │  inference   │
        │ JSON/CSV   │  │ traces     │  │  agent + MCP   │ │  FHEEvolve │ │  backend     │
        │            │  │            │  │                │ │ in-process │ │ (SLURM node) │
        └────────────┘  └────────────┘  └────────────────┘ └────────────┘ └──────────────┘
                                          ③ FHE-Agentic: claude / codex / opencode CLI
                                             subprocesses (providers/*) ── normalised SSE
                                          ① also ── MCP JSON-RPC server (mcp_proxy.py)
```

Two integration *styles* coexist: the in-process style (solution 1 imports
`chehab_agent.*`; solution 4 imports `fhe_evolve`) and the out-of-process style
(solution 3 spawns CLI subprocesses; solution 2 and the MCP surface proxy over
HTTP). Both funnel into the same SSE vocabulary via
[stream.py](../web/server/stream.py).

---

## 4. Package layout

### 4.1 Frontend — app routes

App Router pages under [web/app/](../web/app/). Each solution directory carries a
`page.tsx`, a `layout.tsx` (passthrough), and a `context.tsx` (a React context
provider that owns the solution's live-stream session state; all four are
hoisted to the root via [session-providers.tsx](../web/components/layout/session-providers.tsx)
so in-flight streams survive cross-page navigation).

| Route | File | Responsibility |
|-------|------|----------------|
| `/` | [app/page.tsx](../web/app/page.tsx) | Home: hero, four solution cards, "Compare methods" CTA. Single-viewport, no scroll. |
| *(root)* | [app/layout.tsx](../web/app/layout.tsx) | Root layout: `ThemeProvider`, `SessionProviders`, `Navbar`, `Footer`, `Toaster`. |
| `/solutions` | [app/solutions/layout.tsx](../web/app/solutions/layout.tsx) | Passthrough (session state hoisted to the root). |
| `/solutions/1-mcp` | [app/solutions/1-mcp/page.tsx](../web/app/solutions/1-mcp/page.tsx) | FHE-Assistant: live chat, orchestrator routing, the four functionality forms, streaming workflow/answer. |
| `/solutions/2-grpo` | [app/solutions/2-grpo/page.tsx](../web/app/solutions/2-grpo/page.tsx) | GRPO rule-selection loop (live via proxy + theater replay), variant/version picker, per-step rule cards. |
| `/solutions/3-agentic` | [app/solutions/3-agentic/page.tsx](../web/app/solutions/3-agentic/page.tsx) | FHE-Agentic: tool-trace replay / live provider run, verification + cost-breakdown + compiler-feedback panels. |
| `/solutions/3-agentic/explorer` | [app/solutions/3-agentic/explorer/page.tsx](../web/app/solutions/3-agentic/explorer/page.tsx) | Searchable table of all agentic benchmarks for the chosen variant. |
| `/solutions/4-evolve` | [app/solutions/4-evolve/page.tsx](../web/app/solutions/4-evolve/page.tsx) | FHE-Evolve: evolution tree, convergence, MAP-Elites, islands; live (in-process) or theater. |
| `/solutions/4-evolve/dashboard` | [app/solutions/4-evolve/dashboard/page.tsx](../web/app/solutions/4-evolve/dashboard/page.tsx) | Full dashboard replacing the legacy Flask visualizer. |
| `/solutions/4-evolve/dashboard/[benchmark]` | [app/solutions/4-evolve/dashboard/[benchmark]/page.tsx](../web/app/solutions/4-evolve/dashboard/) | Per-benchmark dashboard detail. |
| `/compare` | [app/compare/page.tsx](../web/app/compare/page.tsx) | Per-benchmark, per-variant comparison across every method + baselines. |
| `/history` | [app/history/page.tsx](../web/app/history/page.tsx) | Run-history list with solution/search filters. |
| `/history/[solution]/[runId]` | [app/history/[solution]/[runId]/page.tsx](../web/app/history/) | Instant replay of one saved run. |

### 4.2 Frontend — component groups

Under [web/components/](../web/components/). The pattern is a small set of
*shared* building blocks plus *per-solution* specializations, on top of shadcn
`ui/` primitives.

| Group | Directory | What lives there |
|-------|-----------|------------------|
| `ui/` | [components/ui/](../web/components/ui/) | shadcn primitives (button, card, dialog, select, sheet, tabs, tooltip, slider, sonner, …). Generated; `components.json` configures the registry. |
| `layout/` | [components/layout/](../web/components/layout/) | `Navbar`, `Footer`, `ThemeProvider`, `ThemeToggle`, and `SessionProviders` (root hoist of all four solution contexts). |
| `shared/` | [components/shared/](../web/components/shared/) | Cross-solution building blocks: `ChatPanel`, `MetricsCard`, `PlaybackControls`, `BenchmarkSelector` / `GroupedBenchmarkSelector`, `MethodToolbar`, `ModeToggle`, `Markdown`, `ThinkBlock`, `ExpressionDisplay` / `ExpressionInput`, `StatusBadge`, `ModelPill`, `RecentRuns`, `SolutionHeader`, `EmptyState`. |
| `d3/` | [components/d3/](../web/components/d3/) | D3 v7 visualisations: `EvolutionTree`, `ConvergenceChart`, `MapElitesGrid`, `PerformanceScatter`. |
| `history/` | [components/history/](../web/components/history/) | `HistoryDrawer` (the navbar-triggered run-history sheet). |
| `solutions/1-mcp/` | [components/solutions/1-mcp/](../web/components/solutions/1-mcp/) | `CapabilityTiles`, `ConfigBanner`, `FunctionalityForm` / `FunctionalityResult`, `InterpretationCard`, `LiveBenchmarkPicker`, `McpToolCall`, `ModelSelector`, `RoutingProgress`, `StreamingAnswer`, `StreamingWorkflow`. |
| `solutions/2-grpo/` | [components/solutions/2-grpo/](../web/components/solutions/2-grpo/) | `RuleStepCard` (one TRS rewrite step), `VariantPicker`. |
| `solutions/3-agentic/` | [components/solutions/3-agentic/](../web/components/solutions/3-agentic/) | `AgentTraceInline`, `ToolCallStep`, `VerificationPanel`, `CostBreakdownPanel`, `CompilerFeedbackPanel`. |
| `solutions/4-evolve/` | [components/solutions/4-evolve/](../web/components/solutions/4-evolve/) | `EvolutionStepCard`, `IslandView`, `ProgramSidebar`, `VerificationPanel`, `VersionConfigPicker`. |

### 4.3 Frontend — lib (clients, hooks, helpers)

Under [web/lib/](../web/lib/).

| Module | Responsibility |
|--------|----------------|
| [lib/api.ts](../web/lib/api.ts) | The REST client: `API_BASE`, `jsonFetch`/`postJson`, all typed endpoint functions, the `agentApi` and `grpoApi` namespaces, `replayUrl`, `dispatchDecision` (maps an `OrchestratorDecision` to the matching specialist endpoint), and the shared TypeScript request/response interfaces. |
| [lib/stream.ts](../web/lib/stream.ts) | POST-based SSE reader (`openAgentStream`), the `AgentStreamEvent` discriminated union, the SSE frame parser, and `cancelAgentStream`. |
| [lib/types.ts](../web/lib/types.ts) | Core data models: `SolutionId`, `BenchmarkResult`, `EvolutionSummary`, `TraceSummary`, `EvolutionTraceEntry`, `AgenticToolTraceEntry`, `ChatMessage`, `ReplayMode`/`ReplayState`. |
| [lib/history.ts](../web/lib/history.ts) | Typed client for `/api/history` (list / get / delete / `streamSavedEvents`) plus presentation helpers (`solutionLabel`, `formatRelativeTime`, `previewLabel`, `summaryLine`). |
| [lib/history-replay.ts](../web/lib/history-replay.ts) | A single generic reducer that folds the union of saved SSE events back into a `ChatMessage[]` timeline (so saved runs render in the same `ChatPanel` the live page used). |
| [lib/veclang.ts](../web/lib/veclang.ts) | A small VecLang S-expression tokenizer/parser used by the syntax highlighter. |
| [lib/format.ts](../web/lib/format.ts) | `formatNumber`, `formatDuration`, `formatDelta` (signed delta with good/bad colouring). |
| [lib/openrouter-models.ts](../web/lib/openrouter-models.ts) | Curated OpenRouter model catalog for the FHE-Assistant model picker. |
| [lib/utils.ts](../web/lib/utils.ts) | `cn` (clsx + tailwind-merge). |
| [lib/hooks/use-agent-stream.ts](../web/lib/hooks/use-agent-stream.ts) | Drives one live agent SSE stream; exposes `answer`/`thinking`/`toolCalls` buffers + status + `stop()`, throttled via `requestAnimationFrame`. |
| [lib/hooks/use-evolve-stream.ts](../web/lib/hooks/use-evolve-stream.ts) | Drives the live FHE-Evolve stream; normalises `iteration`/`checkpoint`/`evolve_result` into the `CheckpointData` shape the D3 components consume. |
| [lib/hooks/use-replay.ts](../web/lib/hooks/use-replay.ts) | Two-phase theater replay (load-at-max-speed, then client-side reveal); `SPEED_OPTIONS` 1/5/10/50. |
| [lib/hooks/use-benchmarks.ts](../web/lib/hooks/use-benchmarks.ts) | Loads the per-solution benchmark list (variant-aware for 3-agentic). |
| [lib/hooks/use-d3.ts](../web/lib/hooks/use-d3.ts) | Thin `useRef` + `useEffect` lifecycle wrapper for an imperative D3 render function. |
| [lib/hooks/use-typewriter.ts](../web/lib/hooks/use-typewriter.ts) | Paces displayed text toward a target at a constant char rate so clumpy token bursts read smoothly. |

### 4.4 Backend — modules

Under [web/server/](../web/server/). FastAPI app + routers + the streaming core +
the provider adapters.

| Module | Responsibility |
|--------|----------------|
| [server/main.py](../web/server/main.py) | The FastAPI app: loads `web/.env`, configures permissive localhost CORS, mounts all eight routers, exposes `GET /api/health`. |
| [server/config.py](../web/server/config.py) | The single source of truth for where cached results live: `WORKSPACE_ROOT`, `RESULTS_DIR`, the `SOLUTION_SOURCES` table (agentic variants, evolve v1/v2 aggregated + raw trees per ablation config, baselines), `MCP_SERVER_URL`. |
| [server/stream.py](../web/server/stream.py) | The SSE primitive: `StreamRegistry` (cancel-by-request-id), `sse_event`/`sse_keepalive` formatting, and `stream_iter` (lifecycle, keepalive, cancellation, error→`done` conversion, optional history recording). |
| [server/agent_producer.py](../web/server/agent_producer.py) | `run_agent_stream`: drives one PydanticAI `agent.iter()` run and translates its events (text/thinking deltas, tool calls, tool results) into `(event_name, payload)` SSE tuples; manages an MCP toolset context for the run. |
| [server/sessions.py](../web/server/sessions.py) | Persistent run history: `SessionRecorder` tees every streamed event to `results/sessions/{solution}/{run_id}/`, plus list/get/read/delete/`prune_oldest`. |
| [server/routes/benchmarks.py](../web/server/routes/benchmarks.py) | Cached catalog: `/api/benchmarks` (grouped by solution, agentic-variant aware), `/api/results/{solution}[/{benchmark}]` (version/config/variant scoped), `/api/agentic/variants`. |
| [server/routes/replay.py](../web/server/routes/replay.py) | Theater SSE: `/api/replay/3-agentic/{bench}` and `/api/replay/4-evolve/{bench}` (+ `/summary`, `/checkpoint`, `/benchmarks`, `/configs`); parses native JSONL traces or synthesizes them from codex/kimi stderr logs. |
| [server/routes/agent.py](../web/server/routes/agent.py) | FHE-Assistant surface: one-shot endpoints (`generate-dsl`, `verify-veclang`, `optimize-config`, `optimize-llm`, `classify`, `explain`, `interpret`, `run-agentic`, `status`) and the live SSE endpoints (`stream/explain`, `stream/optimize-llm`, `stream/run-agentic`, `stream/resume-agentic`, `stream/cancel`, `stream/status`, `stream/providers`). |
| [server/routes/evolve_stream.py](../web/server/routes/evolve_stream.py) | Live FHE-Evolve: `POST /api/evolve/stream` runs `FHEEvolve` in-process (v1 or v2) and tails its trace/checkpoint/log sidecars into SSE; `GET /api/evolve/active` reports the single in-flight run. |
| [server/routes/grpo.py](../web/server/routes/grpo.py) | GRPO proxy: forwards JSON + SSE to the SLURM-hosted backend, and serves cached opt-loop runs + HE metrics for theater mode. |
| [server/routes/history.py](../web/server/routes/history.py) | History API: list / get / delete runs, and replay a saved run's events as instant SSE. |
| [server/routes/compare.py](../web/server/routes/compare.py) | Compare page data: projects the wide comparison CSV into per-benchmark per-variant rows; `/api/compare/all` and `/api/compare/grpo`. |
| [server/routes/mcp_proxy.py](../web/server/routes/mcp_proxy.py) | `POST /api/mcp`: thin JSON-RPC proxy to the MCP server at `MCP_SERVER_URL`. |
| [server/routes/_evolve_checkpoint.py](../web/server/routes/_evolve_checkpoint.py) | Turns a `checkpoint_*` dir into the `CheckpointData` payload (nodes + edges + archive) the D3 components consume; `find_latest_checkpoint_dir`. |
| [server/routes/_evolve_tail.py](../web/server/routes/_evolve_tail.py) | File-based progress plumbing for live evolve: `tail_jsonl`, `watch_checkpoints`, and `LogQueueHandler` (logger → asyncio queue). |
| [server/providers/base.py](../web/server/providers/base.py) | The `ProviderAdapter` protocol + shared dataclasses (`ProviderContext`, `SpawnedProcess`, `ModelInfo`); `AdapterUnavailable` / `UnknownProviderError`. |
| [server/providers/registry.py](../web/server/providers/registry.py) | Adapter registry: `register_adapter`, `get_adapter`, `list_adapters`. |
| [server/providers/runner.py](../web/server/providers/runner.py) | `run_provider_stream`: spawns a provider subprocess, pumps stdout/stderr through the adapter's line parsers into SSE tuples, handles cancel (SIGTERM→SIGKILL) and a root-drop preexec for Docker. |
| [server/providers/claude_adapter.py](../web/server/providers/claude_adapter.py) | Claude Code CLI adapter (`claude -p --output-format stream-json`); attaches the chehab MCP server; supports `--resume`. |
| [server/providers/codex_adapter.py](../web/server/providers/codex_adapter.py) | OpenAI Codex CLI adapter (`codex exec --json`); supports `exec resume`. |
| [server/providers/opencode_adapter.py](../web/server/providers/opencode_adapter.py) | OpenCode CLI adapter (`opencode run --format json`); supports `--session`. |

---

## 5. The frontend in detail

### 5.1 Routing & shell

The root layout [app/layout.tsx](../web/app/layout.tsx) wires `next-themes`
(`ThemeProvider`, default light), the hoisted `SessionProviders`, the sticky
`Navbar`, the `Footer`, and a `sonner` `Toaster`. The
[Navbar](../web/components/layout/navbar.tsx) is client-side: it links the four
solution names, conditionally surfaces the "FHE-Evolve Dashboard" link when on a
4-evolve route, links Compare, and mounts the `HistoryDrawer`. Crucially, the
four solution session providers are hoisted from per-route layouts up to the
root via [session-providers.tsx](../web/components/layout/session-providers.tsx)
so a live stream is not aborted when the user navigates to `/compare` or
`/history` mid-run.

### 5.2 The shared chat + metrics vocabulary

All four solutions render their conversation through one `ChatMessage` shape
([lib/types.ts](../web/lib/types.ts)) and one `ChatPanel`
([components/shared/chat-panel.tsx](../web/components/shared/chat-panel.tsx)).
A `ChatMessage` carries a role (`user`/`assistant`/`system`/`tool`), text
content, an optional `think` reasoning trace, an optional `render` React node
(for rich panels that replace the plain bubble), and a `pending` flag. This is
why the history replay reducer ([lib/history-replay.ts](../web/lib/history-replay.ts))
can fold *any* solution's saved event stream back into a faithful timeline with a
single generic function.

### 5.3 Live agent streaming on the client

[lib/hooks/use-agent-stream.ts](../web/lib/hooks/use-agent-stream.ts) is the
general live-stream hook. It opens an `openAgentStream` POST-SSE connection,
accumulates `token` deltas into an `answer` buffer, `thinking` deltas into a
`thinking` buffer, and `tool_call`/`tool_result` into a `toolCalls` list, then
flushes those refs into React state on a `requestAnimationFrame` tick so token
bursts cannot exceed the screen refresh rate. `stop()` aborts the fetch *and*
posts the backup cancel. [use-evolve-stream.ts](../web/lib/hooks/use-evolve-stream.ts)
is the specialised variant for FHE-Evolve: it consumes `iteration`,
`checkpoint`, `evolve_baseline`, `thinking`, and `evolve_result`, maintaining an
incrementally-built node/edge map (synthesising nodes from iteration entries,
then replacing them wholesale when a canonical `checkpoint` snapshot arrives) and
a convergence curve keyed on `combined_score`, again rAF-throttled.

### 5.4 Theater replay on the client

[lib/hooks/use-replay.ts](../web/lib/hooks/use-replay.ts) implements two-phase
playback: phase 1 opens the GET-SSE replay URL ([api.ts](../web/lib/api.ts)
`replayUrl`) at maximum speed and collects every entry; phase 2 drives a
client-side timer that reveals entries one-by-one at the user-chosen speed
(`SPEED_OPTIONS = [1, 5, 10, 50]`), so speed changes, seek, step, and restart all
work without touching the network again. This is what powers the
`PlaybackControls` on solutions 3 and 4.

### 5.5 D3 visualisations

[components/d3/](../web/components/d3/) holds the four imperative D3 v7 charts,
each built on [use-d3.ts](../web/lib/hooks/use-d3.ts) (a ref + effect that runs
the render function on dependency change):

- **`EvolutionTree`** — a force-directed parent→child lineage graph coloured by
  island (`d3.schemeCategory10`), with selection and a configurable colour
  metric.
- **`ConvergenceChart`** — best-score-over-iterations line chart with an optional
  "best at" marker.
- **`MapElitesGrid`** — the MAP-Elites archive binned on two axes (default
  `raw_mul_depth` × `raw_total_ops`), coloured by `combined_score`.
- **`PerformanceScatter`** — per-program scatter on a chosen metric with island
  colouring and highlight/selection.

They consume the `CheckpointData` shape (`{archive, nodes, edges}`) that both the
live evolve hook and the backend checkpoint builder produce, so the same charts
render live runs and theater replays identically.

### 5.6 Solution 1 (FHE-Assistant) specifics

The page mounts a model picker (`openrouter-models.ts` catalog), the four
functionality forms (DSL generation, VecLang verification, compiler-config
sweep, expression rewrite), an orchestrator routing progress indicator, and the
streaming workflow/answer renderers. The intended onboarding flow is:
`agentApi.classify(message)` returns an `OrchestratorDecision`, and
`dispatchDecision` ([api.ts](../web/lib/api.ts)) forwards a `dispatch` decision
to the matching specialist endpoint (explain / generate-dsl / optimize-llm /
optimize-config), while `clarify` / `refuse` branches surface the rationale. The
`interpret` endpoint produces a short natural-language headline above a raw tool
result. (See [fhe-assistant.md](fhe-assistant.md) for the agent itself.)

### 5.7 Solution 2 (GRPO), 3 (FHE-Agentic), 4 (FHE-Evolve) specifics

- **GRPO** renders per-step `RuleStepCard`s (one TRS rewrite: rule, target,
  direction, expr before/after, cost delta, optional `<think>`), with a
  variant/version picker. Live mode streams from the proxied backend; theater
  mode replays a cached opt-loop run.
- **FHE-Agentic** renders the agent's tool trace inline (`ToolCallStep` /
  `AgentTraceInline`), a `VerificationPanel` (parse + random + SMT), a
  `CostBreakdownPanel`, and a `CompilerFeedbackPanel`. A model dropdown +
  with-exec/no-exec pill selects among the six variants; the explorer sub-route
  is a searchable table of all benchmarks for the chosen variant.
- **FHE-Evolve** renders the `EvolutionTree`, `ConvergenceChart`, `MapElitesGrid`,
  `IslandView`, and a `ProgramSidebar`, with a `VersionConfigPicker` for v1 vs v2
  and the v2 ablation config (c3…c7). Live mode runs the optimizer in-process;
  the dashboard sub-route is the full visualiser that replaces the legacy Flask
  tool.

---

## 6. The backend API in detail

### 6.1 App assembly and CORS

[main.py](../web/server/main.py) loads `web/.env` *before* importing routers (so
module-level `CHEHAB_*` reads see the values), then mounts the eight routers and
a health endpoint. CORS uses `allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+"`
with credentials — i.e. any localhost port is allowed, which suits local dev
where the frontend port varies.

### 6.2 Cached catalog endpoints ([benchmarks.py](../web/server/routes/benchmarks.py))

`GET /api/benchmarks` returns benchmarks grouped by solution id. For
`3-agentic`, an `agentic_variant` query parameter scopes the list to one of six
variants (regex-validated). Agentic results are read either from an aggregated
JSON list or, more commonly, from a per-benchmark `agent.json` under the
variant's `logs_dir` (LFS-pointer files that fail JSON parse are skipped).
`GET /api/results/{solution}/{benchmark}` and `GET /api/results/{solution}` are
the single / bulk fetches, version-/config-/variant-scoped via query params (the
`_aggregated_path` resolver tries `aggregated_<version>_<config>`, then
`aggregated_<version>`, then `aggregated`). `GET /api/agentic/variants` returns
only the variants that actually have data on disk in this deployment, each
flagged with whether a (native or synthesizable) trace exists.

### 6.3 Theater replay ([replay.py](../web/server/routes/replay.py))

`GET /api/replay/3-agentic/{benchmark}?speed=&min_delay_ms=&variant=` finds the
trace via `_find_agentic_trace` (native `tool_trace.jsonl`, or a synthetic trace
parsed from `stderr.log` for codex/kimi) and streams it via
`sse-starlette`'s `EventSourceResponse`. `GET /api/replay/4-evolve/{benchmark}`
locates the run dir under the chosen `(version, config)` source roots
(`_find_evolve_raw`), reads `evolution_trace.jsonl`, and streams it; companion
endpoints serve the summary (`evolution_summary.json`), the latest checkpoint
graph (`build_checkpoint_payload`), the cached benchmark list, and the v2 config
list. `_stream_entries` is the pacing core: it computes a per-entry delay as the
original timestamp delta divided by `speed` (clamped to `[min_delay, 5s]`) and
yields `trace` events plus a terminal `done`.

The codex/kimi stderr parsers (`_parse_codex_stderr`, `_parse_kimi_stderr`) are
notable: codex and kimi do not emit a structured JSONL trace, so their readable
stderr logs (narrative + exec sections; ANSI-stripped session/skill/command
markers) are parsed into synthetic tool-trace entries so they can still play in
theater.

### 6.4 Live FHE-Assistant ([agent.py](../web/server/routes/agent.py))

This router exposes both one-shot and streaming surfaces. One-shot endpoints
mostly shell out to the `chehab-agent` CLI (preferring the installed console
script, falling back to `python -m chehab_agent.cli` with a `PYTHONPATH` that
prepends `chehab-llm/agent` and `mcp/src`), writing the result to a temp JSON via
`--out` and reading it back: `generate-dsl`, `optimize-config`, `optimize-llm`,
`classify`, `explain`. `verify-veclang` runs a small inline script;
`run-agentic` shells out to `scripts/run_agentic_fhe_benchmarks.py`; `interpret`
runs a tiny in-process PydanticAI summarizer; `status` reports dependency /
API-key readiness so the UI can warn early. The streaming endpoints
(`stream/explain`, `stream/optimize-llm`) run the agent / Loop-2 workflow
*in-process* and stream via [stream.py](../web/server/stream.py): explain uses
[agent_producer.py](../web/server/agent_producer.py) `run_agent_stream` with the
MCP toolset attached and emits the token/thinking/tool family; optimize-llm
bridges the workflow's `event_hook` through an `asyncio.Queue` and emits the
Loop-2 workflow events. Both record to history (solution `1-mcp`).

`_build_env` aliases `OPENAI_API_KEY` from `OPENROUTER_API_KEY` when only the
latter is set, since the OpenAI SDK (used by fhe-evolve and routed providers)
insists on `OPENAI_API_KEY` being present.

### 6.5 Live FHE-Agentic via providers ([agent.py](../web/server/routes/agent.py) + [providers/](../web/server/providers/))

`POST /api/agent/stream/run-agentic` resolves a provider adapter
(`get_adapter`), loads/format a prompt template, resolves the expression (from
the request or the benchmark dataset file), builds a `ProviderContext`, and runs
[runner.py](../web/server/providers/runner.py) `run_provider_stream` inside
`stream_iter`. The runner spawns the CLI subprocess, concurrently pumps stdout
and stderr through the adapter's `parse_stdout_line` / `parse_stderr_line` into
SSE tuples, emits a `tool_call` announcing the spawn, classifies a non-zero exit
into a transient vs permanent `error`, and on success emits the result file
content as a sentinel-prefixed token. `POST /api/agent/stream/resume-agentic`
continues a prior provider session by `thread_id` (claude / codex / opencode
only). Each adapter normalises its CLI's native stream (claude's
`stream-json` NDJSON, codex's `exec --json` JSONL, opencode's `run --format
json`) into the same vocabulary, so the frontend renders all providers with one
component. Records to history (solution `3-agentic`).

### 6.6 Live FHE-Evolve ([evolve_stream.py](../web/server/routes/evolve_stream.py))

`POST /api/evolve/stream` runs the actual `FHEEvolve` controller in-process. It
is heavily defensive because fhe-evolve was built as a CLI, not a library:

- **Single concurrent run** — an `asyncio.Semaphore(1)` (`409` if busy);
  `GET /api/evolve/active` reports the in-flight run.
- **Version isolation** — v1 and v2 each ship a top-level `fhe_evolve` package
  that cannot coexist on `sys.path`; `_load_fhe_evolve` pops cached `fhe_evolve*`
  modules and swaps `sys.path` per run (safe under the semaphore).
- **v2 config merge** — v2 ablation YAMLs are sparse overlays on
  `default_config.yaml`; `_resolve_v2_config` deep-merges them to a flat config
  (otherwise `llm.models` is empty and `LLMEnsemble` refuses to start).
- **Signal guarding** — `FHEEvolve.run()` registers SIGINT/SIGTERM handlers that
  would hijack uvicorn shutdown, so `signal.signal` is monkey-patched to swallow
  those for the run's duration.
- **File-based progress** — fhe-evolve has no callback surface, so three sidecar
  tasks ([_evolve_tail.py](../web/server/routes/_evolve_tail.py)) tail
  `evolution_trace.jsonl` (→ `iteration`), watch `checkpoints/` (→ `checkpoint`),
  and pipe the `fhe_evolve` logger into a queue (→ `thinking`), merged into one
  SSE feed. Heavy trace fields (prompts, full code) are stripped before
  emission. On `keep_output=True` and success, the run is promoted to
  `results/fhe_evolve_live/` so theater can replay it later; otherwise the temp
  dir is removed.

Per-run feature toggles (reflection, stagnation diagnosis, breakthrough
guidance, skill memory) are applied to the loaded config — meaningful for v2,
silently no-op for v1. Records to history (solution `4-evolve`).

### 6.7 GRPO proxy ([grpo.py](../web/server/routes/grpo.py))

GRPO inference is served by a separate FastAPI process (`grpo-backend/`),
typically on an HPC compute node. The proxy resolves the backend URL from
`CHEHAB_GRPO_URL`, then a `.server_info` file written by the SLURM launcher, then
`http://127.0.0.1:8100`. It forwards JSON (`/status`, `/variants`, `/models`,
`/predict`, `/optimize`) with an optional bearer token, and forwards SSE
byte-for-byte for `/predict/stream` and `/optimize/stream` while *teeing* the
frames into a `SessionRecorder` (so live GRPO runs land in history too). For
theater it serves cached opt-loop runs from `results/grpo/<dir>/opt_loop_multi.json`
(keyed by `(version, kind)`) plus HE-execution metrics pulled from a comparison
CSV. (See [sft-grpo.md](sft-grpo.md) for the model.)

### 6.8 The MCP proxy ([mcp_proxy.py](../web/server/routes/mcp_proxy.py))

`POST /api/mcp` forwards a JSON-RPC body to `MCP_SERVER_URL`
(`CHEHAB_MCP_URL`, default `http://127.0.0.1:8765/mcp`) and returns the JSON
response, mapping upstream HTTP failures to `502`. This is the thin path for any
UI surface that wants to call the MCP server directly. (See
[mcp-server.md](mcp-server.md).)

### 6.9 The streaming primitive ([stream.py](../web/server/stream.py))

`stream_iter` is the heart of every live stream. It registers a cancel handle,
optionally starts a `SessionRecorder`, emits `start`, then drives the producer
with a single persistent "next event" task reused across keepalive ticks (so a
keepalive never cancels the producer mid-yield). It emits `:` keepalive frames on
a 15s cadence, checks both the cancel registry and `is_client_disconnected()`
between events, converts a crashing producer into an `error` + terminal `done`
(rather than an ugly socket reset), records every event to history when a
`record` is supplied, and always ends with exactly one `done`. The
`StreamRegistry` is in-process (single worker) and keyed by `request_id`; the
docstring notes the swap point for a Redis backend in a multi-worker
deployment.

### 6.10 Session recording ([sessions.py](../web/server/sessions.py))

A `SessionRecorder` writes `meta.json` at start (so a run is discoverable even
if the process dies mid-stream), appends each event to `events.jsonl`, maintains
a small bounded `summary` from terminal events (`result`, `evolve_result`,
`selection`, `baseline`, `provider_result`, `provider_session`), and rewrites
`meta.json` on finalize with the final status. All filesystem I/O hops to a
thread to avoid blocking the event loop. `prune_oldest` keeps at most
`DEFAULT_RETAIN = 200` runs per solution.

---

## 7. Request flows, end to end

**A live FHE-Assistant explain.** The page calls
`openAgentStream({path: "/api/agent/stream/explain", body})`
([stream.ts](../web/lib/stream.ts)). The route builds the explainer agent + MCP
toolset, wraps `run_agent_stream` ([agent_producer.py](../web/server/agent_producer.py))
as the producer, and hands it to `stream_iter` with a `RecordRequest`. The
backend emits `start`, then `thinking` / `token` / `tool_call` / `tool_result`
frames as the agent runs, then `done`. The client's `use-agent-stream` hook
folds those into `answer`/`thinking`/`toolCalls` buffers (rAF-throttled) and the
page renders them in `ChatPanel`. Every frame is also appended to
`results/sessions/1-mcp/{run_id}/events.jsonl`.

**A theater FHE-Evolve replay.** The page (via `use-replay`) opens
`GET /api/replay/4-evolve/{bench}?version=v2&config=c3&speed=50`. The route
finds the run dir, reads `evolution_trace.jsonl`, and `_stream_entries` emits one
`trace` event per iteration paced by the timestamp deltas / speed. The client
collects all entries, then reveals them at the chosen speed, driving the
`EvolutionTree` / `ConvergenceChart` / `MapElitesGrid` as if live.

**A compare-page render.** The page fetches `getAllResults` and
`/api/compare/all` ([compare.py](../web/server/routes/compare.py)), which reads
the wide CSV, maps each `variant` to a `(method_id, variant_label)`, and groups
rows by benchmark with the egraph/RL expressions attached; the page renders a
per-benchmark winner row across every method variant.

**A history replay.** The history page fetches `/api/history` for the list, then
`streamSavedEvents` ([history.ts](../web/lib/history.ts)) opens
`/api/history/{solution}/{run_id}/events`, which re-emits the saved `events.jsonl`
as instant SSE; the page feeds them through `history-replay.ts`'s reducer back
into the same `ChatPanel`.

---

## 8. Configuration and environment

### 8.1 Frontend

| Variable | Read by | Purpose | Default |
|----------|---------|---------|---------|
| `NEXT_PUBLIC_API_BASE` | [lib/api.ts](../web/lib/api.ts), [lib/stream.ts](../web/lib/stream.ts) | Backend base URL | `http://localhost:8000` |

[next.config.mjs](../web/next.config.mjs) sets `output: 'standalone'` for the
Docker runtime. [tailwind.config.ts](../web/tailwind.config.ts) is the standard
shadcn/HSL-variable Tailwind config (class dark mode, `tailwindcss-animate`).
[components.json](../web/components.json) configures the shadcn registry (style
`base-nova`, `neutral` base color, `@/components` / `@/lib` aliases, lucide
icons, RSC + TSX).

### 8.2 Backend

The backend reads `web/.env` (loaded by [main.py](../web/server/main.py) via
`python-dotenv`, non-overriding). The most load-bearing variables:

| Variable | Read by | Purpose | Default |
|----------|---------|---------|---------|
| `CHEHAB_ROOT` | [config.py](../web/server/config.py) | Workspace root (where `results/` lives) | repo root (two levels above `server/`) |
| `CHEHAB_MCP_URL` | [config.py](../web/server/config.py) | MCP JSON-RPC upstream for `/api/mcp` | `http://127.0.0.1:8765/mcp` |
| `CHEHAB_GRPO_URL` | [grpo.py](../web/server/routes/grpo.py) | GRPO backend URL (else `.server_info`, else localhost:8100) | resolved |
| `CHEHAB_GRPO_TOKEN` | [grpo.py](../web/server/routes/grpo.py) | Optional bearer token for the GRPO backend | unset |
| `CHEHAB_AGENT_MODEL` | the agent CLI / [agent.py](../web/server/routes/agent.py) `status` | Default model id (`provider:model`) | `openrouter:qwen/qwen3-235b-a22b-2507` |
| `CHEHAB_BUILD_DIR` | the agent / MCP subprocesses | CMake build dir (`build` on Windows, `build-linux` from WSL) | `build` |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `GEMINI_API_KEY` / `OPENROUTER_API_KEY` / `CHEHAB_LLM_API_KEY` | [agent.py](../web/server/routes/agent.py) | Any one enables the live LLM surfaces (checked by `_has_llm_api_key`) | unset |

`SOLUTION_SOURCES` in [config.py](../web/server/config.py) is the static map from
solution (and, for evolve, version + ablation config; for agentic, variant) to
the on-disk results paths. It encodes the six agentic variants (each with a
`logs_dir`, model id, exec mode, and native/synthetic trace source), the evolve
v1 single tree plus the v2 per-config aggregated JSONs and raw run-tree roots
(c3…c7, c45), and the egraph/RL baseline CSV. Several of these paths point at
Git-LFS-tracked artifacts that must be checked out (`git lfs checkout`) for the
data to materialise.

---

## 9. Build, run, and deploy

### 9.1 Frontend

[web/package.json](../web/package.json) declares the standard Next.js scripts:

| Script | Command | Purpose |
|--------|---------|---------|
| `dev` | `next dev` | Local dev server (the in-repo README suggests `--turbo --port 3021`). |
| `build` | `next build` | Production build (standalone output). |
| `start` | `next start` | Serve a production build. |
| `lint` | `next lint` | ESLint. |

Key dependencies: `next` 14.2, `react` 18, `d3` 7 (+ `@types/d3`),
`react-markdown` + `remark-gfm` + `rehype-highlight` + `highlight.js` (markdown +
code rendering), `next-themes`, `sonner` (toasts), `cmdk` (command palette),
`lucide-react` (icons), `class-variance-authority` / `clsx` / `tailwind-merge` /
`tailwindcss-animate` (styling), and the shadcn/`@base-ui` primitives.

### 9.2 Backend

[web/server/requirements.txt](../web/server/requirements.txt) is minimal:
`fastapi`, `uvicorn[standard]`, `pydantic` 2, `httpx`, `sse-starlette`,
`python-dotenv`. (PydanticAI, z3, the agent package, and `fhe_evolve` are *not*
pinned here — the live surfaces import them at runtime from the surrounding
monorepo via `PYTHONPATH`, and degrade to a clear error event when absent.)
Run it with `uvicorn server.main:app` from the `web/` directory.

### 9.3 Docker

[web/Dockerfile](../web/Dockerfile) builds only the **frontend**: a two-stage
`node:20-alpine` image (`npm ci` + `npm run build`, then a minimal runner copying
`.next/standalone` + `.next/static`), serving Next's standalone `server.js` on
port 3000. The FastAPI backend is run separately (it needs filesystem access to
the monorepo's `results/` tree, the agent and `fhe_evolve` packages, the MCP /
GRPO upstreams, and the provider CLIs — none of which are in the frontend
image). The `scripts/` directory ([web/scripts/](../web/scripts/)) holds helper
shell scripts for WSL-based backend startup and copying IO examples.

---

## 10. Testing

The web application has an automated test suite across four layers. Full
instructions are in [web/TESTING.md](../web/TESTING.md); the per-run results
table is [web/server/tests/TEST_REPORT.md](../web/server/tests/TEST_REPORT.md).

| Layer | Tool | Location | Count | Covers |
|-------|------|----------|------:|--------|
| Backend API | pytest + httpx | [web/server/tests/](../web/server/tests/) | 43 | every FastAPI endpoint: reads, SSE replay, error/validation cases, plus live LLM/MCP/GRPO (the 3 `live`-marked tests are skipped unless `RUN_LIVE=1`) |
| Frontend unit | Vitest | [web/lib/](../web/lib/), [web/components/ui/](../web/components/ui/) | 36 | pure helpers (`format`, `veclang`, `api` URL builders) + a component render |
| E2E | Playwright | [web/e2e/](../web/e2e/) | 10 | a real browser loads the home page + all seven routes + the 404 page |
| Live integration | pytest (`live`) | [test_live_integration.py](../web/server/tests/test_live_integration.py) | 3 | real classify (LLM), GRPO predict, evolve status; off by default |

The backend and E2E suites run against the live Docker stack
(`docker compose up -d`); the Vitest suite needs nothing running. Each run
writes machine-readable reports (`test_report.json`, `vitest-report.json`,
`playwright-report.json`) and a human-readable `TEST_REPORT.md`.

Scope boundary: the suite verifies the web layer (API contracts, frontend
helpers, that every page renders) and the live wiring to the backends. It does
not deep-test interactive flows (driving a full replay or a live evolution run
to completion) or visual/CSS correctness, and it does not re-verify the four LLM
algorithms' internal correctness, those carry their own guarantees (the
random -> symbolic -> SMT equivalence cascade, GRPO's structural soundness) and
are covered in [testing.md](testing.md).

---

## 11. Design invariants

1. **One backend, one client.** The frontend never talks to a solution backend
   directly. Every interaction — cached read, live run, MCP call, GRPO inference
   — goes through the FastAPI service, which is the single integration boundary.
2. **One SSE vocabulary for everything.** In-process agents
   ([agent_producer.py](../web/server/agent_producer.py)), CLI subprocesses
   ([providers/](../web/server/providers/)), the in-process evolve run, the GRPO
   proxy, and theater replays all normalise to the same event set defined in
   [stream.py](../web/server/stream.py) / [stream.ts](../web/lib/stream.ts), so a
   single client reader and a single `ChatPanel` render every solution.
3. **Live and theater are interchangeable to the UI.** Because a cached run is
   re-emitted as a stream, the same D3 panels and chat reducer drive a live run
   and a replayed one — the demo never depends on the FHE toolchain, an API key,
   or the cluster being online.
4. **Every live run is recorded.** History capture is wired once into
   `stream_iter`; any new streaming route gets persistence and instant replay for
   free by passing a `RecordRequest`.
5. **Streams always terminate cleanly.** `stream_iter` converts producer crashes
   and disconnects into an `error` + a single terminal `done`, and supports
   dual-channel cancellation (client abort + cancel-by-request-id); a missing
   `done` is the client's signal of an anomalous close.
6. **Cached-source resolution is centralised and fail-closed.** All result paths
   live in `SOLUTION_SOURCES` ([config.py](../web/server/config.py)); missing
   files and LFS-pointer artifacts degrade to empty lists / `404`s rather than
   serving stale or partial data.
7. **The app is single-developer infrastructure.** Single FastAPI worker, an
   in-process stream registry, a single concurrent evolve run, filesystem-only
   history, and no auth — appropriate for a thesis demo surface, and explicitly
   flagged at each seam where a production deployment would need Redis / a real
   store.
