# Chehab agent — design and operations

A single, provider-agnostic agent that helps users drive the Chehab FHE
compiler. This doc covers **what it is, how it's built, why it's built that
way, how it wires into the website, and how to run and extend it.** Read
top-to-bottom for onboarding; jump to the [Architecture](#architecture)
section for the quick map.

Related references:

- [DESIGN.md](../DESIGN.md) — low-level per-module notes
- [../chehab_agent/prompts/](../chehab_agent/prompts/) — the prompts
  themselves (canonical; read these before editing behaviour)
- [../../../mcp/](../../../mcp/) — the shared MCP server surface
- [../../../web/](../../../web/) — Next.js website + FastAPI backend
- [../../../README.md](../../../README.md) — top-level Chehab project

---

## 1. What this agent does

Given a user turn (from the website chat, the CLI, or a Python caller),
the agent decides which of five specialised roles should handle it and
dispatches:

| Role | Handles | Tool surface |
| --- | --- | --- |
| `explainer` | conceptual Q&A, onboarding, "how do I run X", "what is Y" | read-only MCP: `project_details`, `list_benchmarks`, `get_benchmark_source`, `list_optimization_options`, `collect_diagnostics`, `symbol_lookup`, `veclang_parse_check`, **`read_repo_file`**, **`grep`** |
| `dsl_proposer` | generate or repair a C++/fheco benchmark source file | none at generation; verdict from `chehab.compile_benchmark` |
| `veclang_proposer` | generate equivalent VecLang S-expression rewrites, one batch | none; caller runs verifier |
| `config_proposer` | recommend a short list of 7-flag compiler configurations | none; caller runs `chehab.compile_benchmark` + `build_he` + `run_he` |
| `veclang_optimizer` | full expression-optimization loop (`method` ∈ egraph / rl / llm / mixed / auto) | `chehab.egraph_optimize`, `chehab.rl_optimize`, `chehab.run_veclang_expression_repeated`, `chehab.veclang_parse_check` |

Every side effect goes through a `chehab.*` MCP tool. No agent has shell,
filesystem, or arbitrary Python exec. Repo file access is via the
narrow `chehab.read_repo_file` and `chehab.grep` tools — typed, bounded,
auditable.

---

## 2. Architecture

### Big picture

```
          ┌───────────────────────────────────────────────────┐
          │                    User                           │
          └──────────────────────┬────────────────────────────┘
                                 │ (chat / API / CLI)
                                 ▼
          ┌───────────────────────────────────────────────────┐
          │  Host preprocessor (web backend or CLI)            │
          │  - cheap local validators (parse, name lookup)     │
          │  - optional: short-circuit pure-lookup requests    │
          └──────────────────────┬────────────────────────────┘
                                 │
                                 ▼
          ┌───────────────────────────────────────────────────┐
          │          Orchestrator  (agent_system.md)           │
          │  - single entry point, NO tools                    │
          │  - outputs OrchestratorDecision (dispatch/clarify/ │
          │    refuse)                                         │
          └──────────────────────┬────────────────────────────┘
                                 │ dispatch
       ┌─────────────┬───────────┼────────────┬───────────────┐
       ▼             ▼           ▼            ▼               ▼
  ┌─────────┐  ┌──────────┐  ┌────────┐  ┌──────────┐  ┌─────────────┐
  │explainer│  │dsl_      │  │veclang_│  │config_   │  │veclang_     │
  │         │  │proposer  │  │proposer│  │proposer  │  │optimizer    │
  │read-only│  │(+repair) │  │(+repair│  │          │  │(loop 2;     │
  │MCP      │  │          │  │ agent) │  │          │  │ method:     │
  │         │  │          │  │        │  │          │  │ egraph/rl/  │
  │         │  │          │  │        │  │          │  │ llm/mixed)  │
  └─────────┘  └──────────┘  └────────┘  └──────────┘  └─────────────┘
                                  │                          │
                                  └──────── MCP stdio ───────┘
                                             │
                                             ▼
                                    ┌─────────────────┐
                                    │ chehab-mcp-     │
                                    │ server (20      │
                                    │ tools, incl.    │
                                    │ new read_repo_  │
                                    │ file + grep)    │
                                    └─────────────────┘
```

One-layer hierarchy. No specialist-to-specialist edges. Multi-step user
flows (explain, then optimize) happen across multiple user turns — the
host chains them, not the agents.

### Roles and prompts

Every role has a dedicated system prompt under
[prompts/](../chehab_agent/prompts/). Every prompt pulls from a set of
**shared reference blocks** in [prompts/shared/](../chehab_agent/prompts/shared/),
via an `{{include: shared/<name>}}` directive resolved at load time. This
is the consistency backbone — grammar, cost model, objectives, and tool
surface are defined once.

```
prompts/
├── agent_system.md             # orchestrator (single entry point)
├── explainer_system.md
├── dsl_proposer_system.md      # + dsl_repair_system.md
├── veclang_proposer_system.md  # + veclang_repair_system.md
├── config_proposer_system.md
├── selector_system.md          # used inside veclang_optimizer loop
├── shared/
│   ├── veclang_grammar.md      # canonical grammar (mirrors veclang.rs)
│   ├── cost_model.md           # SEAL BFV weights table
│   ├── objectives.md           # two objectives + tie-break
│   ├── verification_stack.md   # parse → random → SMT
│   ├── mcp_surface.md          # complete chehab.* tool catalogue
│   └── dsl_surface.md          # C++/fheco conventions (DSL agents only)
└── fragments/
    ├── iteration_history.md
    ├── top_candidates.md
    ├── previous_attempt.md
    ├── mode_context_{exploration,exploitation}.md
    ├── breakthrough_guidance.md
    └── rejection_reason.md
```

The fragments compose into the VecLang proposer prompt across multi-round
optimization runs (fhe-evolve-style).

### Python layout

```
chehab_agent/
├── agent.py              # build_agent(): thin alias over build_orchestrator_agent
├── cli.py                # chehab-agent CLI (5 subcommands)
├── settings.py, providers.py, mcp_client.py
├── models.py             # typed Pydantic domain models
├── prompts/              # (above)
├── veclang/              # pure-Python grammar, eval, random testing, SMT, obj metrics
├── dsl/                  # pure-Python DSL precheck
├── tools/                # MCP-backed tools + pure helpers used by workflows
├── llm/
│   ├── orchestrator.py   # single entry point
│   ├── explainer.py      # MCP-attached, markdown Q&A
│   ├── dsl_proposer.py   # create + repair
│   ├── proposer.py       # VecLang rewriter
│   ├── selector.py       # agentic final-candidate picker
│   └── config_proposer.py
└── workflows/
    ├── optimize_config.py    # Loop 1: deterministic compiler-flag sweep
    ├── optimize_llm.py       # Loop 2: LLM propose → verify → measure → select
    └── optimize_expression.py
```

---

## 3. Design choices — the "why"

### Hub-and-spoke, not a graph

The topology is one orchestrator, five leaf specialists, no
specialist-to-specialist edges. This buys:

1. **Auditability.** Every user turn has one routing decision, logged as
   a typed `OrchestratorDecision`. Misroutes are visible in one place.
2. **Strict per-specialist output contracts.** Each specialist emits a
   narrow JSON shape the host validates. A flat mega-agent or
   free-graph design makes per-task discipline much harder.
3. **Bounded tool surface per intent.** Selector doesn't need MCP.
   Proposer doesn't need MCP. Only explainer and optimizer do. Handing
   every node every tool (the graph default) is both a prompt-tax and a
   safety cost.

**Why not pydantic-graph / LangGraph?** Graph frameworks pay off when
nodes share mutable state across many hops, need pause/resume, or have
fanout-with-join semantics. None of that is true today:

- Each user turn is one hop (classify → one specialist → return).
- Loop 2's `propose → verify → select` pipeline is genuinely
  graph-shaped but is already ~250 lines of readable Python in
  [`workflows/optimize_llm.py`](../chehab_agent/workflows/optimize_llm.py).
  Wrapping it in graph nodes adds a dependency and zero capability.
- Loop 1 is pure grid iteration, no branching.

**When to switch.** Concrete triggers: (a) multi-day runs with
resume-from-crash; (b) parallel fanout (ensemble of proposers from
multiple models with join); (c) stakeholder-facing visualisation of the
control flow. Until then, graphs are overhead, not capability.

### MCP-only, no shell / FS / Python exec

- **Blast radius.** Prompt-injected user content (a malicious spec, a
  crafted S-expression) cannot reach arbitrary code. Worst case is a
  bad dispatch, which the specialist rejects.
- **Reproducibility.** Typed MCP tools have stable schemas and
  structured outputs. Shell strings in / strings out would make
  replayable traces and cross-machine behaviour much harder.
- **Prompt discipline.** The system prompts enumerate the tool surface
  completely. Adding shell would force a fuzzy "which commands are OK"
  rule that LLMs violate routinely.

What the MCP surface already covers: list benchmarks, read benchmark
sources, enumerate the config space, look up symbols, parse-check
VecLang. What was missing (now added, see §4): arbitrary repo file
reads, repo-wide regex grep.

### Orchestrator has no MCP tools

Giving the orchestrator tools ("to understand intent better") is a real
temptation but the wrong lever:

- LLMs are bad at "call this tool only sometimes." Once tools are
  attached, the orchestrator calls them defensively on every turn —
  adding latency + cost to every user interaction, including Q&A and
  refusals that don't need validation.
- A prompt-injected user message becomes a tool-call vector.
- The classifier stops being pure, so dispatch caching breaks.
- Specialists already validate their payloads; duplicating that work
  in the orchestrator is not a net win.

The better lever for the same outcome ("validate before dispatch") is
**host-side preprocessing**: the web backend (or CLI harness) runs
cheap deterministic checks on the user turn *before* it reaches the
orchestrator. Gains: reject-path latency drops from seconds to
milliseconds, LLM cost on noisy input is zero, and the orchestrator
stays pure.

### Single entry point = orchestrator

Previous iteration split "router" and "top-level agent". Merged: the
orchestrator IS the single entry point. One prompt
([agent_system.md](../chehab_agent/prompts/agent_system.md)), one
module ([llm/orchestrator.py](../chehab_agent/llm/orchestrator.py)),
one CLI subcommand (`classify`), one HTTP endpoint
(`POST /api/agent/classify`).

### Optimizer method is a user-facing choice

Users may name which optimizer to run — `egraph`, `rl`, `llm`,
`mixed`, or `auto`. The orchestrator maps user wording to the
`veclang_optimizer` payload's `method` field; the host dispatches
accordingly:

| `method` | Host behavior |
| --- | --- |
| `"egraph"` | one-shot `chehab.egraph_optimize`, return its output |
| `"rl"` | one-shot `chehab.rl_optimize` |
| `"llm"` | full Loop 2 (propose → verify → select) |
| `"mixed"` | Loop 2 with egraph and RL outputs seeded into pool |
| `"auto"` | host default, typically egraph first |

---

## 4. MCP tool surface (20 tools)

The agent package does not reimplement compile / vectorize / execute
logic — every such step goes through the shared MCP server. Full list
in [../chehab_agent/prompts/shared/mcp_surface.md](../chehab_agent/prompts/shared/mcp_surface.md).

### New in this design pass

Two gap-closing tools were added to cover repo-wide reading and
searching without opening shell access:

#### `chehab.read_repo_file`

Read any file under `workspace_root`, bounded by `max_bytes`.

- Arguments: `relative_path` (required), `max_bytes` (default 64 KiB,
  hard cap 512 KiB).
- Path validation: absolute paths rejected, drive letters rejected,
  `..` segments rejected, resolved path must remain inside
  `workspace_root` (defense-in-depth against symlink escapes).
- Output: `relative_path`, `content`, `size_bytes`, `truncated`,
  `absolute_path`.
- Read-only, destructive=False, open_world=False.

#### `chehab.grep`

Regex search across repo source files.

- Arguments: `pattern` (Python regex), `path` (optional subdir),
  `case_sensitive`, `limit` (default 50, cap 200), `context_lines`
  (0-5), `include_glob` (fnmatch pattern).
- Default roots when no `path` given: `src/`, `benchmarks/`,
  `egraphs/`, `mcp/src/` (same as `symbol_lookup`).
- Output: list of `{path, line_number, line, before[], after[]}` with
  per-line truncation at 512 chars. `has_more: true` when the result
  set was capped.
- Read-only, destructive=False, open_world=False.

Tests live in [../../../mcp/tests/test_mcp_gap_tools.py](../../../mcp/tests/test_mcp_gap_tools.py)
and cover: bounded read, truncation, traversal rejection, missing file;
match finding, include_glob filter, limit + has_more, context lines,
path-traversal rejection, bad-regex rejection.

---

## 5. Verification layers

Every VecLang candidate passes through a stack before it reaches HE
execution:

| Layer | Catches | Cost | Verdict |
| --- | --- | --- | --- |
| Local parse (`chehab_agent.veclang.parser`) | unknown head, bad arity, non-literal rotation amount | µs | structural |
| `chehab.veclang_parse_check` | drift from Rust grammar | ~1 ms | structural |
| Random testing | coarse inequivalence on concrete int inputs | <10 ms for 32 trials | disproof-only |
| SMT over Z (`chehab_agent.veclang.smt`, Z3) | subtle inequivalence; **proves** equivalence | <100 ms typical | proof or counterexample |
| Objective metrics | static cost + depth | µs | informational |

Layering fails fast on obvious garbage (µs) while still providing
mathematical certainty (SMT) on the survivors. SMT is encoded over ℤ;
this is strictly stronger than BFV's ℤ/q for *equivalence* claims.

---

## 6. Loop 1 — compiler-parameter sweep

Deterministic grid sweep over the 7 compiler flags
(`optimization_method`, `vectorize_code`, `slot_count`, `window`,
`call_quantifier`, `cse`, `const_folding`). No LLM involvement — this
is where the config_proposer's *recommendations* get run to produce
measured winners.

Flow (see [workflows/optimize_config.py](../chehab_agent/workflows/optimize_config.py)):

```
baseline = run(benchmark, baseline_config)
for cfg in propose_configs(strategy, slot_count):
    if cfg already evaluated: skip
    evaluated.append(run(benchmark, cfg))
best = pick_best(evaluated)  # lex: time then budget then static metrics
return (baseline, best, evaluated)
```

Strategies: `stage_a` (4 configs: `optimization_method × vectorize_code`),
`stage_b` (expands top-k with toggles), `ofat` (one-factor-at-a-time),
`full` (Cartesian).

Partial-failure tolerant: a config that fails to compile or run is
recorded with an `error` and skipped — the sweep continues. No LLM,
fully reproducible up to HE-execution noise.

---

## 7. Loop 2 — LLM-driven expression optimization

Agentic rewriter for a VecLang expression. See
[workflows/optimize_llm.py](../chehab_agent/workflows/optimize_llm.py).

```
baseline_objective = compute_objective_metrics(expression)
baseline_execution = chehab.run_veclang_expression_repeated(expression)

for iteration in 0..max_iterations:
    candidates = proposer.run(expression,
                              objective=baseline_objective,
                              execution=baseline_execution,
                              notes=iteration_notes(prior_results))

    for c in candidates[:max_candidates_per_iteration]:
        verified = verify_candidate(expression, c)   # parse + random + SMT
        if not verified.all_layers_ok(): rejected.append(verified); continue
        if params.measure_execution:
            verified.execution = chehab.run_veclang_expression_repeated(c)
        verified_candidates.append(verified)

# Agentic selection, bounds-checked
if verified_candidates:
    selection = selector.run(baseline, verified_candidates)
    chosen = coerce_to_known(selection, baseline, verified_candidates)
else:
    chosen = baseline
return LLMOptimizationResult(...)
```

Selection is the LLM's call, not Pareto-hardcoded — the trade-off
between time and noise budget depends on downstream constraints the
selector's prompt is the only layer that sees. Bounds check:
`choice_index` must be 0..N and `chosen_expression` must match one we
evaluated, else fall back to baseline.

**Graceful degradation:** proposer crash → break with what's verified
so far; selector crash → return baseline; per-candidate MCP failure →
record `execution_error`, let the selector see it.

---

## 8. End-to-end: website integration

The agent is wired into the Next.js website via a FastAPI backend.
Every endpoint runs the CLI as a subprocess so the backend stays
stateless.

### HTTP surface ([web/server/routes/agent.py](../../../web/server/routes/agent.py))

| Endpoint | Purpose | Timeout |
| --- | --- | --- |
| `GET  /api/agent/status` | preflight: which providers / deps are available | n/a |
| `GET  /api/agent/list-benchmarks` | enumerable benchmarks | n/a |
| `POST /api/agent/classify` | **orchestrator single turn** (new) | 120 s |
| `POST /api/agent/explain` | **explainer Q&A** (new) | 300 s |
| `POST /api/agent/generate-dsl` | compile a benchmark (DSL verification) | 900 s |
| `POST /api/agent/verify-veclang` | local parse of a pasted expression | 120 s |
| `POST /api/agent/optimize-config` | Loop 1 sweep | 1800 s |
| `POST /api/agent/optimize-llm` | Loop 2 LLM-driven optimize | 1800 s |
| `POST /api/agent/run-agentic` / `run-evolve` | sibling pipelines | 1800–7200 s |

### Typed client ([web/lib/api.ts](../../../web/lib/api.ts))

```typescript
const cls = await agentApi.classify(userMessage);
if (cls.status === "ok" && cls.decision) {
  switch (cls.decision.decision) {
    case "dispatch":
      // Forward to the named specialist endpoint.
      const result = await dispatchDecision(cls.decision);
      break;
    case "clarify":
      showToUser(cls.decision.question);  // ask the user
      break;
    case "refuse":
      showToUser(cls.decision.rationale); // out-of-scope
      break;
  }
}
```

`dispatchDecision()` maps `OrchestratorDecision.target` to the matching
specialist endpoint: explainer → `explain`, dsl_proposer →
`generate-dsl`, veclang_optimizer → `optimize-llm`, config_proposer →
`optimize-config`, veclang_proposer → `optimize-llm` (rewrite-only path
is currently sugar on Loop 2).

### Turn lifecycle

```
user types                       user sees
───────                          ─────────
"optimize (+ (* a b) (* a c))"   ┐
            │                     │
            ▼                     │
   POST /api/agent/classify       │
            │                     │
            ▼                     │
   orchestrator (single LLM       │
   call, ~1-3 s)                  │
            │                     │
            ▼                     │
   OrchestratorDecision:          │
     decision: dispatch           │
     target:   veclang_optimizer  │
     payload:  { method: "auto",  │
                 expression:      │
                 "(+ (* a b)      │
                   (* a c))" }    │
            │                     │
            ▼                     │
   dispatchDecision()             │
            │                     │
            ▼                     │
   POST /api/agent/optimize-llm   │
            │                     │
            ▼                     │
   Loop 2 runs; measured          │
   metrics returned               │
                                  │
                                  └── chosen expression + rationale
```

For `clarify` / `refuse` no second call happens; the UI shows the
orchestrator's `question` / `rationale` directly.

---

## 9. Provider-agnostic model routing

Model strings are prefix-scoped. Default: `anthropic:claude-opus-4-6`.

| Prefix | Example | Notes |
| --- | --- | --- |
| `anthropic:` | `anthropic:claude-opus-4-6` | default |
| `openai:` | `openai:gpt-4o` | OPENAI_API_KEY |
| `gemini:` / `google:` | `gemini:gemini-1.5-pro` | aliased to `google-gla:` |
| `openrouter:` | via OPENAI_API_KEY alias | see web route's `_build_env` |

Order of precedence: CLI `--model` → `CHEHAB_AGENT_MODEL` env → `Settings.model` →
hard default.

All agents use `defer_model_check=True` so construction never contacts
the provider — unit tests `agent.override(model=TestModel(...))`, CLI
`--help` works with no key set.

---

## 10. CLI reference

```
chehab-agent <command> [flags]

optimize           Legacy expression-level Pareto + egraph + RL workflow
optimize-config    Loop 1: compiler-parameter sweep
optimize-llm       Loop 2: LLM propose + verify + pick
classify           Single orchestrator turn (JSON decision out)
explain            Explainer Q&A (markdown out)
```

Classify examples:

```bash
$ chehab-agent classify --message "Optimize (+ (* a b) (* a c)) with the egraph"
{
  "decision": "dispatch",
  "target": "veclang_optimizer",
  "payload": {
    "baseline_expression": "(+ (* a b) (* a c))",
    "method": "egraph",
    ...
  },
  "question": null,
  "rationale": "Explicit egraph optimize on a concrete expression."
}

$ chehab-agent explain --question "What does optimization_method=1 do?"
{
  "answer": "`optimization_method=1` runs the RL optimizer ..."
}
```

---

## 11. Testing

```
chehab-llm/agent/tests/    128 tests
  - pure-Python units           (parser, evaluator, SMT, metrics, grids)
  - PydanticAI TestModel units  (proposer, selector, router)
  - live MCP stdio              (handshake, verify_veclang, grammar drift)
  - mock-MCP workflow units     (Loop 1 + Loop 2 end-to-end)
  - E2E real HE                 (opt-in, ~10 min)

mcp/tests/                  ~60 tests
  - schema roundtrip
  - stdio framing (NDJSON + Content-Length auto-detect)
  - process spawning
  - HTTP transport
  - gap tools (incl. 11 new for read_repo_file + grep)
```

Run the fast suite:

```bash
cd chehab-llm/agent
python -m pytest --ignore=tests/test_optimize_e2e.py -q

cd ../../mcp
python -m pytest tests/ -q
```

---

## 12. Operations

### Install

```bash
# MCP server (in project root)
cd mcp && pip install -e .

# Agent (Python 3.12 recommended)
cd chehab-llm/agent
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install -e ".[dev]"

# Optional: SMT layer
VIRTUAL_ENV=$PWD/.venv uv pip install z3-solver

# Web backend
cd ../../web/server
uv sync
```

### Environment

```bash
# Provider (at least one)
export ANTHROPIC_API_KEY=sk-ant-...
# export OPENAI_API_KEY=sk-...
# export OPENROUTER_API_KEY=sk-or-...

# Optional overrides
export CHEHAB_WORKSPACE_ROOT=/abs/path/to/chehab
export CHEHAB_AGENT_MODEL=anthropic:claude-opus-4-6
export CHEHAB_AGENT_TIMEOUT=600
```

### Run the website end-to-end

```bash
# Terminal 1: backend
cd web/server
uvicorn server.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: frontend
cd web
npm install
npm run dev
# → http://localhost:3000
```

The website calls `/api/agent/classify` → dispatches → renders. The
backend shells out to `chehab-agent` (or `python -m chehab_agent.cli`
as a fallback) and returns the JSON.

---

## 13. Extending

### Adding an agent role

1. Write `prompts/<role>_system.md` using the shared includes
   (`{{include: shared/veclang_grammar}}`, etc.).
2. Add the typed output model + `build_<role>_agent()` in
   `llm/<role>.py`.
3. Add the role to `SpecialistName` in
   [llm/orchestrator.py](../chehab_agent/llm/orchestrator.py) and add
   a payload shape + worked example in
   [agent_system.md](../chehab_agent/prompts/agent_system.md).
4. Add a CLI subcommand in `cli.py` + a web endpoint in
   `web/server/routes/agent.py` + a client function in
   `web/lib/api.ts`.
5. Extend `dispatchDecision()` in `api.ts` to forward to the new
   endpoint.

### Adding an MCP tool

1. Schema models in `mcp/src/schema_models/args.py` and `outputs.py`;
   add both to `__all__`.
2. Implementation in `mcp/src/adapter/chehab_runner_impl/` (pick the
   right mixin).
3. Register in `mcp/src/server_impl/tool_registry.py` with correct
   `read_only` / `destructive` / `open_world` flags.
4. Add a test in `mcp/tests/`.
5. Document in `prompts/shared/mcp_surface.md` so every agent sees
   the new tool in its prompt.

### Adding a shared reference block

1. Create `prompts/shared/<name>.md`. Keep it focused — one concept
   per file.
2. Include it from each prompt that needs it via
   `{{include: shared/<name>}}`.
3. Update [AGENT.md](#architecture) to list the new block in the
   prompts tree.

---

## 14. Real-time streaming (SSE)

The website streams agent output **token-by-token** rather than waiting
for full completion. Three independent data streams are surfaced to the
UI so the user can see reasoning, tool calls, and the final answer as
separate concerns:

| UI panel | SSE event | Source inside PydanticAI |
| --- | --- | --- |
| Answer (user-visible) | `token` | `PartDeltaEvent(TextPartDelta)` |
| Reasoning (collapsible) | `thinking` | `PartDeltaEvent(ThinkingPartDelta)` |
| Tool trace | `tool_call` / `tool_result` | `FunctionToolCallEvent` / `FunctionToolResultEvent` |

Lifecycle: every stream begins with a `start` event (carrying the
`request_id`) and ends with exactly one `done` event whose `reason` is
`completed`, `cancelled`, or `error`. Keepalive comment frames (`: ping`)
flow every 15 seconds so intermediate proxies don't close idle streams.

### Wire protocol

Server-Sent Events over `POST` (native `EventSource` can't send bodies,
so the client parses SSE framing from a `fetch()` response manually).
Choice rationale: SSE is purpose-built for server-push streams with
named event types, auto-reconnect, works through proxies, and cancels
cleanly via `AbortController`. WebSocket would be overkill (we don't
need client→server messages mid-stream); raw HTTP chunked lacks the
event-type multiplexing we need.

Example stream:

```
event: start
data: {"request_id":"abc-123","agent":"explainer"}

event: thinking
data: {"delta":"Let me check the benchmarks list..."}

event: tool_call
data: {"id":"t1","tool":"chehab.list_benchmarks","args":{},"partial":false}

event: tool_result
data: {"id":"t1","result":{"benchmarks":["box_blur","..."]},"error":null}

event: token
data: {"delta":"The available benchmarks are: "}

event: token
data: {"delta":"box_blur, "}

event: done
data: {"reason":"completed"}
```

### Cancellation

Two channels, used together:

1. **Client `AbortController`** (primary) closes the `fetch()`. The
   server-side generator sees `request.is_disconnected()` on its next
   poll and exits the `agent.iter()` context, which propagates
   cancellation into the provider connection.
2. **`POST /api/agent/stream/cancel?request_id=<id>`** (backup) sets a
   flag in the in-process `StreamRegistry` that the generator checks
   between events. Used when a buffered proxy delays the client
   disconnect.

The UI fires both when the user clicks Stop: belt-and-suspenders at
zero cost.

### Backend endpoints

| Endpoint | Purpose | Timeout |
| --- | --- | --- |
| `POST /api/agent/stream/explain` | Streaming explainer Q&A | long-running, keepalive-guarded |
| `POST /api/agent/stream/cancel?request_id=...` | Explicit cancel backup | 5 s |
| `GET  /api/agent/stream/status` | Debug: list active streams | — |

Non-streaming endpoints (`/api/agent/explain`, `/classify`,
`/optimize-*`) remain available and keep their subprocess-based
implementation. Streaming requires direct imports of `chehab_agent` in
the web process (stdio subprocess can't carry token-level events
cheaply); `_ensure_agent_on_path()` handles the sys.path wiring.

### Client integration

The `useAgentStream()` hook in
[web/lib/hooks/use-agent-stream.ts](../../../web/lib/hooks/use-agent-stream.ts)
exposes buffered, throttled state:

```ts
const stream = useAgentStream();

// Start
stream.start("/api/agent/stream/explain", { question: "..." });

// Observe
stream.status        // "idle" | "connecting" | "thinking" | "streaming" | "completed" | "cancelled" | "error"
stream.answer        // token-appended text
stream.thinking      // reasoning text (may be empty for non-Claude providers)
stream.toolCalls     // list of {id, tool, args, result, status}
stream.errorMessage  // non-null on "error"

// Cancel
stream.stop();
```

**Throttling.** Tokens accumulate into refs; a `requestAnimationFrame`
tick flushes them into React state. React renders are therefore capped
at screen refresh rate (~60 Hz) regardless of token arrival rate, so
fast bursts don't cause dropped frames or jank. No tokens are lost -
refs carry the authoritative buffer.

**Three panels.** The
[StreamingAnswer](../../../web/components/solutions/1-mcp/streaming-answer.tsx)
component renders (from top to bottom):

- a status strip with a live pill (`connecting` / `thinking` /
  `streaming` / `completed` / `cancelled` / `error`) and a Stop button
  visible only while active;
- a Tool calls card listing each call with its status, args, and
  result (or error);
- a collapsible Reasoning block (shown only when any thinking deltas
  arrived);
- an Answer card with the user-visible text and a blinking cursor
  during active streaming.

The free-form chat input also uses streaming: natural-language
questions go `POST /classify → dispatch → POST /stream/explain` for the
explainer branch, so the user sees the orchestrator decision and then
tokens arrive live.

### Robustness properties

- **No token loss on slow consumers.** Tokens accumulate into refs; a
  slow component re-render just means one rAF flush carries more
  content - no event dropped.
- **No stream leaks on crash.** The registry has a GC pass on every
  register that drops handles older than 30 minutes; `finally` blocks
  in `stream_iter` always release the registry entry and close the
  producer.
- **No socket resets on provider error.** Producer exceptions become
  an `error` SSE event followed by `done{reason:"error"}`, not a raw
  disconnect.
- **Keepalive through idle proxies.** `: ping\n\n` every 15 s so
  cloud load balancers with 30-60 s idle timeouts don't close the
  stream mid-generation.
- **Back-compat.** Non-streaming endpoints untouched. Callers that
  don't care about tokens (CLI, tests, batch jobs) keep their JSON
  contract.

### Not yet streamed (follow-ups)

- `optimize-llm` (Loop 2) — wraps a workflow (proposer → verify →
  measure → select), not a single LLM call. Needs a richer event
  schema with iteration boundaries (`iteration_start`,
  `candidate_verified`, etc.). Current batch endpoint still works;
  streaming is additive.
- `classify` — short structured output; streaming adds little UX
  value over the existing ~1-2 s batch call.

---

## 15. Known limits

- **No compiler-flag sweeps inside Loop 2.** The VecLang runtime
  hardcodes `vectorize_code=1, window=0, call_quantifier=1, cse=1,
  const_folding=1, optimization_method=egraph` inside
  `run_veclang_expression_repeated`. Loop 1 covers those knobs for
  named benchmarks; Loop 2 covers rewrites. They are complementary
  but not yet chained in a single top-level workflow.
- **SMT is over ℤ, not ℤ/q.** Stronger for *equivalence* claims, but
  noise-budget predictions remain the authority of live HE execution.
- **Proposer has no self-repair loop.** Rejected candidates get a
  next-iteration note but no targeted retry against their specific
  verdict. The `veclang_repair_system.md` prompt exists and the
  module scaffolding is there; wiring it into the Loop 2 workflow is
  a follow-up.
- **Selector is stateless per call.** For multi-expression campaigns,
  consumers thread history via `extra_notes`.
- **Non-Claude providers not yet exercised.** OpenAI/Gemini paths are
  in the provider resolver and tests, but the system prompts have
  been tuned on Claude Opus. Drift on other providers is expected
  and fixable via provider-specific overrides.

---

## 16. Glossary

- **VecLang** — Chehab's S-expression IR for FHE computation. Canonical
  grammar in [egraphs/src/veclang.rs](../../../egraphs/src/veclang.rs),
  mirrored in the prompt's shared block.
- **fheco DSL** — the C++ EDSL benchmarks are written in. Lower-level
  than VecLang; compiler input.
- **SEAL BFV** — the homomorphic encryption scheme Chehab targets.
  Drives the cost-model weights.
- **Loop 1** — deterministic compiler-flag sweep for a named benchmark.
- **Loop 2** — LLM-driven expression-rewrite loop (propose → verify →
  measure → select).
- **Specialist** — one of the five downstream agents the orchestrator
  dispatches to.
- **Orchestrator** — the single entry-point classifier that routes the
  user's turn.

---

## 17. File inventory (authoritative)

- Prompts: [../chehab_agent/prompts/](../chehab_agent/prompts/)
- LLM agents: [../chehab_agent/llm/](../chehab_agent/llm/)
- Workflows: [../chehab_agent/workflows/](../chehab_agent/workflows/)
- MCP server: [../../../mcp/](../../../mcp/)
- Web backend: [../../../web/server/routes/agent.py](../../../web/server/routes/agent.py)
- Web client: [../../../web/lib/api.ts](../../../web/lib/api.ts)
- SSE primitive: [../../../web/server/stream.py](../../../web/server/stream.py)
- PydanticAI → SSE bridge: [../../../web/server/agent_producer.py](../../../web/server/agent_producer.py)
- Client SSE parser: [../../../web/lib/stream.ts](../../../web/lib/stream.ts)
- Streaming hook: [../../../web/lib/hooks/use-agent-stream.ts](../../../web/lib/hooks/use-agent-stream.ts)
- Streaming UI: [../../../web/components/solutions/1-mcp/streaming-answer.tsx](../../../web/components/solutions/1-mcp/streaming-answer.tsx)
- This doc: [AGENT.md](AGENT.md)
- Per-module details: [../DESIGN.md](../DESIGN.md)
