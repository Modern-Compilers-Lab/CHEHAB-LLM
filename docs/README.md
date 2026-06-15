# CHEHAB Documentation

Code-level documentation for the systems that make the CHEHAB FHE compiler
addressable from a language model, and the HPC harness that runs its experiments:

- **[mcp-server.md](mcp-server.md)** - the CHEHAB MCP server ([mcp/](../mcp/)): a
  thin JSON-RPC layer that exposes the compiler, benchmarks, optimizers, and
  homomorphic runtime as typed Model Context Protocol tools. It does not
  reimplement the compiler; it maps each tool call onto commands and files that
  already exist in the repository.
- **[fhe-assistant.md](fhe-assistant.md)** - the Fhe-Assistant agent
  ([chehab-llm/agent/](../chehab-llm/agent/)): a PydanticAI client of that
  server. An orchestrator classifies a free-form request and dispatches it to a
  specialist, which calls MCP tools to do real work.
- **[slurm-jobs.md](slurm-jobs.md)** - the SLURM jobs system
  ([slurm_jobs/](../slurm_jobs/)): a structured shell harness for submitting,
  monitoring, and cancelling CHEHAB batch jobs on the HPC cluster (dataset
  generation, SFT/GRPO training, optimization loops, vLLM servers), with per-job
  config files and organized logging.
- **[fhe-agentic.md](fhe-agentic.md)** - the agentic FHE optimizer
  ([chehab-llm/agentic-approach/](../chehab-llm/agentic-approach/)): an
  LLM-as-optimizer that packages FHE optimization as **skills** an off-the-shelf
  coding agent (Codex, Claude, OpenCode/Kimi) loads. The agent rewrites VecLang
  expressions; a passive, standard-library Python toolbox parses, scores, and
  *proves* every candidate (random -> symbolic -> SMT) before it is accepted, and
  can run finalists end-to-end through SEAL for real runtime/noise.
- **[sft-grpo.md](sft-grpo.md)** - the SFT-GRPO training pipeline
  ([chehab-llm/sft-grpo/](../chehab-llm/sft-grpo/)): instead of prompting a frozen
  model, it *trains* a small policy (Qwen2.5-7B, 4-bit QLoRA) to rewrite VecLang
  by applying e-graph rewrite rules. Stage 0 synthesises a chain-of-thought
  corpus, Stage I does supervised fine-tuning, Stage II does GRPO reinforcement
  learning against an FHE-cost reward under a constrained Lagrangian. Soundness is
  structural - every action is a proven equational identity, so no verifier is
  needed.
- **[grpo-backend.md](grpo-backend.md)** - the GRPO serving backend
  ([grpo-backend/](../grpo-backend/)): a FastAPI service that loads the trained
  SFT-GRPO checkpoints and answers single-step (`/v1/predict`) and multi-iteration
  (`/v1/optimize`) rewrite requests over HTTP/SSE, with GPU keepalive for the HPC
  cluster. This is what puts the trained policy from
  [sft-grpo.md](sft-grpo.md) behind the web app.
- **[web-app.md](web-app.md)** - the web application ([web/](../web/)): a Next.js
  frontend plus a FastAPI backend ([web/server/](../web/server/)) that presents
  all four solutions for interactive demo and side-by-side comparison, streams
  live runs, and records a session history.

### Baseline (inherited) systems

These pre-date this thesis and are documented so the perimeter is understood; the
contribution above is the LLM-driven optimisation layer that targets them.

- **[chehab-compiler.md](chehab-compiler.md)** - the CHEHAB FHE compiler
  ([src/fheco/](../src/fheco/), [egraphs/](../egraphs/),
  [benchmarks/](../benchmarks/)): the C++ compiler core (DSL frontend, IR,
  lowering passes, SEAL/BFV backend), the Rust e-graph vectoriser, and the
  benchmark suite. The baseline that every LLM approach optimises VecLang *for*.
- **[rl-baseline.md](rl-baseline.md)** - the RL optimiser ([RL/](../RL/)): an
  earlier PPO-over-embeddings approach that picks one rewrite rule + position per
  step, with the hand-rolled `pytrs` term-rewriting engine and a synthetic
  expression generator. Predecessor in spirit to [sft-grpo.md](sft-grpo.md);
  documented as baseline (now largely legacy).

### Cross-cutting

- **[testing.md](testing.md)** - how the project is tested and how results are
  validated: the CHEHAB C++ compiler test suites
  ([tests/](../tests/)), the web application's four-layer suite (pytest API +
  Vitest unit + Playwright E2E + live integration; see
  [web/TESTING.md](../web/TESTING.md)), the correctness machinery inside each LLM
  solution (the random -> symbolic -> SMT equivalence cascade, structural
  soundness), and benchmark result validation.

> **MCP server = a typed tool surface over the compiler.
> Fhe-Assistant = an LLM client that calls that surface.**

## How the two relate

The MCP server is the only thing that touches the compiler. The agent never gets
shell access, never validates its own output structurally (the server's Pydantic
schemas do, at the tool boundary), and is never trained: it only selects and
fills typed tool calls. Any MCP-speaking client (an IDE, a script, the
Fhe-Assistant) gets the same access.

```
        free-form text
              |
              v
  +-----------------------+   classify intent -> dispatch / clarify / refuse
  |     ORCHESTRATOR      |   (owns no tools)
  +-----------------------+   chehab-llm/agent/chehab_agent/llm/orchestrator.py
              | dispatch(target, payload)
              v
  +-----------------------+   explainer | dsl_proposer | veclang_proposer
  |      SPECIALIST       |   config_proposer | veclang_optimizer
  +-----------------------+   (each with a narrow MCP tool allow-list)
              | typed MCP tool calls (JSON-RPC over stdio)
              v   pydantic_ai MCPServerStdio  (mcp_client.py)
  +-----------------------+   tools/list . tools/call . resources/read
  |   CHEHAB MCP SERVER   |   prompts/get . completion/complete
  +-----------------------+   mcp/src/server_impl/core.py
              | ChehabRunner adapter -> subprocess / file I/O
              v
  +-----------------------------------------------------------+
  |  CMake build  .  Rust e-graph  .  RL optimizer  .  SEAL HE |
  +-----------------------------------------------------------+
```

### A single request, end to end

1. The user sends a free-form message (CLI `chehab-agent` or the web
   `solutions/1-mcp` surface).
2. The **orchestrator** returns a typed `OrchestratorDecision`: `dispatch` to a
   named specialist, `clarify`, or `refuse`. See
   [fhe-assistant.md](fhe-assistant.md) section 5.
3. The host spins up the matching **specialist** with its own prompt and a narrow
   allow-list of MCP tools.
4. The specialist (or a workflow loop) issues `tools/call` requests over stdio to
   the **MCP server**, which validates arguments against the tool's `inputSchema`,
   runs the mapped command via the `ChehabRunner` adapter, and returns a typed
   result. See [mcp-server.md](mcp-server.md) sections 3-5.
5. For optimization, two loops drive the work:
   - **Loop 1** (`optimize-config`): a deterministic 7-flag compiler sweep,
     minimizing `execution_time_ms` while keeping `remaining_noise_budget` at or
     above baseline. No LLM in the measurement path.
   - **Loop 2** (`optimize-llm`): an LLM proposes VecLang rewrites, each is
     verified (parse + random testing + SMT) before being measured, and an LLM
     selector picks the winner.
   See [fhe-assistant.md](fhe-assistant.md) sections 7-9.

## The two optimization loops at a glance

| | Loop 1 (config sweep) | Loop 2 (LLM rewrites) |
|---|---|---|
| What changes | the 7 compiler flags | the VecLang expression itself |
| LLM role | none (purely metrics-driven) | propose + select (verification is non-LLM) |
| Correctness gate | preserve noise budget vs baseline | parse + 32 random trials + SMT equivalence |
| Entry point | `chehab-agent optimize-config` | `chehab-agent optimize-llm` |
| Source | [optimize_config.py](../chehab-llm/agent/chehab_agent/workflows/optimize_config.py) | [optimize_llm.py](../chehab-llm/agent/chehab_agent/workflows/optimize_llm.py) |

## Running the system

```bash
# 1. Start the MCP server over stdio (from the repo root).
cd mcp
uv sync --extra dev
uv run chehab-mcp-server --workspace-root .. --build-dir ../build --egraphs-dir ../egraphs

# 2. Point the agent at a model; it can spawn the server itself.
cd ../chehab-llm/agent
uv sync
export CHEHAB_AGENT_MODEL="anthropic:claude-opus-4-8"   # or openai:/gemini:/openrouter:/openai-compat:
export ANTHROPIC_API_KEY=...

# Loop 1 (deterministic) and Loop 2 (LLM-driven):
uv run chehab-agent optimize-config --benchmark box_blur --slot-count 4
uv run chehab-agent optimize-llm --expression '(+ (* a b) (* a c))' --max-iterations 2
```

Full configuration, CLI subcommands, and provider support are in
[fhe-assistant.md](fhe-assistant.md) section 3; transports, CLI flags, and limits
for the server are in [mcp-server.md](mcp-server.md) section 10.

## Related material

- [../mcp/README.md](../mcp/README.md) - server user guide.
- [../chehab-llm/agent/README.md](../chehab-llm/agent/README.md) and
  [../chehab-llm/agent/DESIGN.md](../chehab-llm/agent/DESIGN.md) - agent guide and
  design rationale.
- [../notebooks/verification_walkthrough.ipynb](../notebooks/verification_walkthrough.ipynb) -
  builds the random / symbolic / SMT equivalence gate (the Loop 2 correctness
  check) from scratch.
