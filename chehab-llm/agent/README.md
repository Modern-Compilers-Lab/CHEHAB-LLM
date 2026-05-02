# Fhe-Assistant

Fhe-Assistant is a multi-task language-model client for CHEHAB, the
research compiler for fully homomorphic encryption programs. It sits on
top of the [CHEHAB MCP server](../../mcp/README.md) and exposes a single
command-line entry point that dispatches free-form user requests to one
of four role-specialised sub-agents.

## What this client does

The MCP layer makes CHEHAB addressable from any client that speaks the
Model Context Protocol. The assistant uses that surface to take on
tasks that the compiler can already evaluate but that are otherwise
opaque to a non-expert user:

- explain a benchmark, a build failure, or a configuration choice;
- draft source-level code for a new benchmark;
- draft a VecLang expression for an unfamiliar workload;
- recommend compiler flag combinations for a named benchmark.

Every action ultimately resolves to a typed call against the MCP layer.
The model is never given shell access, never trusted to validate its
own output structurally, and never trained.

## Architecture

The assistant adopts an orchestrator-and-specialists pattern. A single
orchestrator agent receives the user's free-form message, classifies
the intent, and emits one of three structured outcomes:

- `dispatch` to a named specialist with a payload,
- `clarify` (return a question to the user), or
- `refuse`.

Four specialists handle dispatched work, each with a deliberately
narrow allow-list of MCP tools:

| Specialist                  | Role                                                              | Tool clusters                       |
| --------------------------- | ----------------------------------------------------------------- | ----------------------------------- |
| **Explainer**               | Q&A over the pipeline, benchmarks, and configurations             | Introspection                       |
| **DSL proposer**            | Drafts or repairs source-level code for a benchmark               | Build, Benchmark execution          |
| **VecLang proposer**        | Drafts a VecLang expression for an unfamiliar workload            | Expression-level                    |
| **Configuration proposer**  | Recommends flag combinations for a named benchmark                | Benchmark execution, Introspection  |

A separate, more elaborate optimisation specialist (a propose-verify-select
loop over a baseline VecLang expression) lives in `section_optimize_expression.tex`
and is presented in the fhe-agentic-1 chapter, where it sits next to the
agentic design as a comparison baseline.

The shared prompt corpus under `chehab_agent/prompts/shared/` keeps the
specialists in agreement on basic facts: the algebraic grammar, the
homomorphic backend's cost model, the optimisation objectives, the MCP
surface, and the source-level conventions used by the DSL proposer.

## Source layout

```
agent/
  chehab_agent/
    agent.py            entry point that constructs the orchestrator
    cli.py              chehab-agent command-line interface
    mcp_client.py       MCP client wrapper with provider quirks handled
    settings.py         configuration loaded from environment
    providers.py        model-identifier resolver (5 families)
    models.py           Pydantic types shared across the package
    llm/                role agents (orchestrator, proposer, selector, explainer)
    tools/              local helpers that wrap MCP tool calls
    workflows/          higher-level flows (optimize-config, optimize-llm)
    veclang/            local VecLang parser, evaluator, SMT, random testing
    dsl/                local DSL sanity check
    prompts/            specialist prompts and shared reference fragments
  docs/AGENT.md         design notes
  DESIGN.md             extended design rationale
  tests/                unit and live-MCP integration tests
```

## Requirements

- Python 3.10 or later and [`uv`](https://github.com/astral-sh/uv).
- A reachable CHEHAB MCP server (the `chehab-mcp-server` binary on PATH,
  or the path supplied via `CHEHAB_MCP_SERVER_CMD`).
- An API key for the chosen model provider, or a self-hosted endpoint
  that speaks an OpenAI-compatible dialect.

## Installation

```bash
cd chehab-llm/agent
uv sync
```

This installs the `chehab-agent` console script alongside the package.

## Configuration

The assistant reads its configuration from environment variables. All
fields have safe defaults; only the model and the API key are usually
worth setting explicitly.

| Variable                       | Purpose                                              | Default                          |
| ------------------------------ | ---------------------------------------------------- | -------------------------------- |
| `CHEHAB_WORKSPACE_ROOT`        | CHEHAB workspace path                                | auto-detected                    |
| `CHEHAB_BUILD_DIR`             | CMake build directory                                | `build`                          |
| `CHEHAB_EGRAPHS_DIR`           | egraph subproject directory                          | `egraphs`                        |
| `CHEHAB_AGENT_MODEL`           | model identifier (`provider:model`)                  | `anthropic:claude-opus-4-6`      |
| `CHEHAB_MCP_SERVER_CMD`        | command that launches the MCP server                 | `chehab-mcp-server`              |
| `CHEHAB_AGENT_TIMEOUT`         | per-request timeout in seconds                       | `600`                            |
| `CHEHAB_AGENT_MAX_ITERATIONS`  | iteration cap for iterative workflows                | `4`                              |
| `CHEHAB_AGENT_EXECUTION_RUNS`  | repeated-execution count for measurement variance    | `5`                              |

API keys follow the conventions of each provider (for example
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`,
`OPENROUTER_API_KEY`).

## Provider support

`CHEHAB_AGENT_MODEL` accepts a `provider:model-id` string. The resolver
maps that identifier to a configured client object; every other
component of the assistant is provider-agnostic. Five families are
supported.

| Prefix          | Use                                                                     |
| --------------- | ----------------------------------------------------------------------- |
| `anthropic:`    | Native Anthropic frontier models (default).                             |
| `openai:`       | Native OpenAI models.                                                   |
| `gemini:` / `google:` | Native Google Gemini models.                                      |
| `openrouter:`   | Aggregating gateway that fronts dozens of models behind one interface.  |
| `openai-compat:`| Self-hosted endpoints that speak an OpenAI-compatible dialect.          |

For `openai-compat:` set `CHEHAB_LLM_BASE_URL` and `CHEHAB_LLM_API_KEY`.

## Command-line usage

```bash
chehab-agent classify "what does this benchmark compute?"
chehab-agent explain --benchmark matmul
chehab-agent optimize-config --benchmark matmul --slot-count 4
chehab-agent optimize-llm --expression '(+ (* a b) (* a c))'
```

| Subcommand        | What it does                                                          |
| ----------------- | --------------------------------------------------------------------- |
| `classify`        | Single-turn intent classification through the orchestrator.           |
| `explain`         | Routes a question to the Explainer specialist.                        |
| `optimize-config` | Deterministic compiler-flag sweep on a named benchmark, no model.     |
| `optimize-llm`    | Iterative propose-verify-select loop over a baseline expression.      |
| `optimize`        | Legacy expression-level Pareto sweep retained for compatibility.      |

`optimize-config` runs without a language model in the loop. The
configuration proposer falls back to it when the user wants a
definitive answer and the search space is small enough to enumerate.

## Two complementary workflows

`optimize-config` and `optimize-llm` represent the two ends of how the
assistant engages a problem.

- The **deterministic flag sweep** generates a small grid of flag
  combinations (a coarse 2x2 sweep, a refinement around the winner, a
  one-factor-at-a-time exploration, or a full grid), evaluates each
  through the benchmark cluster of the MCP layer, and returns the best
  configuration whose remaining noise budget meets the baseline.
- The **iterative LLM loop** runs the more elaborate
  propose-verify-select workflow described in
  `section_optimize_expression.tex`. It is currently scoped to the
  fhe-agentic-1 chapter as a comparison baseline against a more
  developed agentic design.

## Development

```bash
# fast unit tests (no MCP server required)
uv run pytest tests/ -m "not live_mcp and not e2e"

# live MCP integration tests (require chehab-mcp-server on PATH)
uv run pytest tests/ -m live_mcp

# end-to-end (slow, opt-in)
uv run pytest tests/ -m e2e
```

The test suite exercises the local VecLang parser and evaluator, the
prompt-loading machinery, the MCP client wrapper, every workflow with
mocked MCP, and a small live-MCP smoke test that auto-skips when the
server is not on PATH.

## See also

- [`../../mcp/README.md`](../../mcp/README.md) for the MCP layer that
  this client talks to.
- [`DESIGN.md`](DESIGN.md) for the extended design rationale.
- [`docs/AGENT.md`](docs/AGENT.md) for design notes and worked examples.
- `chapter_fhe_assistant.tex` for the methodology chapter that
  motivates this client.
- `section_optimize_expression.tex` for the optimisation specialist
  that has been moved into the fhe-agentic-1 chapter as a comparison
  baseline.
