# agentic-pytrs

Provider-agnostic **agentic FHE optimizer** built on top of the PyTRS term-rewriting engine and **Pydantic AI**.

The package exposes the rewrite engine as typed agent tools so any LLM supported by Pydantic AI (OpenAI, Groq, Ollama, Anthropic, Google, etc.) can drive the optimization loop. The model is selected entirely by a single identifier string — no provider-specific code paths in this repo.

## Layout

```
agentic-pytrs/
├── pyproject.toml             # uv-managed project (no build target)
├── requirements.txt           # runtime deps (kept for non-uv installs)
│
├── agent.py                   # build_agent() / run_agent() factory
├── pydantic_ai_tools.py       # PyTRSDeps + 6 typed agent tools
│
├── # Core PyTRS engine (no LLM dependency)
├── expr.py                    # AST classes
├── parser.py                  # S-expression parser
├── pattern.py                 # Pattern matching
├── engine.py                  # Rewrite engine
├── rules.py                   # Rule loader
├── serializer.py              # AST <-> string
├── cost.py                    # FHE cost metrics
├── util.py                    # Eval helpers
├── veclang.py                 # VecLang ops
│
└── rules.txt, validation.txt, main.py, trs_example.py
```

## Install uv

If `uv` is not yet on your PATH:

**Linux / WSL / macOS:**

```bash
# Option A: official installer (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# Option B: pip (works inside conda base)
pip install uv

# Option C: snap (Ubuntu)
sudo snap install astral-uv --classic
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# or: pip install uv
```

Verify: `uv --version`.

## Setup

**WSL / Linux / macOS (bash):**

```bash
cd /mnt/d/chehab/chehab-llm/agentic-pytrs   # adjust on Linux/macOS
uv venv
uv pip install -r requirements.txt
uv pip install 'pydantic-ai-slim[groq]'     # add provider extras as needed
```

**Windows (PowerShell):**

```powershell
cd D:\chehab\chehab-llm\agentic-pytrs
uv venv
uv pip install -r requirements.txt
uv pip install "pydantic-ai-slim[groq]"
```

`pyproject.toml` declares optional extras (`groq`, `openai`, `anthropic`, `ollama`, `all`) for `uv sync` workflows; pick only what you need.

## Available Tools

Registered on the agent via `register_tools(agent)`:

| Tool                        | Purpose                                            |
| --------------------------- | -------------------------------------------------- |
| `fhe_expression_analyzer`   | Parse + cost an expression                         |
| `rule_match_finder`         | List applicable rewrite rules                      |
| `optimization_step`         | Apply one rule, report cost delta + semantic check |
| `fhe_expression_comparator` | Compare two expressions                            |
| `fhe_expression_validator`  | Validate VecLang syntax                            |
| `veclang_rewriter`          | Apply a chosen rule at a chosen match index        |

## Running with Groq

**WSL / Linux / macOS (bash):**

```bash
export GROQ_API_KEY='gsk_...'
export AGENTIC_PYTRS_MODEL='groq:moonshotai/kimi-k2-instruct'

uv run python -c "import asyncio; from agent import run_agent; print(asyncio.run(run_agent('(Vec (+ (* in_0_0 in_0_1) in_0_2) (+ (* in_1_0 in_1_1) in_1_2))')))"
```

**Windows (PowerShell):**

```powershell
$env:GROQ_API_KEY = "gsk_..."
$env:AGENTIC_PYTRS_MODEL = "groq:moonshotai/kimi-k2-instruct"

uv run python -c "import asyncio; from agent import run_agent; print(asyncio.run(run_agent('(Vec (+ (* in_0_0 in_0_1) in_0_2) (+ (* in_1_0 in_1_1) in_1_2))')))"
```

**Interactive REPL:**

```bash
uv run python
>>> import asyncio
>>> from agent import run_agent
>>> asyncio.run(run_agent("(Vec (+ a b) (+ c d))"))
```

## Switching Provider

Change only the env var — no code change:

| Provider  | `AGENTIC_PYTRS_MODEL` value           | Required env var    | Extra to install                  |
| --------- | ------------------------------------- | ------------------- | --------------------------------- |
| Groq      | `groq:moonshotai/kimi-k2-instruct`    | `GROQ_API_KEY`      | `pydantic-ai-slim[groq]`          |
| OpenAI    | `openai:gpt-4o`                       | `OPENAI_API_KEY`    | `pydantic-ai-slim[openai]`        |
| Anthropic | `anthropic:claude-sonnet-4-6`         | `ANTHROPIC_API_KEY` | `pydantic-ai-slim[anthropic]`     |
| Ollama    | `ollama:qwen2.5:7b-instruct`          | (local server)      | `pydantic-ai-slim[openai]`        |

## Library Use

```python
from agent import build_agent
from pydantic_ai_tools import PyTRSDeps

agent = build_agent(model="groq:moonshotai/kimi-k2-instruct")
deps = PyTRSDeps.load("rules.txt")
result = await agent.run("(Vec (+ (* a b) (* c d)) (+ (* e f) (* g h)))", deps=deps)
print(result.output)
```
