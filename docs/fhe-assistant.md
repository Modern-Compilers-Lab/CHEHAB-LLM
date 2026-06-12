# CHEHAB Fhe-Assistant Agent

Fhe-Assistant is a [PydanticAI](https://ai.pydantic.dev/) multi-task LLM **client** of the CHEHAB MCP server (see [mcp-server.md](mcp-server.md) and the server tree under [../mcp/](../mcp/)). It follows an orchestrator-and-specialists pattern: a single orchestrator agent classifies each user turn and dispatches it to exactly one role specialist, and every side effect (compile, vectorize, HE-execute, repo introspection) ultimately resolves to a typed `chehab.*` MCP tool call. The model never gets shell, filesystem, or arbitrary-Python access; it never validates its own output structurally (a deterministic local stack plus the MCP server are the authorities); and it is never trained. The package source lives under [../chehab-llm/agent/chehab_agent/](../chehab-llm/agent/chehab_agent/).

---

## 1. Architecture

### Request lifecycle

```
 user message
      |
      v
 +-----------------------------+
 |  Orchestrator               |   build_orchestrator_agent()
 |  (llm/orchestrator.py)      |   - NO MCP tools attached
 |  classify_intent()          |   - output_type = OrchestratorDecision
 +-----------------------------+
      |  OrchestratorDecision
      |  decision in {dispatch, clarify, refuse}
      |
      |  (clarify -> ask user;  refuse -> show rationale)
      |
      v  dispatch(target, payload)
 +------------+------------+-------------+--------------+------------------+
 | explainer  | dsl_       | veclang_    | config_      | veclang_         |
 |            | proposer   | proposer    | proposer     | optimizer        |
 | read-only  | create /   | one batch   | 7-flag       | Loop 2 / one-    |
 | MCP Q&A    | repair C++ | of rewrites | shortlist    | shot egraph/rl   |
 +------------+------------+-------------+--------------+------------------+
      |            |             |             |                 |
      |  (only explainer + veclang_optimizer call MCP tools;          |
      |   proposer / selector / config_proposer / dsl_proposer        |
      |   emit typed payloads with NO tools)                          |
      v                                                               v
 +--------------------------------------------------------------------+
 |  chehab-mcp-server  (stdio subprocess, MCPServerStdio)             |
 |  compile_benchmark / build_he / run_he / egraph_optimize /        |
 |  rl_optimize / run_veclang_expression_repeated / veclang_parse_   |
 |  check / list_benchmarks / ...                                    |
 +--------------------------------------------------------------------+
```

Narrative:

1. A user turn enters through [agent.py](../chehab-llm/agent/chehab_agent/agent.py) `build_agent()` (a thin alias over `build_orchestrator_agent`) or directly via `classify_intent`.
2. The orchestrator runs **one LLM call** and returns a typed `OrchestratorDecision`. It owns no tools, so a turn is a pure classification with no MCP round-trips.
3. On `dispatch`, the host (CLI subcommand or web backend) constructs the named specialist with its own system prompt and tool allow-list, then runs it.
4. Specialists that call MCP do so through the `_ChehabMCPServer` stdio wrapper. The deterministic workflows ([optimize_config.py](../chehab-llm/agent/chehab_agent/workflows/optimize_config.py), [optimize_llm.py](../chehab-llm/agent/chehab_agent/workflows/optimize_llm.py)) drive the multi-call loops directly from Python rather than letting the model free-run tools.
5. Loop 2 candidates are gated by a local verification stack (parse + random testing + optional SMT) before any HE execution; only verified candidates reach the LLM selector.

The topology is one orchestrator and a flat set of leaf specialists with no specialist-to-specialist edges. Multi-step flows (explain, then optimize) are chained across user turns by the host, not by the agents.

---

## 2. Directory / module map

| File | Responsibility |
| --- | --- |
| [agent.py](../chehab-llm/agent/chehab_agent/agent.py) | `build_agent(settings, model)` - thin alias over `build_orchestrator_agent`. |
| [cli.py](../chehab-llm/agent/chehab_agent/cli.py) | `chehab-agent` argparse CLI; subcommands `optimize`, `optimize-config`, `optimize-llm`, `classify`, `explain`. |
| [mcp_client.py](../chehab-llm/agent/chehab_agent/mcp_client.py) | `build_chehab_mcp_server` and `_ChehabMCPServer` - wraps `MCPServerStdio`, tool-name sanitization, Gemini schema compat, subprocess env. |
| [settings.py](../chehab-llm/agent/chehab_agent/settings.py) | Frozen `Settings` dataclass, env-driven; workspace-root auto-detection. |
| [providers.py](../chehab-llm/agent/chehab_agent/providers.py) | `resolve_model`, `requires_gemini_schema_compat`; 5 provider families. |
| [models.py](../chehab-llm/agent/chehab_agent/models.py) | Typed Pydantic domain models (decoupled from MCP wire schemas). |
| [_env.py](../chehab-llm/agent/chehab_agent/_env.py) | `load_project_env` - best-effort `.env` loading without clobbering existing vars. |
| [llm/orchestrator.py](../chehab-llm/agent/chehab_agent/llm/orchestrator.py) | Orchestrator agent + `OrchestratorDecision`, `SpecialistName`, `OptimizerMethod`. |
| [llm/proposer.py](../chehab-llm/agent/chehab_agent/llm/proposer.py) | VecLang rewrite proposer (`output_type=list[str]`). |
| [llm/selector.py](../chehab-llm/agent/chehab_agent/llm/selector.py) | Agentic final-candidate selector (`output_type=LLMSelection`). |
| [llm/explainer.py](../chehab-llm/agent/chehab_agent/llm/explainer.py) | Read-only MCP-attached Q&A agent (free-form markdown). |
| [llm/dsl_proposer.py](../chehab-llm/agent/chehab_agent/llm/dsl_proposer.py) | C++/fheco benchmark generation + repair (`DSLProposal` / `DSLRepair`). |
| [llm/config_proposer.py](../chehab-llm/agent/chehab_agent/llm/config_proposer.py) | 7-flag config shortlist proposer (`ConfigProposal`). |
| [tools/analyze_tools.py](../chehab-llm/agent/chehab_agent/tools/analyze_tools.py) | `pareto_filter`, `rank_by_time`, `pick_best` (Loop-legacy ranking). |
| [tools/benchmark_tools.py](../chehab-llm/agent/chehab_agent/tools/benchmark_tools.py) | `run_benchmark_under_config` - compile + build_he + run_he pipeline. |
| [tools/compiler_config_tools.py](../chehab-llm/agent/chehab_agent/tools/compiler_config_tools.py) | `CompilerConfig` grid proposers for Loop 1. |
| [tools/config_tools.py](../chehab-llm/agent/chehab_agent/tools/config_tools.py) | `ConfigSpec` grid proposers + `expression_run_args` for Loop 2. |
| [tools/dsl_tools.py](../chehab-llm/agent/chehab_agent/tools/dsl_tools.py) | `verify_dsl_source` (local) + `verify_benchmark_builds` (MCP compile). |
| [tools/optimize_tools.py](../chehab-llm/agent/chehab_agent/tools/optimize_tools.py) | `evaluate_candidate` - run one VecLang expr + config -> `Candidate`. |
| [tools/veclang_tools.py](../chehab-llm/agent/chehab_agent/tools/veclang_tools.py) | `verify_veclang` (local + MCP parse_check + optional egraph deep check). |
| [tools/verify_tools.py](../chehab-llm/agent/chehab_agent/tools/verify_tools.py) | `verify_candidate` - full parse + random + SMT pipeline -> `VerifiedCandidate`. |
| [veclang/parser.py](../chehab-llm/agent/chehab_agent/veclang/parser.py) | Dependency-free S-expression parser (`parse_veclang`, `collect_symbols`). |
| [veclang/grammar.py](../chehab-llm/agent/chehab_agent/veclang/grammar.py) | `VECLANG_HEADS` head/arity table (mirrors `egraphs/src/veclang.rs`). |
| [veclang/evaluator.py](../chehab-llm/agent/chehab_agent/veclang/evaluator.py) | Pure-Python slot-wise evaluator (`evaluate`). |
| [veclang/objective.py](../chehab-llm/agent/chehab_agent/veclang/objective.py) | `compute_objective_metrics` -> `ObjectiveMetrics`. |
| [veclang/random_testing.py](../chehab-llm/agent/chehab_agent/veclang/random_testing.py) | `random_equivalence` - 32-trial randomized equivalence. |
| [veclang/smt.py](../chehab-llm/agent/chehab_agent/veclang/smt.py) | `smt_equivalence` - Z3-based proof (soft dependency). |
| [dsl/parser.py](../chehab-llm/agent/chehab_agent/dsl/parser.py) | `precheck_dsl` - C++/DSL structural sanity check. |
| [workflows/optimize_config.py](../chehab-llm/agent/chehab_agent/workflows/optimize_config.py) | Loop 1 - deterministic compiler-flag sweep. |
| [workflows/optimize_llm.py](../chehab-llm/agent/chehab_agent/workflows/optimize_llm.py) | Loop 2 - LLM propose -> verify -> measure -> select. |
| [workflows/optimize_expression.py](../chehab-llm/agent/chehab_agent/workflows/optimize_expression.py) | Legacy egraph/RL/Pareto expression sweep. |
| [prompts/__init__.py](../chehab-llm/agent/chehab_agent/prompts/__init__.py) | `load_prompt` / `prompt_path` - `{{include:}}` expansion + `format_map`. |

---

## 3. Configuration and entry points

### Settings

[settings.py](../chehab-llm/agent/chehab_agent/settings.py) defines a frozen dataclass `Settings` whose fields are read once on import from the environment. Workspace-root resolution order: `CHEHAB_WORKSPACE_ROOT` env var, then walk up from the source file until a directory containing both `mcp/` and `benchmarks/` is found, then fall back to `Path.cwd()`.

```python
@dataclass(frozen=True)
class Settings:
    workspace_root: Path            # _default_workspace_root()
    build_dir: Path                 # CHEHAB_BUILD_DIR, default "build"
    egraphs_dir: Path               # CHEHAB_EGRAPHS_DIR, default "egraphs"
    model: str                      # CHEHAB_AGENT_MODEL, default DEFAULT_MODEL
    mcp_server_cmd: str             # CHEHAB_MCP_SERVER_CMD, default "chehab-mcp-server"
    mcp_server_extra_args: tuple[str, ...]
    default_timeout_seconds: float  # CHEHAB_AGENT_TIMEOUT, default 600
    max_iterations: int             # CHEHAB_AGENT_MAX_ITERATIONS, default 4
    execution_runs: int             # CHEHAB_AGENT_EXECUTION_RUNS, default 5
```

`absolute_build_dir()` / `absolute_egraphs_dir()` resolve relative paths against `workspace_root`.

### Environment variables

| Variable | Read by | Purpose | Default |
| --- | --- | --- | --- |
| `CHEHAB_WORKSPACE_ROOT` | settings.py | Workspace root path | auto-detected (walk for `mcp/`+`benchmarks/`) |
| `CHEHAB_BUILD_DIR` | settings.py | CMake build directory | `build` |
| `CHEHAB_EGRAPHS_DIR` | settings.py | egraph subproject directory | `egraphs` |
| `CHEHAB_AGENT_MODEL` | settings.py | Model id `provider:model-id` | `DEFAULT_MODEL` = `openrouter:qwen/qwen3-235b-a22b-2507` |
| `CHEHAB_MCP_SERVER_CMD` | settings.py | Command that launches the MCP server | `chehab-mcp-server` |
| `CHEHAB_AGENT_TIMEOUT` | settings.py | Per-request timeout (s), passed to server as `--default-timeout` | `600` |
| `CHEHAB_AGENT_MAX_ITERATIONS` | settings.py | Iteration cap (general) | `4` |
| `CHEHAB_AGENT_EXECUTION_RUNS` | settings.py | Repeated-execution count for variance | `5` |
| `CHEHAB_AGENT_ENV_FILE` | _env.py | Explicit `.env` override path | unset |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GOOGLE_API_KEY` | provider SDKs | Native-provider keys | unset |
| `OPENROUTER_API_KEY` | providers.py | Required for `openrouter:` | unset |
| `OPENROUTER_BASE_URL` | providers.py | OpenRouter base URL override | `https://openrouter.ai/api/v1` |
| `CHEHAB_LLM_BASE_URL` / `CHEHAB_LLM_API_KEY` | providers.py | Required for `openai-compat:`; `OPENAI_COMPAT_BASE_URL`/`OPENAI_COMPAT_API_KEY` are fallbacks | unset |

> Note: the in-code default model `DEFAULT_MODEL` in [settings.py](../chehab-llm/agent/chehab_agent/settings.py) is `openrouter:qwen/qwen3-235b-a22b-2507`. Several module docstrings and the package README still reference `anthropic:claude-opus-4-6` as "the default"; that is documentation drift - the authoritative runtime default is the `settings.py` value.

`.env` loading ([_env.py](../chehab-llm/agent/chehab_agent/_env.py)): `load_project_env()` loads, in order, `$CHEHAB_AGENT_ENV_FILE`, then `chehab-llm/agent/.env`, then the workspace root `.env`. Existing env vars are never overridden (`override=False`), so explicit shell config wins. `python-dotenv` is a declared dependency; if missing it degrades silently.

### providers.py - model resolution

`resolve_model(model_string)` takes a `provider:model-id` string and returns either the canonical PydanticAI string (native providers) or a configured `OpenAIChatModel` instance (routed providers). Aliases: `gemini`/`google` -> `google-gla`, `local` -> `openai-compat`.

| Prefix family | Behavior |
| --- | --- |
| `anthropic:` | Returns `"anthropic:<id>"`; PydanticAI instantiates lazily. |
| `openai:` | Returns `"openai:<id>"`. |
| `google-gla:` (alias `gemini:` / `google:`) | Returns `"google-gla:<id>"`. |
| `openrouter:` | `_build_openrouter_model` - `OpenAIChatModel` pointed at `OPENROUTER_BASE_URL`; requires `OPENROUTER_API_KEY` (else `MissingApiKeyError`). |
| `openai-compat:` (alias `local:`) | `_build_openai_compat_model` - `OpenAIChatModel` pointed at `CHEHAB_LLM_BASE_URL` with `CHEHAB_LLM_API_KEY` (else `MissingApiKeyError`). |

Unknown prefixes raise `UnsupportedProviderError`; a missing `:` or empty model id raises `UnsupportedProviderError`. `requires_gemini_schema_compat(model_string)` returns `True` for `google-gla:`, `openrouter:google/...`, or `openai-compat:gemini...` so the MCP client can sanitize tool schemas (see section 5).

### CLI subcommands

`chehab-agent` is the console entry point (`chehab_agent.cli:main`). All commands accept `--workspace-root` and `--out` (write JSON to a file rather than stdout). `_settings_from(args)` builds a `Settings`, overriding `workspace_root`, `model`, and `execution_runs` from args where present.

| Subcommand | Key arguments | Action |
| --- | --- | --- |
| `optimize` | `--expression` / `--expression-file` (mutually exclusive, required), `--vector-width` (4), `--initial-ruleset` (2), `--input-slot-count` (1), `--default-input-value` (1), `--execution-runs` (5) | Legacy expression sweep -> `optimize_expression` -> `OptimizationResult`. |
| `optimize-config` | `--benchmark` (required), `--slot-count` (4), `--strategy` in `{stage_a, stage_b, ofat, full}` (default `stage_a`), `--no-stage-b` | Loop 1 -> `optimize_compiler_config` -> `CompilerSweepResult`. |
| `optimize-llm` | `--expression` / `--expression-file` (required), `--model`, `--slot-count` (4), `--random-trials` (32), `--no-smt`, `--no-execution`, `--execution-runs` (3), `--max-iterations` (2), `--max-candidates` (5), `--vector-width` (4) | Loop 2 -> `optimize_expression_llm` -> `LLMOptimizationResult`. |
| `classify` | `--message` / `--message-file` (required), `--model` | One orchestrator turn -> `classify_intent` -> `OrchestratorDecision` (JSON). |
| `explain` | `--question` / `--question-file` (required), `--model` | Explainer Q&A -> `answer` -> `{"answer": "<markdown>"}`. |

Every workflow command builds the MCP server with `build_chehab_mcp_server(settings)` and runs it inside `async with server:`.

---

## 4. MCP client wrapper

[mcp_client.py](../chehab-llm/agent/chehab_agent/mcp_client.py) provides `build_chehab_mcp_server(settings)` which returns a not-yet-started `_ChehabMCPServer`, a subclass of `pydantic_ai.mcp.MCPServerStdio`. The server is launched as a stdio subprocess with CLI args derived from `Settings`:

```python
args = ["--workspace-root", str(settings.workspace_root),
        "--build-dir", str(settings.build_dir),
        "--egraphs-dir", str(settings.egraphs_dir),
        "--default-timeout", str(settings.default_timeout_seconds),
        *settings.mcp_server_extra_args]
```

so every tool call resolves against the correct CHEHAB checkout regardless of the caller's CWD.

### Subprocess environment

`_build_mcp_subprocess_env(settings)` forwards the parent env (so `PATH`/`RUSTUP_HOME`/`CARGO_HOME` reach the Rust egraph vectorizer) and **prepends** `mcp/src` and `chehab-llm/agent` to `PYTHONPATH`. This is load-bearing: the MCP server imports `from config import ServerConfig` via a flat layout, and without `mcp/src` ahead of site-packages `config` would resolve to an unrelated top-level module.

### Tool-name sanitization

OpenAI and Anthropic enforce `^[a-zA-Z0-9_-]+$` on tool names, but CHEHAB tools use dotted names like `chehab.build`. `_ChehabMCPServer.list_tools` rewrites `.` -> `_` via `_sanitize_tool_name` (regex `[^a-zA-Z0-9_-]`), records the mapping in `_name_map`, and exposes `chehab_build` to the LLM. Both dispatch paths (`call_tool` and `direct_call_tool`) restore the original dotted name through `_original(name)` before reaching the server. The deterministic workflows mostly call `direct_call_tool("chehab.<tool>", ...)` with the original dotted names directly.

### Gemini schema compatibility

When `requires_gemini_schema_compat(settings.model)` is `True`, the wrapper is built with `gemini_compat=True`. In `list_tools`, each tool's `inputSchema` is run through `_sanitize_schema_for_gemini`, which strips `enum` from any property whose `type` is not `"string"`. This is needed because Pydantic's `Literal[0, 1]` serializes to `{type: "integer", enum: [0, 1]}`, which Gemini's function-declaration schema rejects with a 400. Internal flags (`_gemini_compat`, `_name_map`) are set via `object.__setattr__` to bypass Pydantic's `__setattr__`.

---

## 5. The orchestrator

[llm/orchestrator.py](../chehab-llm/agent/chehab_agent/llm/orchestrator.py) builds the single user-facing classifier. Its system prompt is `prompts/agent_system.md`. It owns **no MCP toolset** - routing is pure classification.

Type aliases:

```python
SpecialistName  = Literal["explainer", "dsl_proposer", "veclang_proposer",
                          "config_proposer", "veclang_optimizer"]
OptimizerMethod = Literal["egraph", "rl", "llm", "mixed", "auto"]
```

Output model:

```python
class OrchestratorDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["dispatch", "clarify", "refuse"]
    target: SpecialistName | None = None
    payload: dict | None = None
    question: str | None = None
    rationale: str = Field(min_length=1)
```

The three branches are mutually exclusive:

- **dispatch**: `target` and `payload` non-null; the host spins up the named specialist with the payload.
- **clarify**: `question` non-null; the host relays it and re-invokes the orchestrator with the answer.
- **refuse**: `rationale` explains why; surfaced to the user.

Inside a `veclang_optimizer` payload, the `method` field (one of `OptimizerMethod`) chooses the optimizer: `egraph` and `rl` map to one-shot `chehab.egraph_optimize` / `chehab.rl_optimize`; `llm` runs the full Loop 2; `mixed` runs Loop 2 seeded with egraph and RL outputs; `auto` is the host default.

Functions:

- `build_orchestrator_agent(settings=None, *, model=None) -> Agent` - constructs an `Agent` with `output_type=OrchestratorDecision`, the loaded system prompt, and `defer_model_check=True` (so construction never contacts the provider). No toolset is attached.
- `classify_intent(user_message, *, agent=None, settings=None, model=None) -> OrchestratorDecision` - runs one turn, reads `.output` (falling back to `.data` for PydanticAI back-compat), validates into `OrchestratorDecision`, and on empty output returns `_fallback_clarify(...)` (a synthetic clarify asking the user to restate).

---

## 6. The specialists (llm/)

All specialist builders accept `(settings=None, *, model=None)`, call `resolve_model(model or settings.model)`, and set `defer_model_check=True`.

| Specialist | Builder | `output_type` | System prompt | MCP tools |
| --- | --- | --- | --- | --- |
| Explainer | `build_explainer_agent` | free-form str | `explainer_system` | Read-only MCP toolset attached (`toolsets=[mcp_server]`) |
| VecLang proposer | `build_proposer_agent` | `list[str]` | `veclang_proposer_system` | none (no toolset) |
| Selector | `build_selector_agent` | `LLMSelection` | `selector_system` | none |
| DSL proposer | `build_dsl_proposer_agent` | `DSLProposal` | `dsl_proposer_system` | none |
| DSL repair | `build_dsl_repair_agent` | `DSLRepair` | `dsl_repair_system` | none |
| Config proposer | `build_config_proposer_agent` | `ConfigProposal` | `config_proposer_system` | none |

### Explainer ([llm/explainer.py](../chehab-llm/agent/chehab_agent/llm/explainer.py))

The only specialist with an MCP toolset attached at construction. `answer(question, ...)` runs the agent inside `async with agent:` and returns markdown. By design (and by the system prompt) it uses only read-only introspection tools (`project_details`, `list_benchmarks`, `get_benchmark_source`, `list_optimization_options`, `collect_diagnostics`, `symbol_lookup`, `veclang_parse_check`) and must not call execute/write tools.

### VecLang proposer ([llm/proposer.py](../chehab-llm/agent/chehab_agent/llm/proposer.py))

`propose_candidates(baseline_expression, *, objective, execution, notes, ...)` renders a prompt (baseline + static/measured metrics + notes) via `_render_prompt`, asks for up to 5 equivalent rewrites as a JSON `list[str]`, and post-processes each with `_strip_wrappers` (defensively removes markdown fences / surrounding backticks the prompt forbids). Non-string or empty items are dropped. `build_llm_proposer_callable` adapts it to the `LLMProposer` contract used by the legacy `optimize_expression` workflow. Input is shaped by `ProposeRequest` (baseline_expression, objective, execution, notes).

### Selector ([llm/selector.py](../chehab-llm/agent/chehab_agent/llm/selector.py))

`select_candidate(baseline, candidates, *, extra_notes, ...)` renders every `VerifiedCandidate` (index 0 = baseline) with its objective metrics, execution metrics, verification flags, and any execution error, then asks the model to return an `LLMSelection` (`choice_index`, `chosen_expression`, `rationale`). It raises `RuntimeError` if the model does not return an `LLMSelection`. The rationale for LLM-driven selection (vs a fixed scalarization) is that the time/noise-budget trade-off depends on downstream constraints the agent cannot see.

### DSL proposer ([llm/dsl_proposer.py](../chehab-llm/agent/chehab_agent/llm/dsl_proposer.py))

Two related agents and output models. `propose_dsl(*, intent, spec, benchmark_name=None, existing_source=None, compile_error=None, ...)` handles `intent="create"` (generation) and `intent="repair"` (requires both `existing_source` and `compile_error`, else `ValueError`). `repair_dsl(*, benchmark_name, source_cpp, compile_error, attempt=1, previous_attempts=None, ...)` is a repair-specialized agent (prompt `dsl_repair_system`). Both validate `benchmark_name` against `^[A-Za-z0-9_]+$` and `repair_dsl` rejects any benchmark rename. Output models:

```python
class DSLProposal(BaseModel):   # extra="forbid"
    benchmark_name: str         # min 1, max 128
    source_cpp: str             # min 1
    generator_py: str | None = None
    rationale: str              # min 1
    assumptions: list[str] = []
# DSLRepair has the identical shape.
```

The authoritative verdict for any emitted source is `chehab.compile_benchmark`; this module only shapes the prompt and validates the typed output.

### Config proposer ([llm/config_proposer.py](../chehab-llm/agent/chehab_agent/llm/config_proposer.py))

`propose_configs(*, benchmark, slot_count=None, strategy_hint=None, notes="", observed_baseline=None, prior_evaluations=None, ...)` returns a `ConfigProposal`. The agent nominates configurations but does not run the compiler; the caller evaluates them (or feeds `deterministic_sweep` into Loop 1). Output models:

```python
class ConfigPoint(BaseModel):   # extra="forbid"
    optimization_method: Literal[0, 1]
    vectorize_code: Literal[0, 1]
    slot_count: int             # 1..131072
    window: int                 # 0..64
    call_quantifier: Literal[0, 1]
    cse: Literal[0, 1]
    const_folding: Literal[0, 1]

class ShortlistEntry(BaseModel):
    config: ConfigPoint
    hypothesis: str             # 1..400
    risk: Literal["low", "medium", "high"]

class ConfigProposal(BaseModel):
    shortlist: list[ShortlistEntry]   # 1..6
    deterministic_sweep: Literal["stage_a", "stage_b", "ofat", "full"] | None
    rationale: str              # 1..800
    open_questions: list[str] = []
```

---

## 7. Loop 1 - compiler-config sweep

[workflows/optimize_config.py](../chehab-llm/agent/chehab_agent/workflows/optimize_config.py) sweeps the seven flags CHEHAB's benchmark CLI accepts and picks the configuration minimizing `execution_time_ms` without regressing `remaining_noise_budget` below baseline. **No LLM is involved** - selection is purely metrics-driven.

Parameters:

```python
@dataclass(frozen=True)
class ConfigSweepParams:
    slot_count: int = 4
    strategy: Strategy = "stage_a"        # stage_a | stage_b | ofat | full
    do_stage_b: bool = True
    windows: tuple[int, ...] = (0, 4, 8)
```

`optimize_compiler_config(mcp, benchmark, *, params, baseline_config)` flow:

1. **Baseline** run via `run_benchmark_under_config(mcp, benchmark, baseline_config, source="baseline")`. `baseline_config` defaults to `CompilerConfig(slot_count=params.slot_count)`.
2. If `strategy` is `ofat` or `full`: build the full grid via `propose_configs_for(strategy, slot_count, baseline, windows)`, evaluate every config not equal to the baseline (`source="sweep"`), pick the best, return.
3. Otherwise (staged search, default): evaluate the **Stage A** 2x2 grid (`propose_configs_for(strategy="stage_a", ...)`, source `"stage_a"`) which crosses `optimization_method in {0, 1}` x `vectorize_code in {True, False}`. Pick the Stage-A best.
4. If `do_stage_b` and the Stage-A best is usable, run **Stage B**: `propose_stage_b_compiler(stage_a_best.config, windows)` - toggles `cse` / `const_folding` / `call_quantifier` and sweeps `window` around the winner, skipping configs already evaluated (`source="stage_b"`).
5. Final `_pick_best_benchmark(baseline, evaluated)` and return a `CompilerSweepResult`.

Selection rule `_pick_best_benchmark`: among "usable" candidates (`error is None` and `execution_time_ms is not None`), if the baseline has a `remaining_noise_budget`, first restrict to candidates whose `remaining_noise_budget >= baseline budget`; among those (if any) return the one minimizing `execution_time_ms`. If no viable candidate meets the budget constraint, fall back to the usable candidate with minimum `execution_time_ms`. If nothing is usable, return the baseline.

Grid proposers ([compiler_config_tools.py](../chehab-llm/agent/chehab_agent/tools/compiler_config_tools.py)):

- `propose_stage_a_compiler(slot_count)` - 4 configs: `product((0,1), (True,False))` over `(optimization_method, vectorize_code)`.
- `propose_stage_b_compiler(seed, windows, toggle_cse, toggle_const_folding, toggle_call_quantifier)` - neighborhood sweep around a seed, deduped.
- `propose_ofat(baseline)` - baseline plus one-toggle variants (no interaction coverage).
- `propose_full_grid(slot_count, windows)` - Cartesian product over all knobs.
- `propose_configs_for(strategy=..., ...)` - dispatcher; `stage_b` requires `stage_a_winner`, else `ValueError`.

The compile/build/run pipeline is in [benchmark_tools.py](../chehab-llm/agent/chehab_agent/tools/benchmark_tools.py): `run_benchmark_under_config` optionally regenerates IO (`chehab.generate_io`), then runs `chehab.compile_benchmark` (with `config.as_compile_args()`), `chehab.build_he`, and `chehab.run_he` in sequence. Any non-zero exit or `error` field short-circuits into a `BenchmarkCandidate` carrying the error (the sweep is partial-failure tolerant). On success it returns metrics from `run_he` (`execution_time_ms`, `remaining_noise_budget`), `multiplicative_depth` from the compile payload, and `compile_time_ms`.

---

## 8. Loop 2 - LLM expression optimization

[workflows/optimize_llm.py](../chehab-llm/agent/chehab_agent/workflows/optimize_llm.py) is the agentic VecLang rewriter. Shape: `baseline -> for each iteration { propose -> verify -> measure } -> LLM select`.

Parameters:

```python
@dataclass(frozen=True)
class LLMOptimizeParams:
    slot_count: int = 4
    random_trials: int = 32
    value_range: tuple[int, int] = (-8, 8)
    use_smt: bool = True
    smt_timeout_ms: int = 5000
    measure_execution: bool = True
    execution_runs: int = 3
    vector_width: int = 4
    initial_ruleset: int = 2
    default_input_value: int = 1
    input_values: dict | None = None
    max_iterations: int = 2
    max_candidates_per_iteration: int = 5
```

`optimize_expression_llm(mcp, expression, *, params, proposer_agent, selector_agent, settings, model, event_hook)` flow:

1. **Baseline.** `compute_objective_metrics(expression)` for static metrics; if `measure_execution`, also `_measure_execution(...)` (wraps `chehab.run_veclang_expression_repeated` via `evaluate_candidate`). The baseline is wrapped as a `VerifiedCandidate` (`source="baseline"`, `smt_ok=True` trivially) so the selector sees it at index 0.
2. **Iterate** `range(params.max_iterations)`:
   - Build `notes` via `_build_iteration_notes` (empty on iteration 0; from iteration 1 it summarizes up to the last 5 verified candidates so the proposer avoids repeats and attacks multiplicative depth).
   - `propose_candidates(expression, objective=baseline_objective, execution=baseline_execution, notes=notes, agent=proposer)`. A proposer crash is logged and breaks the loop. Candidates are truncated to `max_candidates_per_iteration`; empty proposal breaks.
   - For each raw candidate not in `seen_expressions`: `verify_candidate(...)` (parse + random + optional SMT). A candidate is **rejected** unless `parse_ok and random_testing_ok and smt_ok is not False` (so `smt_ok=None`, e.g. z3 unavailable or unknown, still passes random testing). Rejected candidates accumulate in `all_rejected`.
   - For each verified candidate, if `measure_execution`, `_measure_execution(...)` populates `execution` / `execution_error` via `model_copy`. Verified candidates accumulate in `all_verified` (accumulation is **across iterations** - the pool grows).
3. **Agentic selection.** If any verified candidates exist, `select_candidate(baseline_verified, all_verified, agent=selector)`. `_coerce_selection_to_known_expression` maps the LLM's `choice_index` (0 = baseline, 1..N index into verified) - or, if out of range, a string match - back to an expression that was actually evaluated, falling back to baseline. A selector crash logs and returns the baseline.
4. Return `LLMOptimizationResult` (baseline metrics, `verified_candidates`, `rejected_candidates`, `selection`, `chosen_expression`, `iterations`).

### WorkflowEventHook milestones

`event_hook: Callable[[str, dict], Awaitable[None]]` (type alias `WorkflowEventHook`) receives milestone `(kind, payload)` pairs for streaming UIs. `_safe_emit` swallows hook exceptions so observation never corrupts a run. Event `kind` values, in emission order:

`baseline`, `iteration_start`, `proposer_start`, `proposer_candidates`, `candidate_proposed`, `candidate_verified`, `candidate_rejected`, `candidate_measured`, `iteration_end`, `selection_start`, `selection`, `result`.

`_verified_payload` produces a bounded JSON view of a `VerifiedCandidate` for the stream (full objects live in the final `result`).

### Relation to optimize_expression.py

[workflows/optimize_expression.py](../chehab-llm/agent/chehab_agent/workflows/optimize_expression.py) is the **legacy / deterministic** expression workflow and does **not** require an LLM. It seeds candidates from `chehab.egraph_optimize` (parsing the first stdout line) and `chehab.rl_optimize` (`optimized_expression`), optionally adds LLM proposals via an injected `llm_proposer` callable, verifies and dedups via `verify_veclang`, evaluates every survivor under all Stage-A `ConfigSpec`s, and ranks with `pareto_filter` + `pick_best` (lexicographic, not LLM-driven). It returns an `OptimizationResult` with a `ParetoFront`. Loop 2 differs in three key ways: candidates come from an LLM proposer (not egraph/RL), equivalence is gated by the full parse+random+SMT stack, and the **final pick is LLM-driven** rather than Pareto/lexicographic.

---

## 9. Local verification and semantics (veclang/)

This is the correctness gate that Loop 2 depends on. The `chehab.*` MCP server (and its Rust egraph parser) is the ultimate authority; these modules are fast local pre-checks plus the equivalence engine.

### Parser + grammar

[veclang/grammar.py](../chehab-llm/agent/chehab_agent/veclang/grammar.py) holds `VECLANG_HEADS: dict[str, tuple[int, int | None]]` mapping each head to `(min_arity, max_arity)` (None = variadic). The canonical set: `+`, `*` (2,2); `-` (1,2 - binary minus or unary neg); `<<` (2,2); `Vec` (1, None); and the vector ops `VecAdd`, `VecMinus`, `VecMul`, `VecNeg`, `VecAddRot`, `VecMinusRot`, `VecMulRot`. It mirrors `egraphs/src/veclang.rs`.

[veclang/parser.py](../chehab-llm/agent/chehab_agent/veclang/parser.py) is a dependency-free S-expression parser. `parse_veclang(source) -> VecLangNode` tokenizes, recursively parses `( head arg* )` forms, validates that heads are in `VECLANG_HEADS`, and enforces arity (raising `ParseError` on unknown heads, arity mismatch, unbalanced parens, or trailing tokens). `VecLangNode` is a frozen dataclass (`head`, `value`, `children`, `is_literal`). `collect_symbols(node)` returns the set of non-integer identifiers.

### Evaluator - slot-wise semantics

[veclang/evaluator.py](../chehab-llm/agent/chehab_agent/veclang/evaluator.py) `evaluate(expression, inputs, *, slot_count=4) -> Vector` treats every value as a length-`slot_count` integer vector (matching SEAL batching). Arithmetic is plain Python `int` (no modulus) because the goal is *equivalence*, not absolute values. Semantics:

- `+` / `*` / `-` (binary) / `-` (unary neg): element-wise.
- `<<` is **cyclic left rotation**: `_rotate(v, k)` returns `v[k:] + v[:k]` with `k %= len(v)`; the rotation amount must be an integer literal.
- `Vec(...)` packs slot 0 of each child into a fresh vector, zero-padding or truncating to `slot_count`.
- `VecAdd`/`VecMinus`/`VecMul`/`VecNeg`: element-wise.
- `VecAddRot`/`VecMinusRot`/`VecMulRot`: fuse a rotation of the right operand by 1 before the element-wise op (e.g. `VecAddRot(a, b) = a + rotate(b, 1)`).

Mismatched vector lengths or unbound symbols raise `EvalError`.

### Random testing - 32 trials

[veclang/random_testing.py](../chehab-llm/agent/chehab_agent/veclang/random_testing.py) `random_equivalence(expr_a, expr_b, *, num_trials=32, slot_count=4, value_range=(-8,8), seed=0xC4E4A6) -> RandomTestResult`. It collects the union of symbols, draws `num_trials` random integer assignments from `value_range` with a fixed seed (deterministic), evaluates both expressions, and returns `equivalent=False` with `first_disagreement` on the first slot-vector mismatch. This is a **disproof-only** fast pre-filter before SMT; agreement on all trials yields `equivalent=True`.

### SMT - Z3 equivalence

[veclang/smt.py](../chehab-llm/agent/chehab_agent/veclang/smt.py) `smt_equivalence(expr_a, expr_b, *, slot_count=4, timeout_ms=5000) -> SMTResult`. z3-solver is a **soft dependency**: if absent, returns `status="unavailable"`. Each symbol becomes `slot_count` Z3 `Int`s; `_encode` builds the integer-arithmetic model per slot (rotation handled by list slicing). It asserts `Or([a != b for slots])` and checks: `unsat` -> `"equivalent"`, `sat` -> `"not_equivalent"` (with a per-symbol counterexample), `unknown`/timeout -> `"unknown"`. Encoding is over Z (integers), which is strictly stronger than BFV's Z/q for equivalence claims.

### Objective metrics

[veclang/objective.py](../chehab-llm/agent/chehab_agent/veclang/objective.py) `compute_objective_metrics(expression) -> ObjectiveMetrics` parses once and computes all metrics:

- `multiplicative_depth` - max multiplication chain; `*`/`VecMul`/`VecMulRot` add depth; `VecAddRot`/`VecMinusRot` (fused rotate then add/sub) add none.
- `total_ops`, `num_muls`, `num_adds`, `num_rotates` - counted by head class (`_MUL_HEADS`, `_ADD_HEADS`, `_ROT_HEADS`); the `*Rot` heads also count an implicit rotate.
- `tree_depth` - AST depth.
- `num_symbols` - distinct non-literal identifiers.

### Combined pipeline

[tools/verify_tools.py](../chehab-llm/agent/chehab_agent/tools/verify_tools.py) `verify_candidate(mcp, baseline_expression, candidate_expression, ...)` chains: (1) `verify_veclang` (local parse + MCP `veclang_parse_check`), (2) `compute_objective_metrics`, (3) `random_equivalence` against the baseline, (4) optional `smt_equivalence`. It always returns a `VerifiedCandidate` recording each sub-result; once a stage rejects, downstream stages are skipped but the evidence gathered so far is preserved on the object.

---

## 10. Tool wrappers (tools/)

These wrap MCP calls and convert raw wire shapes into the typed domain models in [models.py](../chehab-llm/agent/chehab_agent/models.py). Workflows call them via the `MCPServerStdio` connection (reused across calls).

| Module | Role |
| --- | --- |
| [benchmark_tools.py](../chehab-llm/agent/chehab_agent/tools/benchmark_tools.py) | `run_benchmark_under_config` - Loop 1's compile + build_he + run_he pipeline -> `BenchmarkCandidate`; `_failed_cmd_error` normalizes non-zero exits / stderr. |
| [compiler_config_tools.py](../chehab-llm/agent/chehab_agent/tools/compiler_config_tools.py) | Pure (non-MCP) `CompilerConfig` grid proposers for Loop 1 (`propose_stage_a_compiler`, `propose_stage_b_compiler`, `propose_ofat`, `propose_full_grid`, `propose_configs_for`); `Strategy` literal. |
| [optimize_tools.py](../chehab-llm/agent/chehab_agent/tools/optimize_tools.py) | `evaluate_candidate` - wraps `chehab.run_veclang_expression_repeated`, extracts `he_metrics_mean` -> `EvalMetrics`, returns a `Candidate`. |
| [verify_tools.py](../chehab-llm/agent/chehab_agent/tools/verify_tools.py) | `verify_candidate` - the full parse + random + SMT pipeline -> `VerifiedCandidate` (section 9). |
| [veclang_tools.py](../chehab-llm/agent/chehab_agent/tools/veclang_tools.py) | `verify_veclang` - local `parse_veclang`, then `chehab.veclang_parse_check`, then optional `chehab.egraph_optimize` deep check (`deep_check=True`); `verify_veclang_with_retry` with an optional `Repairer` callable. |
| [analyze_tools.py](../chehab-llm/agent/chehab_agent/tools/analyze_tools.py) | Pure ranking for the legacy workflow: `pareto_filter` (non-dominated on time/noise-budget), `rank_by_time`, `pick_best` (lexicographic). |
| [config_tools.py](../chehab-llm/agent/chehab_agent/tools/config_tools.py) | Pure `ConfigSpec` proposers for VecLang runs (`propose_stage_a`, `propose_stage_b`) plus `expression_run_args` (builds the `chehab.run_veclang_expression_repeated` kwargs, keeping calibration constant across candidates). |
| [dsl_tools.py](../chehab-llm/agent/chehab_agent/tools/dsl_tools.py) | `verify_dsl_source` (local `precheck_dsl`) and `verify_benchmark_builds` (authoritative `chehab.compile_benchmark` on a named benchmark) -> `DSLVerifyResult`. |

---

## 11. Data models (models.py)

[models.py](../chehab-llm/agent/chehab_agent/models.py) holds typed Pydantic models decoupled from MCP wire schemas. `_Frozen` is the base for immutable models (`extra="forbid", frozen=True`).

| Model | Key fields |
| --- | --- |
| `ConfigSpec` | Loop-2 VecLang knobs: `optimization_method: Literal[0,1]`, `vector_width` (1..2048), `initial_ruleset` (0..256), `vectorize_code`, `cse`, `const_folding`, `call_quantifier`, `window` (0..4096). |
| `CompilerConfig` | Loop-1 7-flag set: `vectorize_code`, `slot_count` (1..65536), `optimization_method: Literal[0,1]` (0=e-graph, 1=RL), `window` (0..4096), `call_quantifier`, `cse`, `const_folding`. `as_compile_args()` serializes to `chehab.compile_benchmark` shape. |
| `EvalMetrics` | `execution_time_ms`, `remaining_noise_budget`, `multiplicative_depth` (all optional). |
| `Candidate` | `expression`, `config: ConfigSpec`, `source`, `metrics: EvalMetrics | None`, `error`. |
| `BenchmarkCandidate` | `benchmark`, `config: CompilerConfig`, `source`, `metrics`, `compile_time_ms`, `error`. |
| `CompilerSweepResult` | `benchmark`, `baseline: BenchmarkCandidate`, `best: BenchmarkCandidate`, `evaluated: list[BenchmarkCandidate]`. |
| `ObjectiveMetrics` | `multiplicative_depth`, `total_ops`, `num_muls`, `num_adds`, `num_rotates`, `tree_depth`, `num_symbols` (all required ints). |
| `VerifiedCandidate` | `expression`, `source`, `parse_ok`, `random_testing_ok`, `smt_ok: bool | None` (None = not attempted), `verification_notes`, `objective: ObjectiveMetrics | None`, `execution: EvalMetrics | None`, `execution_error`. |
| `LLMSelection` | `choice_index`, `chosen_expression`, `rationale`. |
| `ParetoFront` | `candidates: list[Candidate]`. |
| `OptimizationResult` | `baseline`, `best`, `front: ParetoFront`, `evaluated`, `iterations` (legacy workflow). |
| `LLMOptimizationResult` | `baseline_expression`, `baseline_objective`, `baseline_execution`, `verified_candidates`, `rejected_candidates`, `selection: LLMSelection | None`, `chosen_expression`, `iterations`. |

`ConfigProposal` / `ConfigPoint` / `ShortlistEntry` (config proposer) and `DSLProposal` / `DSLRepair` (DSL proposer) and `OrchestratorDecision` live in their respective `llm/` modules, not in `models.py`.

---

## 12. DSL layer (dsl/parser.py)

[dsl/parser.py](../chehab-llm/agent/chehab_agent/dsl/parser.py) `precheck_dsl(source) -> DSLPrecheckResult` is an O(n) local sanity check for C++/fheco source: it scans character by character, skipping line comments, block comments, string literals, and char literals, then verifies balanced `()[]{}` brackets and the presence of required tokens (`_REQUIRED_TOKENS = ("fheco",)`). It reports the first problem found (empty source, unbalanced bracket, unterminated string/char/block-comment, missing required token). An `ok=True` result only means the source is structurally plausible; the authoritative verdict is `chehab.compile_benchmark` (exposed via [dsl_tools.py](../chehab-llm/agent/chehab_agent/tools/dsl_tools.py) `verify_benchmark_builds`).

---

## 13. Prompts

Prompts live as `.md`/`.txt` files under [prompts/](../chehab-llm/agent/chehab_agent/prompts/) and are loaded by [prompts/__init__.py](../chehab-llm/agent/chehab_agent/prompts/__init__.py) `load_prompt(name, /, **substitutions)`. Two composition features:

1. `{{include: <path>}}` directives (regex `\{\{\s*include:\s*([A-Za-z0-9_./-]+)\s*\}\}`) are resolved recursively *before* substitution (max depth 8, cycle-detected). This lets every prompt pull canonical reference blocks from `prompts/shared/` so each concept has one source of truth.
2. `str.format_map(**substitutions)` for `{placeholder}` slots (applied only when substitutions are passed, so literal braces are otherwise safe).

`prompt_path(name)` returns the on-disk path. Results are LRU-cached. A bare name (`agent_system`) or a name with extension (`agent_system.md`) both resolve at the top level; subpaths use forward slashes (`shared/veclang_grammar`).

Top-level per-specialist prompt files:

| File | Used by |
| --- | --- |
| `agent_system.md` | orchestrator (single entry point) |
| `explainer_system.md` | explainer |
| `dsl_proposer_system.md` | dsl_proposer (create) |
| `dsl_repair_system.md` | dsl repair agent |
| `veclang_proposer_system.md` | VecLang proposer |
| `veclang_repair_system.md` | (scaffolded repair prompt) |
| `config_proposer_system.md` | config_proposer |
| `selector_system.md` | selector |

Shared reference corpus (`prompts/shared/`, pulled in via `{{include:}}`): `veclang_grammar.md` (canonical grammar mirroring `veclang.rs`), `cost_model.md` (SEAL BFV cost weights), `objectives.md` (the two objectives + tie-break), `verification_stack.md` (parse -> random -> SMT), `mcp_surface.md` (complete `chehab.*` tool catalogue), `dsl_surface.md` (C++/fheco conventions, DSL agents only).

Composable fragments (`prompts/fragments/`, used for multi-round optimization context): `iteration_history.md`, `top_candidates.md`, `previous_attempt.md`, `mode_context_exploration.md`, `mode_context_exploitation.md`, `breakthrough_guidance.md`, `rejection_reason.md`.

---

## See also

- [mcp-server.md](mcp-server.md) - the MCP server this client talks to.
- [../mcp/](../mcp/) - MCP server source tree.
- [../chehab-llm/agent/DESIGN.md](../chehab-llm/agent/DESIGN.md) and [../chehab-llm/agent/docs/AGENT.md](../chehab-llm/agent/docs/AGENT.md) - extended design rationale, website integration, and streaming.
