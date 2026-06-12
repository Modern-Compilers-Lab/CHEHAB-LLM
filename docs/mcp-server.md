# CHEHAB MCP Server

The CHEHAB MCP server is a thin JSON-RPC / Model Context Protocol (MCP) layer over an existing CHEHAB compiler workspace. It does **not** reimplement the compiler, the egraph optimizer, the RL optimizer, or the SEAL/HE runtime. Instead it maps MCP tool calls onto commands and files that already live in the repository (CMake, benchmark executables, the Rust `egraphs-vectorization` binary, the `fhe_rl` Python module, and the generated `veclang_runtime` / HE programs), captures their output, parses metrics out of it, validates everything through strict Pydantic schemas, and returns structured results. The whole package lives under [mcp/](../mcp) and is a standalone `uv` project that talks JSON-RPC over either stdio or HTTP.

## 1. Architecture Overview

A request enters through a transport ([stdio.py](../mcp/src/server_impl/stdio.py) or [http.py](../mcp/src/server_impl/http.py)), is handed as a parsed Python dict to the protocol core ([ChehabMCPServer](../mcp/src/server_impl/core.py#L33)), which dispatches on the JSON-RPC `method`. Tool calls look up a [ToolSpec](../mcp/src/server_impl/types.py#L12) in the registry, validate arguments, invoke a handler on the [ChehabRunner](../mcp/src/adapter/chehab_runner_impl/runner.py#L10) adapter, validate the handler output, and shape it into an MCP `tools/call` result. The adapter is the only layer that touches external commands and the filesystem, via [ProcessRunner](../mcp/src/adapter/process.py#L41).

```text
   MCP client (Claude Code, Codex, PydanticAI, curl, ...)
        |
        |  JSON-RPC 2.0
        v
+-------------------------------------------------------------+
|  Transport layer                                            |
|    stdio.py   -> NDJSON or Content-Length framing over fds  |
|    http.py    -> FastAPI POST /mcp (JSON body)              |
+-------------------------------------------------------------+
        |  parsed dict (single message or batch list)
        v
+-------------------------------------------------------------+
|  ChehabMCPServer (server_impl/core.py)                      |
|    - handshake / protocol-version negotiation               |
|    - method dispatch (tools/resources/prompts/completion)   |
|    - arg + output schema validation, error shaping          |
|    - CompletionMixin (completion.py)                        |
+-------------------------------------------------------------+
    |                 |                |               |
    v                 v                v               v
 ToolSpec          ResourceProvider  PromptProvider  JobManager
 registry          (resources.py)    (prompts.py)    (jobs.py)
 (tool_registry.py)                                  threads/futures
    |
    v
+-------------------------------------------------------------+
|  ChehabRunner adapter (adapter/chehab_runner_impl/)         |
|    base.py          shared state + filesystem helpers       |
|    workflows.py     build / compile / egraph / RL / veclang |
|    introspection.py project_details / grep / symbol_lookup  |
|    parsing.py       metric + payload extraction             |
|    veclang_parser.py pure-Python S-expr syntax check        |
+-------------------------------------------------------------+
        |  subprocess.Popen (process group), file I/O
        v
+-------------------------------------------------------------+
|  External commands + workspace files                        |
|    cmake, cargo, python -m fhe_rl, veclang_runtime,         |
|    he/build/main, benchmark executables, generated sources  |
+-------------------------------------------------------------+
```

Request flow in words: the transport reads one message, calls `server.handle_jsonrpc_message(message)`, and writes whatever responses come back (an empty list for notifications). `_handle_single` validates the envelope, enforces the `initialize` -> `notifications/initialized` lifecycle, and routes the method. A `tools/call` resolves the `ToolSpec`, validates `params.arguments` against `spec.args_model`, optionally routes to a background job, runs `spec.handler`, validates the dict against `spec.output_model`, and returns `tool_success(...)`. Errors are converted to JSON-RPC errors (protocol level) or `isError: true` tool payloads (tool level).

## 2. Directory / Module Map

| File | Responsibility |
| --- | --- |
| [src/config.py](../mcp/src/config.py) | Frozen `ServerConfig` dataclass; `ServerConfig.create` resolves workspace/build/egraphs paths and holds all runtime limits. |
| [src/constants.py](../mcp/src/constants.py) | Server name/version, supported protocol versions, default limits, subdir names, `ALLOWED_ARTIFACTS`. |
| [src/errors.py](../mcp/src/errors.py) | Exception types: `JsonRpcError`, `ToolExecutionError`, `ValidationError`, `CommandExecutionError`. |
| [src/jsonrpc.py](../mcp/src/jsonrpc.py) | JSON-RPC constants and `make_result` / `make_error` / `is_notification` helpers. |
| [src/jobs.py](../mcp/src/jobs.py) | `JobState`, `JobRecord`, and the threaded `JobManager`. |
| [src/prompts.py](../mcp/src/prompts.py) | `PromptProvider` with two prompt templates. |
| [src/resources.py](../mcp/src/resources.py) | `ResourceProvider` for static + templated `chehab://` resources. |
| [src/security.py](../mcp/src/security.py) | `validate_benchmark_name`, `ensure_within_root`, `resolve_workspace_path`. |
| [src/server_impl/core.py](../mcp/src/server_impl/core.py) | `ChehabMCPServer`: the JSON-RPC dispatch core. |
| [src/server_impl/tool_registry.py](../mcp/src/server_impl/tool_registry.py) | `build_tool_registry` wiring all `chehab.*` tools to runner methods. |
| [src/server_impl/stdio.py](../mcp/src/server_impl/stdio.py) | Stdio transport, dual framing, CLI `main` / `parse_args`. |
| [src/server_impl/http.py](../mcp/src/server_impl/http.py) | FastAPI app, `POST /mcp`, HTTP CLI `main`. |
| [src/server_impl/responses.py](../mcp/src/server_impl/responses.py) | `tool_success`, `tool_error`, `require_dict` payload shaping. |
| [src/server_impl/completion.py](../mcp/src/server_impl/completion.py) | `CompletionMixin` and `rank_completion_candidates`. |
| [src/server_impl/types.py](../mcp/src/server_impl/types.py) | Frozen `ToolSpec` dataclass + `supports_background` property. |
| [src/adapter/process.py](../mcp/src/adapter/process.py) | `ProcessRunner`, `CommandResult`, process-group termination, output capping. |
| [src/adapter/chehab_runner_impl/runner.py](../mcp/src/adapter/chehab_runner_impl/runner.py) | `ChehabRunner` composed from the three mixins. |
| [src/adapter/chehab_runner_impl/base.py](../mcp/src/adapter/chehab_runner_impl/base.py) | `RunnerBaseMixin`: shared state, locks, path + file helpers, `_run`. |
| [src/adapter/chehab_runner_impl/workflows.py](../mcp/src/adapter/chehab_runner_impl/workflows.py) | `RunnerWorkflowMixin`: build/compile/egraph/RL/veclang execution. |
| [src/adapter/chehab_runner_impl/introspection.py](../mcp/src/adapter/chehab_runner_impl/introspection.py) | `RunnerIntrospectionMixin`: read-only inspection tools. |
| [src/adapter/chehab_runner_impl/parsing.py](../mcp/src/adapter/chehab_runner_impl/parsing.py) | Regex parsers for compile/HE metrics and egraph stdout. |
| [src/adapter/chehab_runner_impl/veclang_parser.py](../mcp/src/adapter/chehab_runner_impl/veclang_parser.py) | Pure-Python VecLang S-expression syntax/arity checker. |
| [src/adapter/chehab_runner_impl/types.py](../mcp/src/adapter/chehab_runner_impl/types.py) | `BenchmarkState` dataclass for per-benchmark session state. |
| [src/schema_models/args.py](../mcp/src/schema_models/args.py) | `StrictModel` base and all tool/prompt argument models. |
| [src/schema_models/outputs.py](../mcp/src/schema_models/outputs.py) | All tool output models, plus background/error envelopes. |
| [pyproject.toml](../mcp/pyproject.toml) | Package metadata, deps, optional `http`/`dev` extras, console scripts. |
| [README.md](../mcp/README.md) | User-facing operational guide. |

## 3. The Protocol Layer (`server_impl/`)

### 3.1 ChehabMCPServer dispatch ([core.py](../mcp/src/server_impl/core.py))

`ChehabMCPServer.__init__` ([core.py:36](../mcp/src/server_impl/core.py#L36)) builds the `ChehabRunner`, a `JobManager`, the `ResourceProvider`, the `PromptProvider`, tracks two lifecycle flags (`_initialize_received`, `_initialized`), and constructs the tool registry. `close()` shuts the job manager down.

Entry point:

```python
def handle_jsonrpc_message(self, message: Any) -> list[dict[str, Any]]
```

It accepts a single message or a JSON-RPC batch list. An empty batch returns a single `INVALID_REQUEST` error. Each item is routed through `_handle_single`, which returns `None` for notifications. The transport writes only the non-`None` responses.

`_validate_message` ([core.py:351](../mcp/src/server_impl/core.py#L351)) enforces the envelope: the message must be a dict, `jsonrpc == "2.0"`, and `method` must be a string. A message with no `"id"` key is treated as a notification (`is_notification = "id" not in message`), and the server never emits a response for one, even on error.

Method routing in `_handle_single` ([core.py:71](../mcp/src/server_impl/core.py#L71)):

- **`initialize`** -> `_handle_initialize`. Rejected with `INVALID_REQUEST` if already received. Sets `_initialize_received`.
- **`notifications/initialized`** -> sets `_initialized`; rejected if `initialize` was not received first. Returns `None`.
- **`notifications/cancelled`** -> `_handle_cancelled` (currently a no-op; see below). Returns `None`.
- **`ping`** -> returns `{}`. Allowed before `notifications/initialized`.
- Everything below requires `_initialized` to be true, else `INVALID_REQUEST` "Server not initialized."
- **`tools/list`** -> `{"tools": self._list_tools()}`.
- **`tools/call`** -> `_handle_tools_call(params)`.
- **`resources/list`**, **`resources/templates/list`**, **`resources/read`** -> delegated to `ResourceProvider`; read errors map to `RESOURCE_NOT_FOUND` (-32002).
- **`prompts/list`**, **`prompts/get`** -> delegated to `PromptProvider`; unknown prompt maps to `INVALID_PARAMS`.
- **`completion/complete`** -> `_handle_completion` (from `CompletionMixin`).
- Unknown method -> `METHOD_NOT_FOUND`.

Error handling ([core.py:172](../mcp/src/server_impl/core.py#L172)): a raised `JsonRpcError` becomes a `make_error` with its code/message/data; any other exception becomes `INTERNAL_ERROR`. Notifications never get an error response.

#### Initialize handshake and protocol-version negotiation

`_handle_initialize` ([core.py:196](../mcp/src/server_impl/core.py#L196)) reads `params.protocolVersion`. The accepted set is `ACCEPTED_PROTOCOL_VERSIONS = {"2025-11-25", "2025-06-18"}` ([constants.py:6](../mcp/src/constants.py#L6)). A present-but-unaccepted version raises `INVALID_PARAMS`. When the client version is accepted the server **echoes it back** (so e.g. OpenAI Codex sending `2025-06-18` gets `2025-06-18`); otherwise it returns `SUPPORTED_PROTOCOL_VERSION` (`2025-11-25`). The response advertises `serverInfo` (`chehab-mcp` / `0.1.0`) and capabilities for `tools`, `resources` (no subscribe, no listChanged), `prompts`, and `completions`, plus a human-readable `instructions` string.

#### tools/list

`_list_tools` ([core.py:235](../mcp/src/server_impl/core.py#L235)) emits, per tool: `name`, `description`, `inputSchema` (`args_model.model_json_schema()`), `outputSchema`, and an `annotations` block mapping the `ToolSpec` flags to MCP hints: `readOnlyHint=read_only`, `destructiveHint=destructive`, `idempotentHint=read_only`, `openWorldHint=open_world`. `_tool_output_schema` ([core.py:319](../mcp/src/server_impl/core.py#L319)) builds a `oneOf` of the normal output schema, the `BackgroundToolAcceptedOutput` schema (only if the tool supports background), and `ToolErrorOutput`.

#### tools/call (including the background-job path)

`_handle_tools_call` ([core.py:254](../mcp/src/server_impl/core.py#L254)):

1. Require string `params.name`; unknown tool -> `INVALID_PARAMS`.
2. Coerce missing/null `arguments` to `{}`; non-dict -> `INVALID_PARAMS`.
3. `parsed = spec.args_model.model_validate(arguments)`. A Pydantic `ValidationError` becomes `INVALID_PARAMS` with `data` from `_summarize_validation_errors` (first 10 errors, with a `truncated` count).
4. If the parsed model has a `timeout_seconds` field that is `None`, it is filled with `config.default_timeout_seconds` via `model_copy`.
5. `should_background = bool(getattr(parsed, "background", False))`.
6. **Background path**: submit a job to the `JobManager` with `fn=lambda cancel_event: spec.handler(parsed, cancel_event)`, build `{job_id, status, background: True}`, validate it through `BackgroundToolAcceptedOutput`, and return `tool_success`.
7. **Synchronous path**: call `spec.handler(parsed, None)`, validate the returned dict through `spec.output_model`, return `tool_success`.

Tool-level error shaping (all returned as `isError: true` payloads, not JSON-RPC errors):

- A Pydantic `ValidationError` on the **output** means the handler returned something not matching its declared schema -> `ToolErrorOutput` with `error: "Tool output did not match declared output schema"`, `tool`, and `details`.
- `ValidationError` / `ToolExecutionError` / `ValueError` -> `ToolErrorOutput` with `error=str(exc)` and `tool`; a `ToolExecutionError` also merges its `.payload` (e.g. the failing `CommandResult`).

#### notifications/cancelled

`_handle_cancelled` ([core.py:184](../mcp/src/server_impl/core.py#L184)) is intentionally a no-op: there is no 1:1 mapping between JSON-RPC request ids and background jobs. Clients should cancel via the `chehab.cancel_job` tool instead.

#### resources/read, prompts/get, completion/complete

`resources/read` validates string `params.uri`, calls `ResourceProvider.read_resource`, and wraps `ValidationError`/`ValueError` into `RESOURCE_NOT_FOUND`. `prompts/get` validates string `name` and dict `arguments`, then calls `PromptProvider.get_prompt`. `completion/complete` is handled by the mixin (below).

### 3.2 ToolSpec ([types.py](../mcp/src/server_impl/types.py))

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel, Event | None], dict[str, Any]]
    output_model: type[BaseModel]
    read_only: bool
    destructive: bool
    open_world: bool

    @property
    def supports_background(self) -> bool:
        return "background" in self.args_model.model_fields
```

The handler takes the parsed args model plus an optional cancellation `Event` and returns a plain dict. `supports_background` is derived purely from whether the args model declares a `background` field (which it does only via `JobControlMixin`).

### 3.3 Response shaping ([responses.py](../mcp/src/server_impl/responses.py))

`tool_success(payload)` and `tool_error(payload)` both return the MCP `tools/call` result shape: a `content` array with a single `text` item (the payload pretty-printed as JSON), plus `structuredContent` (the raw dict), plus `isError`. `require_dict(value)` raises `JsonRpcError(INVALID_PARAMS, ...)` if a `params` slot is not an object.

### 3.4 Completion ([completion.py](../mcp/src/server_impl/completion.py))

`rank_completion_candidates(candidates, query, limit=100)` de-dupes and sorts, then ranks prefix matches before substring matches (case-insensitive), and returns `{values, total, hasMore}`.

`CompletionMixin._handle_completion` ([completion.py:36](../mcp/src/server_impl/completion.py#L36)) dispatches on `ref.type`:

- **`ref/prompt`** -> `_complete_prompt_argument`: completes `benchmark` from the live benchmark list; for `suggest_optimization_config`, completes `optimization_method` (`egraph`/`rl`) and `slot_count` (`1,2,4,8,16,32`).
- **`ref/resource`** -> `_complete_resource_argument`: for the artifact template, completes `name` (benchmarks) and `artifact` (`ALLOWED_ARTIFACTS`); for the jobs-log template, completes `job_id`.
- **`ref/tool`** -> `_complete_tool_argument`: a **non-standard extension**. Completes `benchmark`, `artifact` (for `chehab.get_artifact`), `optimization_method` (`0`/`1` for `chehab.compile_benchmark`), and `tokenizer_type` (`dynamic`/`bpe` for `chehab.rl_optimize`).

### 3.5 Stdio transport ([stdio.py](../mcp/src/server_impl/stdio.py))

The stdio transport auto-detects per message between two framings:

- **NDJSON** (`FRAMING_NDJSON`): one JSON object per `\n`-terminated line. This is the modern MCP stdio default and what the server emits before observing any inbound frame.
- **Content-Length** (`FRAMING_CONTENT_LENGTH`): LSP-style `Content-Length: N\r\n\r\n<body>`, retained for backward compatibility.

`read_jsonrpc_message_auto` ([stdio.py:141](../mcp/src/server_impl/stdio.py#L141)) skips blank lines, then uses `_looks_like_header` (line starts with `C`/`c` and contains `:`) to decide. If a header is detected it reads the body via `_read_content_length_body`, which enforces `max_content_length`; otherwise it parses the line itself as NDJSON. It returns `(message, framing)`. A decode failure after committing to a framing raises `FramedReadError` carrying that framing so the error reply uses the same framing. `_readline_with_timeout` honors an optional `stdio_header_timeout_seconds` via `select.select` on the fd (falling back to plain `readline` for `BytesIO` in tests).

Writers: `write_jsonrpc_message` (Content-Length) and `write_jsonrpc_message_ndjson` (newline). `_write_with_framing` picks based on the most recently observed framing.

`run_stdio_server` ([stdio.py:198](../mcp/src/server_impl/stdio.py#L198)) constructs the server, defaults `current_framing` to NDJSON, then loops: read a message, route parse errors to `PARSE_ERROR` responses (in the current framing), break on EOF or idle `TimeoutError`, otherwise dispatch and write each response. `server.close()` runs in a `finally`.

CLI: `parse_args`/`main` accept `--workspace-root` (default `.`), `--build-dir` (`build`), `--egraphs-dir` (`egraphs`), `--default-timeout`, `--max-output-bytes`, `--max-content-length`, `--max-workers`, `--cleanup-tmp-files`/`--no-cleanup-tmp-files`, `--cleanup-veclang-runs`/`--no-cleanup-veclang-runs`, and `--stdio-header-timeout`. Relative build/egraphs paths are resolved under the workspace root.

> Note: the stdio CLI's `--default-timeout` default comes from `DEFAULT_TIMEOUT_SECONDS` (`1800.0` in [constants.py:12](../mcp/src/constants.py#L12)). The README narrative mentions a `300` default for stdio; the code uses `1800.0`.

### 3.6 HTTP transport ([http.py](../mcp/src/server_impl/http.py))

`create_app(config)` builds a FastAPI app with one route, `POST /mcp`. FastAPI/uvicorn are imported lazily; if missing, a `RuntimeError` instructs the user to `uv sync --extra http`. The handler:

1. Rejects bodies whose `Content-Length` header exceeds `config.max_content_length` with HTTP **413** and an `INVALID_REQUEST` payload.
2. JSON parse failures return a `PARSE_ERROR` payload (HTTP 200, not 4xx).
3. Runs `server.handle_jsonrpc_message` in a worker thread via `asyncio.to_thread` (the dispatch is synchronous/blocking).
4. An empty response list returns HTTP **204** (e.g. for notifications). Otherwise it returns the list for a batch request or the single object for a single request.

The app `lifespan` calls `server.close()` on shutdown. `run_http_server` lazily imports `uvicorn` and serves. The HTTP CLI mirrors the stdio CLI but adds `--host`/`--port` and omits the stdio-only flags.

## 4. The Tool Registry

`build_tool_registry(server)` ([tool_registry.py:57](../mcp/src/server_impl/tool_registry.py#L57)) returns a `dict[str, ToolSpec]`. Each handler is a small lambda that unpacks the parsed args model and calls a `server.runner.*` method (or a `server._*` helper for job/artifact tools). The 24 tools, grouped by purpose:

### Build

| Tool | Description | Args model | Output model | read_only / destructive / open_world |
| --- | --- | --- | --- | --- |
| `chehab.configure_build` | Run CMake configure for the root project. | `ConfigureBuildArgs` | `ConfigureBuildOutput` | F / F / T |
| `chehab.build` | Build the configured project. | `BuildArgs` | `BuildOutput` | F / F / T |

### Benchmark

| Tool | Description | Args model | Output model | read_only / destructive / open_world |
| --- | --- | --- | --- | --- |
| `chehab.list_benchmarks` | List available benchmark targets. | `ListBenchmarksArgs` | `ListBenchmarksOutput` | T / F / F |
| `chehab.generate_io` | Generate benchmark IO fixtures via the generator script. | `GenerateIOArgs` | `GenerateIOOutput` | F / F / T |
| `chehab.compile_benchmark` | Run the benchmark executable to trigger CHEHAB compilation and collect metrics. | `CompileBenchmarkArgs` | `CompileBenchmarkOutput` | F / F / T |
| `chehab.build_he` | Build the generated HE code in the benchmark `he/` folder. | `BuildHEArgs` | `BuildHEOutput` | F / F / T |
| `chehab.run_he` | Run the generated HE executable; parse runtime/noise metrics. | `RunHEArgs` | `RunHEOutput` | F / F / T |

### Optimize

| Tool | Description | Args model | Output model | read_only / destructive / open_world |
| --- | --- | --- | --- | --- |
| `chehab.egraph_optimize` | Run the Rust egraph optimizer on one expression/input file. | `EgraphOptimizeArgs` | `EgraphOptimizeOutput` | F / F / T |
| `chehab.rl_optimize` | Run the RL optimizer on one expression/input file. | `RlOptimizeArgs` | `RlOptimizeOutput` | F / F / T |
| `chehab.run_veclang_expression` | Execute a VecLang expression through CHEHAB codegen and the SEAL runtime. | `RunVeclangExpressionArgs` | `RunVeclangExpressionOutput` | F / F / T |
| `chehab.run_veclang_expression_repeated` | Same as above, but run HE execution multiple times and return mean metrics. | `RunVeclangExpressionRepeatedArgs` | `RunVeclangExpressionRepeatedOutput` | F / F / T |
| `chehab.veclang_parse_check` | Parse-only VecLang syntax check (no Rust binary). | `VecLangParseCheckArgs` | `VecLangParseCheckOutput` | T / F / F |
| `chehab.list_optimization_options` | Enumerate the optimization config space (methods, ranges, flags, tokenizers). | `ListOptimizationOptionsArgs` | `OptimizationOptionsOutput` | T / F / F |

### Inspect

| Tool | Description | Args model | Output model | read_only / destructive / open_world |
| --- | --- | --- | --- | --- |
| `chehab.get_benchmark_source` | Return raw C/C++ source (and optional Python generator) for a benchmark. | `GetBenchmarkSourceArgs` | `GetBenchmarkSourceOutput` | T / F / F |
| `chehab.read_repo_file` | Read a file under `workspace_root`, bounded by `max_bytes`, traversal-guarded. | `ReadRepoFileArgs` | `ReadRepoFileOutput` | T / F / F |
| `chehab.grep` | Repo-wide regex search over source/docs/config files, bounded by `limit`. | `GrepArgs` | `GrepOutput` | T / F / F |
| `chehab.project_details` | Workspace/compiler details and build-readiness summary. | `ProjectDetailsArgs` | `ProjectDetailsOutput` | T / F / F |
| `chehab.collect_diagnostics` | Read-only diagnostics for project layout and benchmark build readiness. | `CollectDiagnosticsArgs` | `DiagnosticsOutput` | T / F / F |
| `chehab.symbol_lookup` | Search source files for a symbol; return exact match locations. | `SymbolLookupArgs` | `SymbolLookupOutput` | T / F / F |
| `chehab.get_artifact` | Read a benchmark artifact (logs, metrics, generated source). | `GetArtifactArgs` | `GetArtifactOutput` | T / F / F |

### Jobs

| Tool | Description | Args model | Output model | read_only / destructive / open_world |
| --- | --- | --- | --- | --- |
| `chehab.job_status` | Get status for a background tool call. | `JobStatusArgs` | `JobRecordOutput` | T / F / F |
| `chehab.cancel_job` | Request cancellation for a background tool call. | `CancelJobArgs` | `CancelJobOutput` | F / **T** / F |

Only the tools whose args models extend `JobControlMixin` (the Build, Benchmark, and the four Optimize execution tools - everything except the read-only inspect/jobs tools and `veclang_parse_check` / `list_optimization_options`) accept `background` and `timeout_seconds`, and so are the only ones that can return a `BackgroundToolAcceptedOutput`.

## 5. The Adapter Layer (`adapter/`)

`ChehabRunner` ([runner.py](../mcp/src/adapter/chehab_runner_impl/runner.py#L10)) is a thin class composed via multiple inheritance from three mixins, sharing the state established in `RunnerBaseMixin.__init__`.

### 5.1 ProcessRunner ([process.py](../mcp/src/adapter/process.py))

`ProcessRunner.run(command, cwd, timeout_seconds, cancel_event=None, env=None, check=True) -> CommandResult`:

- Spawns `subprocess.Popen` with `start_new_session=True` on POSIX (or `CREATE_NEW_PROCESS_GROUP` on Windows) so the whole process group can be signalled.
- Drains stdout/stderr on daemon threads into `_OutputCollector`, which caps each stream at `max_output_bytes` (default 2,000,000) and appends `\n\n[output truncated]` when exceeded.
- Poll loop (50 ms): if `cancel_event` is set, mark `cancelled` and `SIGTERM` the group; if elapsed >= timeout, mark `timed_out` and `SIGKILL` the group.
- `_terminate_process` escalates `SIGTERM` -> wait -> `SIGKILL` on the process group, with `proc.kill()`/`terminate()` fallbacks.
- Returns a `CommandResult` (`command, cwd, exit_code, stdout, stderr, duration_seconds, timed_out, cancelled`); `exit_code` defaults to `-9` if unknown.
- With `check=True`, a timeout, cancellation, or non-zero exit raises `CommandExecutionError(result=...)`.

### 5.2 RunnerBaseMixin ([base.py](../mcp/src/adapter/chehab_runner_impl/base.py))

Holds `config`, a `ProcessRunner`, a `_state_lock`, a `_benchmark_state: dict[str, BenchmarkState]`, and `_global_logs: dict[str, CommandResult]`. Key helpers:

- `global_status()` -> workspace/build/egraphs paths, the benchmark list, and serialized global logs (backs `chehab://config`).
- `_run(command, cwd, timeout_seconds, cancel_event)` -> calls `ProcessRunner.run(check=True)` and re-wraps `CommandExecutionError` as `ToolExecutionError` (with the failing result as `payload`, so the tool-level error reaches the client).
- `_validated_benchmark` -> `validate_benchmark_name` plus a membership check against `list_benchmarks()`.
- `_benchmark_build_dir` = `build_dir/benchmarks/<name>`; `_benchmark_he_dir` = `.../he`.
- `_create_temp_expression_file` writes the expression under `<workspace>/.mcp_tmp/`.
- `_write_inputs_file` / `_write_seed_io_file` author the `inputs.txt` and `fhe_io_example.txt` seed files for the VecLang runtime (the IO file validates per-symbol vector lengths against `input_slot_count`).
- `_copy_he_template_files` copies `CMakeLists.txt, main.cpp, utils.cpp, utils.hpp` from `benchmarks/veclang_runtime/he_template/` into a run's `he/` dir.
- `_read_generated_he_file` reads `_gen_he_fhe.{cpp,hpp}` from the benchmark `he/` dir.

### 5.3 RunnerWorkflowMixin ([workflows.py](../mcp/src/adapter/chehab_runner_impl/workflows.py))

Each workflow returns a plain dict matched to its output model, and records the last `CommandResult` in `_global_logs` or `BenchmarkState`. External-command mapping:

| Method | External command(s) | cwd |
| --- | --- | --- |
| `list_benchmarks()` | none; parses `add_subdirectory(benchmarks/<x>)` from the root `CMakeLists.txt`, falls back to listing `benchmarks/` dirs | - |
| `configure_build(cmake_args, build_dir, timeout, cancel)` | `cmake -S <workspace> -B <build_dir> <cmake_args...>` | workspace_root |
| `build(target, jobs, build_dir, timeout, cancel)` | `cmake --build <build_dir> [--target <t>] [-j <n>]` | workspace_root |
| `generate_io(benchmark, slot_count, ...)` | `<python> generate_<bench>.py --slot_count <n>` | benchmark build dir |
| `compile_benchmark(benchmark, vectorize_code, slot_count, optimization_method, window, call_quantifier, cse, const_folding, ...)` | `./<bench> <vectorize> <slot> <method> <window> <quant> <cse> <const>` (bools as `0`/`1`) | benchmark build dir |
| `build_he(benchmark, ...)` | `cmake -S . -B build` then `cmake --build build` | benchmark `he/` dir |
| `run_he(benchmark, ...)` | `./he/build/main` | `he/build` |
| `egraph_optimize(vector_width, initial_ruleset, input_file, expression, ...)` | `cargo run --release --bin egraphs-vectorization -- <input> <vector_width> <initial_ruleset>` | egraphs_dir |
| `rl_optimize(input_file, expression, tokenizer_type, ...)` | `env PYTHONPATH=<RL>:<RL/pytrs> MPLCONFIGDIR=<tmp> <python> -m fhe_rl --tokenizer_type <t> run <input> <output>` | `RL/` |
| `run_veclang_expression(...)` | egraph vectorizer, then `veclang_runtime`, then HE `cmake` configure+build, then `he/build/main` | per-run dirs |
| `run_veclang_expression_repeated(...)` | one full veclang run, then N-1 reruns of `he/build/main` | per-run dirs |

Notable behaviors:

- `_run_egraph_vectorizer` runs the cargo binary and parses its stdout via `extract_egraph_stdout_payload` into `(CommandResult, vectorized_expression, metadata_line, metadata)`.
- `egraph_optimize` / `rl_optimize` require exactly one of `input_file` / `expression` (enforced at the schema level); a temp expression file is created and removed in a `finally`. `rl_optimize` prefers `<workspace>/.venv_rl/bin/python` when present, builds `PYTHONPATH` only from workspace-controlled paths, parses the optimizer's output file (line 1 = optimized expression, line 2 = vector sizes), and respects `cleanup_tmp_files`.
- `run_veclang_expression` ([workflows.py:406](../mcp/src/adapter/chehab_runner_impl/workflows.py#L406)) builds a fresh `build/veclang_runs/<uuid>/` tree, writes `expression.txt`, runs the egraph vectorizer, writes `vectorized_code.txt`, extracts symbols (`extract_expression_symbols`), writes `inputs.txt` + `fhe_io_example.txt`, copies HE templates, runs `veclang_runtime` codegen, configures/builds the HE program, runs `he/build/main`, parses HE metrics, and appends an agentic trace line (`_append_mcp_trace`, controlled by `AGENTIC_TRACE_DIR`). The run dir is removed on failure or when `cleanup_veclang_runs` is set (unless `_keep_run_dir=True`).
- `run_veclang_expression_repeated` ([workflows.py:546](../mcp/src/adapter/chehab_runner_impl/workflows.py#L546)) requires `execution_runs >= 2`, performs one full run with `_keep_run_dir=True`, then reruns `he/build/main` `execution_runs-1` more times, and computes `he_metrics_mean` (mean of `execution_time_ms` and `remaining_noise_budget` across runs, ignoring `None`). It cleans up the run dir afterward.
- `get_benchmark_artifact(benchmark, artifact)` ([workflows.py:640](../mcp/src/adapter/chehab_runner_impl/workflows.py#L640)) returns session-scoped data from `BenchmarkState` for log/metric artifacts, or reads `generated-he-cpp` / `generated-he-hpp` from disk. Missing session data raises `ValidationError` ("Artifact not available").

### 5.4 RunnerIntrospectionMixin ([introspection.py](../mcp/src/adapter/chehab_runner_impl/introspection.py))

All read-only and filesystem-only (no subprocesses):

- `project_details()` -> workspace paths, benchmark list/count, a source-file-type summary (`cpp/python/rust/cmake`), and `build_readiness` counts (`configured/compiled/he_ready` benchmarks).
- `collect_diagnostics(benchmark=None)` -> a list of `{severity, code, message, ...}` entries for missing top-level CMake, missing egraphs dir, missing benchmark sources/build dirs/executables, missing HE binaries, and missing session compile records or depth metrics.
- `veclang_parse_check(expression)` -> `{ok, error, head, top_arity}`; never raises (catches `VecLangParseError`).
- `list_optimization_options()` -> the canonical config space; module-level constants (`_OPTIMIZATION_METHODS`, `_RULESET_RANGE`, `_VECTOR_WIDTH_RANGE`, `_WINDOW_RANGE`, `_SLOT_COUNT_RANGE`, `_TOGGLE_FLAGS`, `_RL_TOKENIZERS`) are kept in sync with `schema_models/args.py` and asserted by the test suite.
- `get_benchmark_source(benchmark, include_generator=True)` -> reads C/C++ source files (and optional `.py` generator) from `benchmarks/<name>/`, capping each at 512 KiB.
- `symbol_lookup(symbol, limit)` -> word-boundary regex search across `_collect_source_files()`, returning `{path, line, column, context}` and a `has_more` flag.
- `read_repo_file(relative_path, max_bytes)` -> reads a file under `workspace_root`. Even though the schema already rejects absolute/`..`/drive-letter paths, it re-resolves and re-checks containment (defense in depth against symlink escape), reads at most `max_bytes` (+1 to detect truncation), and returns `{relative_path, content, size_bytes, truncated, absolute_path}`.
- `grep(pattern, path, case_sensitive, limit, context_lines, include_glob)` -> compiles the regex (invalid -> `ValidationError`), scopes to `path` or the default roots, filters by `include_glob` (`fnmatch`), and returns matches with before/after context, each line truncated at 512 chars.
- `_collect_source_files()` walks `src`, `benchmarks`, `egraphs`, `mcp/src`, including `CMakeLists.txt` and a fixed set of source/text suffixes, de-duplicating by resolved path.

### 5.5 parsing.py and veclang_parser.py

[parsing.py](../mcp/src/adapter/chehab_runner_impl/parsing.py) holds the regexes and three parsers:

- `parse_compile_metrics(stdout)` -> `{compile_time_ms, depth, multiplicative_depth}`. `compile_time_ms` is the first `<n> ms` match; `depth`/`multiplicative_depth` come from a `max: (d, md)` pattern.
- `parse_he_metrics(output)` -> `{execution_time_ms, remaining_noise_budget}`. Execution time prefers `execution_time_(ms): <n>` then falls back to the generic `ms` regex. Noise budget prefers `Remaining_noise_budget: <n>`; otherwise it parses a per-ciphertext info table (`name: a, b, c`) and takes the **minimum** of the second column across rows.
- `extract_egraph_stdout_payload(stdout)` -> the last two non-empty stdout lines are the vectorized expression and a 4-integer metadata line parsed into `{slot_count, vector_size, stop_reached, egraph_iteration}`.
- `extract_expression_symbols(expression)` -> identifier tokens minus a reserved VecLang symbol set (`Vec`, `VecAdd`, `Rot`, etc.), de-duplicated.

[veclang_parser.py](../mcp/src/adapter/chehab_runner_impl/veclang_parser.py) is a pure-Python S-expression parser mirroring `egraphs/src/veclang.rs`. `VECLANG_HEADS` maps each operator head to a `(min_arity, max_arity)` pair (`-` allows 1..2 for Neg/Minus, `Vec` is unbounded). `parse_check(source)` tokenizes, recursively validates shape and arity, and returns a `_ParseOutcome(head, top_arity)` or raises `VecLangParseError`. It validates syntax only - it never rewrites or evaluates - and the Rust parser is authoritative if the two disagree.

## 6. Schemas (`schema_models/`)

### 6.1 StrictModel base

```python
class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
```

Every args and output model (except `ToolErrorOutput`, which is `extra="allow"` so it can merge a `ToolExecutionError.payload`) extends `StrictModel`, so unknown fields are rejected. This is what lets `tools/call` return a precise `INVALID_PARAMS` for typo'd arguments and a "did not match declared output schema" error when a handler drifts.

`JobControlMixin` adds the two execution controls inherited by every long-running tool:

```python
class JobControlMixin(StrictModel):
    background: bool = Field(default=False)
    timeout_seconds: float | None = Field(default=None, ge=1.0, le=86400.0)
```

### 6.2 Representative args models

```python
class CompileBenchmarkArgs(JobControlMixin):
    benchmark: str
    vectorize_code: bool = True
    slot_count: int = Field(default=4, ge=1, le=65536)
    optimization_method: Literal[0, 1] = 0      # 0 = egraph, 1 = RL
    window: int = Field(default=0, ge=0, le=4096)
    call_quantifier: bool = True
    cse: bool = True
    const_folding: bool = True

class EgraphOptimizeArgs(JobControlMixin):
    vector_width: int = Field(ge=1, le=2048)
    initial_ruleset: int = Field(default=2, ge=0, le=256)
    input_file: str | None = None
    expression: str | None = None
    # model_validator(mode="after"): exactly one of input_file / expression

class RunVeclangExpressionRepeatedArgs(JobControlMixin):
    expression: str = Field(min_length=1)
    vector_width: int = Field(default=4, ge=1, le=2048)
    initial_ruleset: int = Field(default=2, ge=0, le=256)
    input_slot_count: int = Field(default=1, ge=1, le=8192)
    default_input_value: int = Field(default=1)
    input_values: dict[str, int | list[int]] = Field(default_factory=dict)
    execution_runs: int = Field(default=10, ge=2, le=200)

class VecLangParseCheckArgs(StrictModel):
    expression: str = Field(min_length=1)
```

`EgraphOptimizeArgs` and `RlOptimizeArgs` both use an `@model_validator(mode="after")` to enforce "exactly one of `input_file` / `expression`". `GetArtifactArgs` uses a `@field_validator` to reject any `artifact` not in `ALLOWED_ARTIFACTS`. `ReadRepoFileArgs` and `GrepArgs` use `@field_validator` to strip/normalize paths and reject absolute paths, drive letters, and `..` segments. `GrepArgs.limit` is capped at 200 and `context_lines` at 5.

### 6.3 Representative output models

The metric fields the agent consumes are declared explicitly:

```python
class CompileMetricsOutput(StrictModel):
    compile_time_ms: float | None = None
    depth: int | None = None
    multiplicative_depth: int | None = None

class HEMetricsOutput(StrictModel):
    execution_time_ms: float | None = None
    remaining_noise_budget: int | None = None

class RepeatedHEMetricsMeanOutput(StrictModel):
    execution_time_ms: float | None = None
    remaining_noise_budget: float | None = None   # float (mean) here, int per-run
```

`CommandResultOutput` mirrors `ProcessRunner.CommandResult`. `EgraphMetadataOutput` holds `{slot_count, vector_size, stop_reached, egraph_iteration}`. `RunVeclangExpressionOutput` aggregates the egraph result/metadata, the vectorized expression, `inputs`, the codegen result, the HE build results, the HE run result, and `he_metrics`. `RunVeclangExpressionRepeatedOutput` adds `execution_runs`, `he_run_results`, `he_metrics_runs`, and `he_metrics_mean`. `VecLangParseCheckOutput` is `{ok, error, head, top_arity}`.

Protocol envelopes:

```python
class BackgroundToolAcceptedOutput(StrictModel):
    job_id: str
    status: str
    background: bool = True

class ToolErrorOutput(BaseModel):
    model_config = ConfigDict(extra="allow")
    error: str
    tool: str
```

## 7. Resources & Prompts

### 7.1 ResourceProvider ([resources.py](../mcp/src/resources.py))

Static resources (`list_resources`):

- `chehab://benchmarks` -> benchmark list plus workspace/build paths.
- `chehab://config` -> `runner.global_status()` (paths, benchmarks, recorded global logs).
- `chehab://jobs` -> all `JobRecord.to_public_dict()` entries.

Templated resources (`list_templates`):

- `chehab://benchmark/{name}/artifact/{artifact}` -> matched by `_BENCH_ARTIFACT_RE`, validated against `ALLOWED_ARTIFACTS`, served via `runner.get_benchmark_artifact`. Generated HE sources are `text/plain`; everything else is `application/json`.
- `chehab://jobs/{job_id}/log` -> matched by `_JOB_LOG_RE`, returns the public job record plus stored `logs`.

`read_resource` raises `ValueError` for unknown URIs/artifacts/jobs, which `core.py` maps to `RESOURCE_NOT_FOUND`.

### 7.2 PromptProvider ([prompts.py](../mcp/src/prompts.py))

Two prompts:

- `analyze_compile_failure` (required `benchmark`; optional `exit_code`, `stdout`, `stderr`) -> a user message instructing the model to diagnose a CHEHAB compile failure (root cause, failing stage, validation commands). Args validated via `PromptCompileFailureArgs`.
- `suggest_optimization_config` (required `benchmark`; optional `slot_count`, `optimization_method` of `egraph`/`rl`) -> a user message asking for `vectorize_code`, `optimization_method`, `cse`, `const_folding`, and reasoning. Args validated via `PromptOptimizeArgs`.

## 8. Background Jobs ([jobs.py](../mcp/src/jobs.py))

`JobState` is `queued | running | succeeded | failed | cancelled`. `JobRecord` carries the public fields (`job_id, tool_name, params, status, timestamps, result, error, cancellation_requested`) plus a private `threading.Event` and `Future`; `to_public_dict()` omits the private fields and the `logs` list (which is added explicitly by the jobs-log resource).

`JobManager` wraps a `ThreadPoolExecutor` (default 4 workers, thread prefix `chehab-mcp-job`) guarded by a single lock:

- `submit(tool_name, params, fn)` creates a `QUEUED` record, then schedules a `runner()` that flips to `RUNNING`, calls `fn(record._cancel_event)`, and sets `SUCCEEDED`/`FAILED`/`CANCELLED` based on the cancel event and any exception. Error text is truncated to `max_error_length` (default 5,000). `finished_at` is always stamped.
- `get(job_id)`, `list()` (sorted by `created_at`).
- `cancel(job_id)` sets `cancellation_requested`, sets the cancel event, and calls `future.cancel()` if still queued/running. Cancellation is cooperative: `ProcessRunner` checks the event in its poll loop and `SIGTERM`s the process group, but external processes that ignore it may still need time to exit.
- `shutdown()` signals every in-flight job, then drains the pool with `cancel_futures=True`, waiting up to `shutdown_timeout_seconds` (default 10) on a daemon waiter thread before detaching so a runaway subprocess cannot pin the caller forever.

## 9. Security & Limits

### 9.1 Path and benchmark validation ([security.py](../mcp/src/security.py))

- `validate_benchmark_name(name)` requires `^[A-Za-z0-9_]+$`.
- `ensure_within_root(root, path)` resolves both and requires the target to be the root or have the root among its parents.
- `resolve_workspace_path(root, candidate, must_exist=False)` joins relative candidates under the root, enforces containment, and optionally requires existence. This guards `input_file` and custom `build_dir` arguments.

Layered on top, the schema-level validators in `ReadRepoFileArgs` / `GrepArgs` reject absolute paths, drive letters, and `..` before any filesystem access, and `read_repo_file` / `grep` re-verify containment after resolving (symlink defense).

### 9.2 ServerConfig limits ([config.py](../mcp/src/config.py), [constants.py](../mcp/src/constants.py))

| Field | Default | Meaning |
| --- | --- | --- |
| `default_timeout_seconds` | `1800.0` | Per-command timeout; fills a tool's `timeout_seconds` when omitted. |
| `max_output_bytes` | `2_000_000` | Per-stream stdout/stderr capture cap. |
| `max_content_length` | `8_000_000` | Max accepted JSON-RPC body (stdio header and HTTP 413). |
| `max_workers` | `4` | Background job thread pool size. |
| `cleanup_tmp_files` | `True` | Delete per-call RL optimizer temp outputs. |
| `cleanup_veclang_runs` | `True` | Delete per-call `build/veclang_runs/<uuid>/` dirs. |
| `max_error_message_length` | `5_000` | Truncation cap on job error strings. |
| `stdio_header_timeout_seconds` | `None` | Optional idle timeout for stdin header reads. |
| `job_shutdown_timeout_seconds` | `10.0` | Wait budget when draining the job pool. |
| `protocol_version` | `2025-11-25` | Advertised protocol version. |

## 10. Running & Configuration

The package ([pyproject.toml](../mcp/pyproject.toml)) declares two console scripts:

- `chehab-mcp-server = "server_impl.stdio:main"` - stdio transport (default for local MCP clients).
- `chehab-mcp-server-http = "server_impl.http:main"` - FastAPI HTTP transport.

Runtime dep: `pydantic>=2.6`. Extras: `http` (`fastapi`, `uvicorn`) and `dev` (`pytest`). Source root is `src/` (the top-level modules are exposed as `py-modules`, and `adapter`/`schema_models`/`server_impl` as packages).

Stdio:

```bash
cd mcp
uv sync --extra dev
uv run chehab-mcp-server --workspace-root .. --build-dir ../build --egraphs-dir ../egraphs
```

HTTP:

```bash
cd mcp
uv sync --extra http --extra dev
uv run chehab-mcp-server-http --workspace-root .. --build-dir ../build --egraphs-dir ../egraphs --host 127.0.0.1 --port 8000
```

Common CLI flags (both transports): `--workspace-root`, `--build-dir`, `--egraphs-dir`, `--default-timeout`, `--max-output-bytes`, `--max-content-length`, `--max-workers`, `--cleanup-tmp-files`/`--no-cleanup-tmp-files`, `--cleanup-veclang-runs`/`--no-cleanup-veclang-runs`. Stdio adds `--stdio-header-timeout`; HTTP adds `--host`/`--port`. Relative `--build-dir`/`--egraphs-dir` are resolved under the workspace root in `main`.

Environment variables read by the runner: `AGENTIC_TRACE_DIR` (default `results`) and `AGENTIC_BENCHMARK_NAME` control the agentic trace appended by `run_veclang_expression`.

Lifecycle a client must follow: `initialize` -> `notifications/initialized` -> any other method. `ping` works before `notifications/initialized`; all other non-handshake methods require it.

## 11. Testing

The suite under [mcp/tests/](../mcp/tests) uses a `fake_workspace` fixture ([conftest.py](../mcp/tests/conftest.py)) that builds a synthetic CHEHAB workspace (CMake, benchmark dirs, stub executables) in `tmp_path`. Coverage:

- **test_server.py** - the full MCP surface: `initialize` handshake, empty-batch `INVALID_REQUEST`, the "must send `notifications/initialized` first" gate, `ping` before init, init-ordering rejection, unsupported-protocol-version rejection, `tools/list` + `tools/call`, presence of `outputSchema` and the open-world hint, `completion/complete` for prompt/resource args, the introspection tools, a compile tool + resource read, `RESOURCE_NOT_FOUND` for a missing resource, the veclang and RL tools, the repeated-veclang tool, and timeout defaulting/override behavior.
- **test_runner.py** - runner workflows directly: benchmark listing, compile-metric parsing, HE-metric parsing (including the ciphertext info-table minimum), generated artifact reads, RL optimize from an expression, and that `run_veclang_expression` runs the egraph step before codegen, plus the repeated-mean computation.
- **test_mcp_gap_tools.py** - the "gap" tools: `veclang_parse_check` accept/reject/bare-literal cases, `list_optimization_options` bounds matching the schema validators and toggle/method coverage, `get_benchmark_source` (read, skip-generator, bad/unknown name), `read_repo_file` (bounded read, truncation, traversal/missing rejection), and `grep` (scoped matches, include_glob, limit/has_more, context lines, traversal/bad-regex rejection).
- **test_http_transport.py** - the FastAPI `POST /mcp` endpoint accepts a JSON-RPC `initialize`.
- **test_stdio_framing.py** - Content-Length round-trips (including tolerated leading blank lines), parse-error recovery, oversized-Content-Length rejection, NDJSON vs Content-Length auto-detection, the NDJSON writer, and that the server replies in NDJSON when the client uses NDJSON.
- **test_process.py** - `ProcessRunner` starts a new process group.

Run with `uv run pytest tests -q` from `mcp/`.

## Notable Gaps and Surprises

- **`notifications/cancelled` is a documented no-op.** MCP request-id cancellation does not map to the background job model; clients must use `chehab.cancel_job`.
- **Stdio `--default-timeout` is 1800s, not 300s.** The README narrative says the stdio CLI defaults to 300, but the code uses `DEFAULT_TIMEOUT_SECONDS = 1800.0` for both transports.
- **`OptimizationOptionsOutput`'s docstring comment says `slot_counts` max is 65536**, but `list_optimization_options` reports `_SLOT_COUNT_RANGE` max `8192` (matching `RunVeclangExpressionRepeatedArgs.input_slot_count`, not the wider `GenerateIOArgs.slot_count` range). The config-space tool intentionally tracks the agent's hot-path field.
- **Job `logs` are never populated.** `JobRecord.logs` exists and is surfaced by `chehab://jobs/{job_id}/log`, but no code path appends to it; it is always an empty list.
- **The optimization-config constants are hand-synced** with the Pydantic validators in `args.py`; the test suite asserts they stay aligned, so changing a `Field(ge=...)` bound without updating `introspection.py` will fail CI.
- **`ToolErrorOutput` is the one non-strict model** (`extra="allow"`), specifically so a `ToolExecutionError.payload` (e.g. the failing `CommandResult`) can be merged into the error response.
