# CHEHAB MCP server

The CHEHAB MCP server exposes compiler, benchmark, optimization, and
homomorphic execution workflows through the Model Context Protocol (MCP). You
can run it over stdio or HTTP, inspect project state with resources and
prompts, and offload long-running actions to background jobs.

## What this server does

This server is a thin JSON-RPC layer over the existing CHEHAB workspace. It
does not implement the compiler itself. Instead, it maps MCP tool calls to the
commands and files that already exist in this repository, including CMake,
benchmark executables, the Rust egraph optimizer, the RL optimizer, and
generated SEAL-based HE runtimes.

- `chehab.configure_build` and `chehab.build` drive the top-level CMake build.
- `chehab.generate_io`, `chehab.compile_benchmark`, `chehab.build_he`, and
  `chehab.run_he` drive the benchmark pipeline.
- `chehab.egraph_optimize`, `chehab.rl_optimize`, and the VecLang execution
  tools expose optimization and runtime workflows.
- `chehab.project_details`, `chehab.collect_diagnostics`, and
  `chehab.symbol_lookup` expose read-only inspection helpers.
- `chehab.job_status`, `chehab.cancel_job`, and resources under `chehab://jobs`
  expose background job tracking.

## Source layout

The `mcp/` directory is a standalone `uv` project. The implementation is split
by responsibility so you can change the protocol layer without changing the
compiler workflows.

- `src/server_impl/` contains the JSON-RPC server, transport entrypoints, tool
  registry, response shaping, and completion handling.
- `src/adapter/chehab_runner_impl/` contains the runner that maps tools to
  workspace commands and files.
- `src/schema_models/` contains the Pydantic input and output schemas used for
  `inputSchema` and `outputSchema`.
- `src/resources.py` and `src/prompts.py` define MCP resources and prompts.
- `tests/` covers handshake behavior, transports, completions, and runner
  workflows.

## Requirements

The server depends on the repository layout and on the external tools required
by the workflow you call.

- Python 3.10 or later and `uv`.
- A valid CHEHAB workspace root with `CMakeLists.txt`.
- CMake and a working C/C++ toolchain for build and benchmark tools.
- Rust and Cargo for `chehab.egraph_optimize`.
- The `RL/` directory and its Python dependencies for `chehab.rl_optimize`.
- A built `build/benchmarks/veclang_runtime/veclang_runtime` target and
  SEAL-ready HE template files for the VecLang execution tools.

## Run the server

You can run the server over stdio for MCP clients that spawn a local process,
or over HTTP for clients that call a shared endpoint.

### Run over stdio

The stdio entrypoint speaks JSON-RPC over `Content-Length` framed stdin and
stdout. This is the default transport for local MCP client integration.

1. Change to the `mcp/` directory.
2. Install dependencies.
3. Start the server.

```bash
cd mcp
uv sync --extra dev
uv run chehab-mcp-server \
  --workspace-root .. \
  --build-dir ../build \
  --egraphs-dir ../egraphs
```

The repository also includes `mcp/scripts/chehab_mcp_wrapper.sh`, which starts
the stdio server with a fixed workspace root.

### Run over HTTP

The HTTP entrypoint wraps the same server in FastAPI and exposes one JSON-RPC
endpoint.

1. Change to the `mcp/` directory.
2. Install the HTTP extra.
3. Start the server.

```bash
cd mcp
uv sync --extra http --extra dev
uv run chehab-mcp-server-http \
  --workspace-root .. \
  --build-dir ../build \
  --egraphs-dir ../egraphs \
  --host 127.0.0.1 \
  --port 8000
```

The HTTP transport exposes `POST /mcp`. A request that does not produce a
JSON-RPC response, such as `notifications/initialized`, returns HTTP `204`.

## Configuration

Both entrypoints accept the same workspace and execution settings, with one
important default difference for timeouts.

- `--workspace-root` sets the project root.
- `--build-dir` sets the build directory. If you pass a relative path, the
  server resolves it under `workspace-root`.
- `--egraphs-dir` sets the Rust optimizer directory. If you pass a relative
  path, the server resolves it under `workspace-root`.
- `--max-output-bytes` limits captured stdout and stderr per command. The
  default is `2000000`.
- `--max-content-length` limits accepted JSON-RPC body size. The default is
  `8000000`.
- `--max-workers` sets the thread pool size for background jobs. The default is
  `4`.
- `--default-timeout` sets the per-command timeout in seconds. The stdio CLI
  defaults to `300`, while the HTTP CLI defaults to `1800`.

The server also validates paths and benchmark names before executing tools.

- File paths resolved from tool arguments must stay inside `workspace-root`.
- Benchmark names must match `[A-Za-z0-9_]+`.
- Tools that read `input_file` reject paths outside the workspace.

## MCP lifecycle and behavior

The server implements a small, explicit MCP surface. Clients must complete the
MCP handshake before calling tools, resources, prompts, or completions.

1. Call `initialize`.
2. Send `notifications/initialized`.
3. Call the other MCP methods.

The server currently supports these protocol versions:

- `2025-11-25`
- `2025-06-18`

When a client sends one of those versions in `initialize`, the server echoes
the same version back in the handshake response. This keeps older clients from
rejecting the negotiation result.

The server supports these MCP methods:

- `initialize`
- `ping`
- `tools/list`
- `tools/call`
- `resources/list`
- `resources/templates/list`
- `resources/read`
- `prompts/list`
- `prompts/get`
- `completion/complete`

A few implementation details matter when you integrate a client:

- `ping` works even before `notifications/initialized`.
- `tools/call` returns both human-readable `content` and machine-readable
  `structuredContent`.
- `tools/list` exposes both `inputSchema` and `outputSchema` for each tool.
- Long-running tools can return a background job record instead of their normal
  output.
- Batch JSON-RPC requests are supported.
- The stdio transport tolerates accidental blank lines before headers.

## Tool reference

The tool surface is split between execution workflows, optimization helpers,
and read-only inspection utilities.

### Build and benchmark tools

These tools map directly to the normal CHEHAB build and benchmark flow.

- `chehab.list_benchmarks` returns benchmark names discovered from
  `CMakeLists.txt` or the `benchmarks/` directory.
- `chehab.configure_build` runs `cmake -S <workspace> -B <build_dir>` and
  returns the command record plus the resolved build directory.
- `chehab.build` runs `cmake --build <build_dir>` and optionally accepts
  `target` and `jobs`.
- `chehab.generate_io` runs `generate_<benchmark>.py --slot_count <n>` from the
  benchmark build directory, or from the benchmark source directory if the
  build copy does not exist yet.
- `chehab.compile_benchmark` runs the benchmark executable with the CHEHAB
  compiler arguments shown below:

  ```text
  ./<benchmark> <vectorize_code> <slot_count> <optimization_method> <window> \
    <call_quantifier> <cse> <const_folding>
  ```
- `chehab.build_he` configures and builds the generated `he/` subproject for a
  benchmark with CMake.
- `chehab.run_he` runs `he/build/main` and parses execution time plus remaining
  noise budget from the command output.

Most of these tools accept two common execution controls:

- `background` starts the tool in the job manager instead of waiting for the
  full result.
- `timeout_seconds` overrides the server's default per-command timeout.

For `chehab.compile_benchmark`, `optimization_method` uses numeric values:
`0` for egraph and `1` for RL.

### Optimization and VecLang tools

These tools expose the Rust optimizer, the RL optimizer, and an end-to-end
VecLang execution pipeline.

- `chehab.egraph_optimize` runs
  `cargo run --release --bin egraphs-vectorization -- <input> <vector_width> <initial_ruleset>`
  in `egraphs/`. You must provide exactly one of `input_file` or `expression`.
- `chehab.rl_optimize` runs
  `python -m fhe_rl --tokenizer_type <type> run <input> <output>` in `RL/`.
  You must provide exactly one of `input_file` or `expression`. The tool
  prefers `.venv_rl/bin/python` when that interpreter exists.
- `chehab.run_veclang_expression` creates a temporary run directory under
  `build/veclang_runs/<uuid>/`, writes the original `expression.txt`, runs the
  Rust egraph vectorizer to produce `vectorized_code.txt`, writes the seed IO
  files expected by the `veclang_runtime` benchmark, copies the HE template
  files, runs the code generator, builds the generated HE program, runs it, and
  returns the egraph, build, and HE metrics.
- `chehab.run_veclang_expression_repeated` performs the same setup once, then
  reruns the generated `he/build/main` executable `execution_runs` times and
  returns both per-run metrics and mean metrics.

The VecLang tools accept these notable arguments:

- `expression` is required for both VecLang execution tools.
- `input_slot_count`, `default_input_value`, and `input_values` control the
  generated seed IO file.
- `egraph_result` and `egraph_metadata` in the tool output describe the initial
  vectorization step before code generation and HE execution.
- `execution_runs` on
  `chehab.run_veclang_expression_repeated` must be between `2` and `200`.

### Introspection, jobs, and artifacts

These tools help clients inspect the project, retrieve logs, and coordinate
background work.

- `chehab.project_details` returns the workspace paths, benchmark list, source
  file counts, and build readiness counts.
- `chehab.collect_diagnostics` returns warnings and errors for missing CMake,
  missing build outputs, missing HE artifacts, and missing session-local
  compile records.
- `chehab.symbol_lookup` searches source files for an exact symbol match and
  returns path, line, column, and line context.
- `chehab.job_status` returns the public job record for a background task.
- `chehab.cancel_job` requests cooperative cancellation for a background task.
- `chehab.get_artifact` returns benchmark artifacts such as logs, metrics, and
  generated HE source files.

The artifact names accepted by `chehab.get_artifact` are:

- `generate-io-log`
- `compile-log`
- `compile-metrics`
- `he-build-log`
- `he-run-log`
- `he-run-metrics`
- `generated-he-cpp`
- `generated-he-hpp`

Most log and metric artifacts are session-scoped. They come from the server's
in-memory benchmark state and exist only after the corresponding tool has run
in the current server process. The generated `cpp` and `hpp` artifacts are
read from the benchmark's `he/` directory on disk.

## Background jobs

The server includes a small threaded job manager for long-running tool calls.
This lets clients start an operation, poll it later, and fetch detailed logs
only when needed.

When a tool is called with `background: true`, the immediate result is:

- `job_id`
- `status`
- `background: true`

Jobs move through these states:

- `queued`
- `running`
- `succeeded`
- `failed`
- `cancelled`

You can inspect background work in three ways:

- Call `chehab.job_status` for the current status and final result.
- Read `chehab://jobs` to list all known jobs.
- Read `chehab://jobs/{job_id}/log` to get the public job record plus stored
  logs.

Cancellation is cooperative. The server sets a cancellation event and asks the
worker future to cancel, but external processes that do not check the event may
still need time to exit.

## Resources, prompts, and completion

The server exposes read-only MCP resources and prompt templates in addition to
tools. This is useful for clients that separate execution from context loading.

### Resources

The static resources expose current server state without requiring tool calls.

- `chehab://benchmarks` returns the discovered benchmark list plus workspace and
  build paths.
- `chehab://config` returns the current runtime configuration and any global
  command logs recorded by the runner.
- `chehab://jobs` returns the current and completed background jobs.

The template resources expose benchmark artifacts and per-job log records.

- `chehab://benchmark/{name}/artifact/{artifact}`
- `chehab://jobs/{job_id}/log`

Benchmark artifacts are returned as `application/json`, except generated HE
source files, which are returned as `text/plain`.

### Prompts

The prompt surface is small and focused on compiler assistance.

- `analyze_compile_failure` builds a debugging prompt from a benchmark name,
  exit code, stdout, and stderr.
- `suggest_optimization_config` builds a prompt that asks for recommended
  compile settings for a benchmark, slot count, and optimization preference.

For `suggest_optimization_config`, `optimization_method` uses string values:
`egraph` or `rl`.

### Completion

The server implements `completion/complete` for prompt arguments, resource
template arguments, and one non-standard tool completion extension.

- `ref/prompt` completes benchmark names and prompt-specific arguments such as
  `optimization_method` and common slot counts.
- `ref/resource` completes benchmark names, artifact names, and known job IDs.
- `ref/tool` is a server extension that completes arguments such as
  `benchmark`, `artifact`, `optimization_method`, and `tokenizer_type`.

## Example requests

These examples show the minimal JSON-RPC flow over HTTP. The same payloads work
over stdio when framed with `Content-Length` headers.

### Initialize the session

The handshake must happen before tool, resource, or prompt calls.

```bash
curl -s http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
      "protocolVersion": "2025-11-25",
      "capabilities": {},
      "clientInfo": {
        "name": "example-client",
        "version": "0.1.0"
      }
    }
  }'
```

Then send the initialized notification:

```bash
curl -i http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "method": "notifications/initialized",
    "params": {}
  }'
```

### Call a tool

After initialization, you can call any listed tool.

```bash
curl -s http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {
      "name": "chehab.project_details",
      "arguments": {}
    }
  }'
```

### Start a background compile

Background execution is useful for longer build or optimization steps.

```bash
curl -s http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": 3,
    "method": "tools/call",
    "params": {
      "name": "chehab.compile_benchmark",
      "arguments": {
        "benchmark": "box_blur",
        "slot_count": 4,
        "optimization_method": 0,
        "background": true
      }
    }
  }'
```

Poll the returned job ID later:

```bash
curl -s http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": 4,
    "method": "tools/call",
    "params": {
      "name": "chehab.job_status",
      "arguments": {
        "job_id": "REPLACE_WITH_JOB_ID"
      }
    }
  }'
```

### Read a resource

Resources are useful when a client wants context without triggering new work.

```bash
curl -s http://127.0.0.1:8000/mcp \
  -H 'Content-Type: application/json' \
  -d '{
    "jsonrpc": "2.0",
    "id": 5,
    "method": "resources/read",
    "params": {
      "uri": "chehab://config"
    }
  }'
```

## Common gotchas

A few failures come directly from the current implementation and are worth
calling out up front.

- `Server not initialized` means the client skipped
  `notifications/initialized`.
- `veclang_runtime executable not found` means the top-level project was not
  built far enough for the VecLang runtime workflow.
- `HE executable not found` on `chehab.run_he` means `chehab.build_he` has not
  been run for that benchmark yet.
- `Artifact not available` usually means the artifact depends on in-memory
  state from the current server process.
- `Path ... is outside workspace root` means an `input_file` or custom build
  path failed the workspace containment check.

## Next steps

If you want to extend the server, start with
`mcp/src/server_impl/tool_registry.py` for the public tool surface and
`mcp/src/adapter/chehab_runner_impl/` for the command implementations. If you
want to validate behavior after changes, run the test suite from `mcp/` with
`uv run pytest tests -q`.
