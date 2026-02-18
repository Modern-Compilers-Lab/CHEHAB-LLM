# CHEHAB MCP Server

This folder is a standalone `uv` project for the CHEHAB MCP server.

## Run (stdio)

```bash
cd mcp
uv sync --extra dev
uv run chehab-mcp-server --workspace-root .. --build-dir ../build --egraphs-dir ../egraphs
```

The server uses MCP JSON-RPC over stdio with `Content-Length` framing.
It tolerates accidental leading blank lines before headers (useful for terminal/manual smoke tests).

## Run (HTTP)

```bash
cd mcp
uv sync --extra http --extra dev
uv run chehab-mcp-server-http --workspace-root .. --build-dir ../build --egraphs-dir ../egraphs --host 127.0.0.1 --port 8000
```

HTTP endpoint:

- `POST /mcp` (JSON-RPC payload)

## Source Layout

Structured implementation packages:

- `src/server_impl/`: MCP request handling, tool registry, completion logic, stdio transport/CLI
- `src/schema_models/`: split argument and output Pydantic models
- `src/adapter/chehab_runner_impl/`: CHEHAB runner internals split by concern (workflows, introspection, parsing, base helpers)

## Exposed MCP Methods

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

## Tools

- `chehab.list_benchmarks`
- `chehab.configure_build`
- `chehab.build`
- `chehab.generate_io`
- `chehab.compile_benchmark`
- `chehab.build_he`
- `chehab.run_he`
- `chehab.egraph_optimize`
- `chehab.rl_optimize`
- `chehab.run_veclang_expression`
- `chehab.run_veclang_expression_repeated`
- `chehab.project_details`
- `chehab.collect_diagnostics`
- `chehab.symbol_lookup`
- `chehab.job_status`
- `chehab.cancel_job`
- `chehab.get_artifact`

Long-running tools support `background=true` and can be tracked with `chehab.job_status`.

Tool metadata includes:
- `outputSchema` for structured result contracts
- annotations including `openWorldHint`

`chehab.run_veclang_expression` executes a VecLang expression end-to-end:
1. run egraph vectorization,
2. generate CHEHAB HE code via `veclang_runtime`,
3. build and run the generated SEAL executable,
4. return runtime/noise metrics.

`chehab.run_veclang_expression_repeated` is distinct from the single-run tool:
- same codegen/build flow as above
- executes the produced HE binary multiple times
- returns per-run metrics plus mean execution time/noise budget for better cost calculation

Inputs for `chehab.run_veclang_expression`:
- `expression` (required)
- `vector_width` and `initial_ruleset`
- `input_slot_count`, `default_input_value`, optional `input_values` overrides

Prerequisites:
- project built with `chehab.configure_build` + `chehab.build` (includes `veclang_runtime` target)
- SEAL available for HE build/run

## Resources

Static resources:

- `chehab://benchmarks`
- `chehab://config`
- `chehab://jobs`

Template resources:

- `chehab://benchmark/{name}/artifact/{artifact}`
- `chehab://jobs/{job_id}/log`

Supported `{artifact}` values:

- `generate-io-log`
- `compile-log`
- `compile-metrics`
- `he-build-log`
- `he-run-log`
- `he-run-metrics`
- `generated-he-cpp`
- `generated-he-hpp`

## Prompts

- `analyze_compile_failure`
- `suggest_optimization_config`

## Completions

`completion/complete` supports:
- prompt argument completion (`ref/prompt`) for benchmark names and optimization options
- resource template argument completion (`ref/resource`) for benchmark names, artifacts, and job IDs
- optional `ref/tool` extension for tool argument completion

## Tests

Run:

```bash
cd mcp
uv run pytest tests -q
```
