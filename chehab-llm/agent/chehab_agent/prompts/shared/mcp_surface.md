# Chehab MCP tool surface

Every compile, vectorize, HE-execute, or project-inspection step goes
through the MCP server (`chehab.*`). Never fabricate metrics and never
reimplement a tool in-prompt. If a tool is not listed here it does not
exist on this server.

## Project introspection (read-only)

- `chehab.project_details` - workspace root, versions, build flags in
  effect.
- `chehab.collect_diagnostics` - recent build/run artefacts and any
  stale-state warnings.
- `chehab.list_benchmarks` - enumerable benchmarks under `benchmarks/`.
- `chehab.get_benchmark_source` - raw `.cpp` / `.hpp` / `.py` contents
  for a named benchmark. 512 KB per-file cap; benchmark names must
  match `[A-Za-z0-9_]+`.
- `chehab.list_optimization_options` - canonical enumeration of every
  compile-flag domain: `optimization_methods`, `rulesets`,
  `vector_widths`, `windows`, `slot_counts`, `toggle_flags`,
  `rl_tokenizers`.
- `chehab.symbol_lookup` - locate a symbol across the repo.
- `chehab.get_artifact` - fetch a build artefact by path.

## Expression-level (VecLang S-expressions)

- `chehab.veclang_parse_check` - syntax lint only; ~1 ms. Use this
  before paying for anything heavier.
- `chehab.egraph_optimize` - run the Rust egraph rewriter on an
  expression.
- `chehab.rl_optimize` - run the RL vectorizer on an expression.
- `chehab.run_veclang_expression` - compile + HE-execute one
  expression once. Returns `execution_time_ms` and
  `remaining_noise_budget`.
- `chehab.run_veclang_expression_repeated` - same, multiple runs with
  mean/stdev. Preferred for comparisons.

## Benchmark-level (C++/fheco DSL source)

- `chehab.generate_io` - regenerate input/output fixtures (usually
  after a `slot_count` change).
- `chehab.compile_benchmark` - compile a named benchmark with a
  7-flag configuration: `vectorize_code`, `slot_count`,
  `optimization_method`, `window`, `call_quantifier`, `cse`,
  `const_folding`.
- `chehab.configure_build`, `chehab.build` - CMake configure / build.
- `chehab.build_he`, `chehab.run_he` - build the generated HE target
  and execute it.

## Job management

- `chehab.job_status`, `chehab.cancel_job` - for long-running calls.

## Invariants the tools expect

- Keep `vector_width`, `input_slot_count`, `input_values` (or
  `default_input_value`), and `execution_runs` **fixed** across
  baseline and every candidate in the same comparison. Mismatched
  contexts produce incomparable metrics.
- Deduplicate candidates by canonical expression string **before**
  paying for any HE execution.
- When a tool returns a non-zero exit or a populated `stderr`, surface
  the error verbatim - do not paraphrase compile errors.
