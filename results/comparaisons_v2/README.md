# comparaisons_v2

Canonical merge of every benchmark variant (egraph, rl, fhe_evolve, claude_sonnet,
haiku, opencode_kimi, codex, …) into a single CSV per build date, with a
auto-derived failures worklist and per-method slices.

Replaces the ad-hoc `comparaisons/` tree where each subfolder held a partial CSV.

## Layout

```
comparaisons_v2/
  registry.yaml          # variant slug → source JSON/CSV. Single source of truth.
  Makefile               # `make all` rebuilds today's date folder
  src/                   # adapters, schema, merge/failures/slice/verify
  latest -> 2026-05-02   # symlink, always points at newest dated folder
  2026-05-02/
    all_methods.csv      # canonical merged table
    failures.csv         # only actionable failures (no_more_actions excluded)
    per_method/          # one CSV per variant slug
    raw_inputs/          # verbatim copies of every source JSON/CSV used
      MANIFEST.txt       #   sha256 + filename + original path
  archive/               # frozen older runs (never edited)
```

## Variant slug convention

`<model_family>__<mode_or_seed>` — e.g. `claude_sonnet__without_execution`,
`opencode_kimi__seed_b`, `codex__v3`. Old labels like `agentic_real_execution`
were ambiguous; do not reintroduce them.

## Building

```bash
make all                    # full rebuild into today's folder
make all DATE=2026-05-02    # build into a specific date folder
make failures               # cheap: refresh failures.csv after a re-run
make verify                 # sanity-check the latest build
```

## Schema (`all_methods.csv`)

20 metric columns (frozen for parity with legacy CSVs) + 5 v2 additions:

- `agent_status` — terminal state of the agent run. `no_more_actions` is **not**
  a failure (project rule). Real failures: `invalid_json_response`,
  `invalid_expression`, `unknown`, `error`.
- `codegen_status` — what happened in the downstream codegen step. Values:
  `ok`, `no_expression_available`, `runtime_codegen_failed`,
  `runtime_codegen_timeout`, `merger_bug__expression_present`, `error`.
- `error` — raw error string (preserved verbatim from legacy CSVs).
- `source_path` — path to the source JSON/CSV row came from (provenance).
- `source_sha256` — sha of that file at merge time.

## `failures.csv`

Auto-derived. A row is a "failure" iff `agent_status` ∈ actionable set OR
`codegen_status` ∈ actionable set. Each row has a `suggested_action`
(`rerun_agent`, `rerun_with_higher_timeout`, `needs_codegen_fix__then_rerun`,
`merger_bug__no_rerun`, etc.) — that's the worklist.

## Recovering merger-bug rows

When `failures.csv` shows rows with `codegen_status=merger_bug__expression_present`,
the agent JSON has an optimized expression but the legacy comparison CSV
(`metric_source`) didn't include metrics for it. To fill those rows in without
re-running the agent:

```bash
python3 -m src.recover_merger_bug                    # all merger_bug rows
python3 -m src.recover_merger_bug --dry-run          # list without running
python3 -m src.recover_merger_bug --benchmarks box_blur_16
```

The script reads the optimized expression from
`raw_inputs/by_variant/<slug>/agent.json`, hands it to the upstream FHE codegen
+ execution pipeline (`scripts/run_all_vs_egraph_rl_benchmarks.py`), and writes
results to `patches/merger_bug_recovery.csv`. The agentic registry blocks
already declare this patch as a `metric_source` override, so a subsequent
`make all` picks up the recovered metrics automatically.

## Adding a new variant

1. Add a block to `registry.yaml`. Pick a slug (`<model>__<mode>`).
2. Pick a `kind` from `src/merge.py:ADAPTERS`. Add a new adapter if needed.
3. `make all` — done. No new directories, no folder rename.

## Constraint

This pipeline is read-only with respect to `results/comparaisons/`. The legacy
CSVs there are inputs; nothing in `comparaisons_v2/` writes back. Old runs are
preserved in `archive/` once their inputs are no longer in active use.
