# raw_inputs/

Verbatim copies of every source JSON/CSV used to build this date's `all_methods.csv`. Frozen at merge time.

## Layout

```
by_variant/
  claude_sonnet__real_execution/
    agent.json
    metric_source.csv
    patch__group4_merger_bug_recovery.csv
    patch__merger_bug_recovery.csv
    patch__output_size_limit_recovery.csv
    patch__timeout_recovery.csv
    patch__tree_50_50_5_recovery.csv
  claude_sonnet__without_execution/
    agent.json
    metric_source.csv
    patch__merger_bug_recovery.csv
    patch__tree_50_50_5_recovery.csv
    patch__without_execution_rerun_recovery.csv
  codex__v3/
    agent.json
    metric_source.csv
    patch__group5_codex_trees_recovery.csv
  egraph/
    legacy_source.csv
    patch__tree_50_50_5_recovery.csv
  fhe_evolve_v1/
    agent.json
  fhe_evolve_v2__c3/
    agent.json
  fhe_evolve_v2__c4/
    agent.json
  fhe_evolve_v2__c45/
    agent.json
  fhe_evolve_v2__c5/
    agent.json
  fhe_evolve_v2__c6/
    agent.json
  fhe_evolve_v2__c7/
    agent.json
  haiku__without_execution/
    agent.json
    metric_source.csv
    patch__group4_merger_bug_recovery.csv
    patch__haiku_rerun_recovery.csv
    patch__timeout_recovery.csv
  opencode_kimi/
    patch__codegen_normalize_recovery.csv
    patch__issue3_hamming_dist_32.csv
    patch__tree_50_50_5_recovery.csv
    seed_a/agent.json
    seed_a/metric_source.csv
    seed_b/agent.json
    seed_b/metric_source.csv
  rl/
    legacy_source.csv
```

## File roles

- `agent.json` — per-method agent's run output (the optimizer JSON).
- `metric_source.csv` — legacy comparison CSV that supplies the codegen-derived metric columns (compile/exec/noise) for this variant.
- `legacy_source.csv` — for baseline variants (egraph/rl/fhe_evolve), the legacy CSV is the primary source, not just metrics.
- `<seed_label>/<role>` — for merged variants (e.g. `opencode_kimi`), each seed gets its own subfolder.

`MANIFEST.txt` lists every file with its sha256 and the original path it was copied from.
