# Per-benchmark status — all results CSVs

For each results CSV: each variant is listed with its underlying method and model, 
followed by a table of `benchmark | failed? | reason`.

Legend of failure reasons:
- `no_expression_available` — the optimizer emitted no output to score
- `runtime_codegen_failed` / `runtime_codegen_timeout` — veclang/backend codegen error or timeout
- `compile_failed` / `compile_timeout` — HE compiler error or timeout
- `missing_reference_vector_width` — benchmark-side reference mismatch
- `timed_out` / `all_metrics_NA` — inferred when `timed_out=1` or every metric is N/A

---

## `results\all_vs_egraph_rl_benchmarks_missing.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | Claude (tools-only, real HE exec) | 9 | 2 |
| `agentic_without_execution` | LLM agent, no HE exec feedback | Claude (tools-only, no execution loop) | 9 | 4 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 8 | 3 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **Claude (tools-only, real HE exec)**
(9 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_32` | **yes** | missing_reference_vector_width |
| `gx_kernel_32` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_32` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_32` | no |  |
| `roberts_cross_16` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `agentic_without_execution` — method: _LLM agent, no HE exec feedback_ — model: **Claude (tools-only, no execution loop)**
(9 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_32` | **yes** | missing_reference_vector_width |
| `gx_kernel_32` | **yes** | runtime_codegen_failed |
| `gy_kernel_16` | no |  |
| `gy_kernel_32` | **yes** | runtime_codegen_failed |
| `matrix_mul_16` | no |  |
| `matrix_mul_32` | no |  |
| `roberts_cross_16` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(8 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_32` | **yes** | compile_timeout |
| `gx_kernel_32` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_32` | no |  |
| `matrix_mul_32` | **yes** | runtime_codegen_timeout |
| `roberts_cross_16` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\comparaisons\codex-rl-egraph\codex_egraph_rl_benchmarks_like.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `codex` | LLM agent | OpenAI Codex | 42 | 1 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 43 | 1 |
| `rl` | RL + e-graph | earlier RL-tuned model (pre-GRPO) | 43 | 1 |

### variant `codex` — method: _LLM agent_ — model: **OpenAI Codex**
(42 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_3` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_4` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(43 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_3` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_4` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

### variant `rl` — method: _RL + e-graph_ — model: **earlier RL-tuned model (pre-GRPO)**
(43 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_3` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_4` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\comparaisons\fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph\all_with_opencode_kimi2_and_codex_vs_egraph_rl_benchmarks.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | Claude (tools-only, real HE exec) | 71 | 10 |
| `agentic_without_execution` | LLM agent, no HE exec feedback | Claude (tools-only, no execution loop) | 71 | 9 |
| `codex_real_execution` | LLM agent with HE exec | OpenAI Codex (GPT-5 family) | 71 | 7 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 1 |
| `fhe_evolve_raw` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, default timeout | 71 | 1 |
| `fhe_evolve_raw_long_timeout` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, extended timeout | 71 | 69 |
| `opencode_kimi2_real_execution` | LLM agent with HE exec | OpenCode + Kimi-K2-Thinking (OpenRouter) | 71 | 10 |
| `rl` | RL + e-graph | earlier RL-tuned model (pre-GRPO) | 71 | 20 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **Claude (tools-only, real HE exec)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_timeout |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | runtime_codegen_timeout |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `agentic_without_execution` — method: _LLM agent, no HE exec feedback_ — model: **Claude (tools-only, no execution loop)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | runtime_codegen_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | runtime_codegen_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `codex_real_execution` — method: _LLM agent with HE exec_ — model: **OpenAI Codex (GPT-5 family)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | **yes** | missing_reference_vector_width |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | **yes** | no_expression_available |
| `tree_100-50-10_poly` | **yes** | no_expression_available |
| `tree_100-50-5_poly` | **yes** | no_expression_available |
| `tree_50-50-10_poly` | **yes** | no_expression_available |
| `tree_50-50-5_poly` | **yes** | no_expression_available |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

### variant `fhe_evolve_raw` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, default timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `fhe_evolve_raw_long_timeout` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, extended timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | **yes** | no_expression_available |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | **yes** | no_expression_available |
| `box_blur_5` | **yes** | no_expression_available |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | no_expression_available |
| `dot_product_3` | **yes** | no_expression_available |
| `dot_product_32` | **yes** | no_expression_available |
| `dot_product_4` | **yes** | no_expression_available |
| `dot_product_5` | **yes** | no_expression_available |
| `dot_product_8` | **yes** | no_expression_available |
| `gx_kernel_16` | **yes** | no_expression_available |
| `gx_kernel_3` | **yes** | no_expression_available |
| `gx_kernel_32` | **yes** | no_expression_available |
| `gx_kernel_4` | **yes** | no_expression_available |
| `gx_kernel_5` | **yes** | no_expression_available |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | **yes** | no_expression_available |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | **yes** | no_expression_available |
| `gy_kernel_5` | **yes** | no_expression_available |
| `gy_kernel_8` | **yes** | no_expression_available |
| `hamming_dist_16` | **yes** | no_expression_available |
| `hamming_dist_3` | **yes** | no_expression_available |
| `hamming_dist_32` | **yes** | no_expression_available |
| `hamming_dist_4` | **yes** | no_expression_available |
| `hamming_dist_5` | **yes** | no_expression_available |
| `hamming_dist_8` | **yes** | no_expression_available |
| `l2_distance_16` | **yes** | no_expression_available |
| `l2_distance_3` | **yes** | no_expression_available |
| `l2_distance_32` | **yes** | no_expression_available |
| `l2_distance_4` | **yes** | no_expression_available |
| `l2_distance_5` | **yes** | no_expression_available |
| `l2_distance_8` | **yes** | no_expression_available |
| `lin_reg_16` | **yes** | no_expression_available |
| `lin_reg_3` | **yes** | no_expression_available |
| `lin_reg_32` | **yes** | no_expression_available |
| `lin_reg_4` | **yes** | no_expression_available |
| `lin_reg_5` | **yes** | no_expression_available |
| `lin_reg_8` | **yes** | no_expression_available |
| `matrix_mul_16` | **yes** | no_expression_available |
| `matrix_mul_3` | **yes** | no_expression_available |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | **yes** | no_expression_available |
| `matrix_mul_5` | **yes** | no_expression_available |
| `matrix_mul_8` | **yes** | no_expression_available |
| `max_3` | **yes** | no_expression_available |
| `max_4` | **yes** | no_expression_available |
| `max_5` | **yes** | no_expression_available |
| `poly_reg_16` | **yes** | no_expression_available |
| `poly_reg_3` | **yes** | no_expression_available |
| `poly_reg_32` | **yes** | no_expression_available |
| `poly_reg_4` | **yes** | no_expression_available |
| `poly_reg_5` | **yes** | no_expression_available |
| `poly_reg_8` | **yes** | no_expression_available |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | **yes** | no_expression_available |
| `roberts_cross_32` | **yes** | no_expression_available |
| `roberts_cross_4` | **yes** | no_expression_available |
| `roberts_cross_5` | **yes** | no_expression_available |
| `roberts_cross_8` | **yes** | no_expression_available |
| `sort_3` | **yes** | no_expression_available |
| `sort_4` | **yes** | no_expression_available |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | **yes** | no_expression_available |
| `tree_100-50-10_poly` | **yes** | no_expression_available |
| `tree_100-50-5_poly` | **yes** | no_expression_available |
| `tree_50-50-10_poly` | **yes** | no_expression_available |
| `tree_50-50-5_poly` | **yes** | no_expression_available |

### variant `opencode_kimi2_real_execution` — method: _LLM agent with HE exec_ — model: **OpenCode + Kimi-K2-Thinking (OpenRouter)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | runtime_codegen_failed |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | **yes** | runtime_codegen_failed |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | runtime_codegen_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | **yes** | runtime_codegen_failed |
| `hamming_dist_32` | **yes** | runtime_codegen_failed |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | runtime_codegen_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | runtime_codegen_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `rl` — method: _RL + e-graph_ — model: **earlier RL-tuned model (pre-GRPO)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | compile_failed |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | compile_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | **yes** | compile_failed |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | **yes** | compile_failed |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | compile_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | **yes** | compile_failed |
| `gy_kernel_16` | **yes** | compile_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | compile_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | **yes** | compile_failed |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | **yes** | compile_failed |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | **yes** | compile_failed |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | compile_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | compile_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | **yes** | compile_failed |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | **yes** | compile_failed |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | **yes** | compile_failed |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | compile_failed |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | compile_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | **yes** | compile_failed |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\comparaisons\fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-codex_agentic-rl-egraph\codex_v3_vs_egraph_rl_benchmarks.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | Claude (tools-only, real HE exec) | 71 | 6 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 2 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **Claude (tools-only, real HE exec)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | **yes** | no_expression_available |
| `tree_100-50-10_poly` | **yes** | no_expression_available |
| `tree_100-50-5_poly` | **yes** | no_expression_available |
| `tree_50-50-10_poly` | **yes** | no_expression_available |
| `tree_50-50-5_poly` | **yes** | no_expression_available |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | **yes** | compile_failed |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\comparaisons\fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-rl-egraph\all_with_opencode_kimi2_vs_egraph_rl_benchmarks.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | Claude (tools-only, real HE exec) | 71 | 10 |
| `agentic_without_execution` | LLM agent, no HE exec feedback | Claude (tools-only, no execution loop) | 71 | 9 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 1 |
| `fhe_evolve_raw` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, default timeout | 71 | 1 |
| `fhe_evolve_raw_long_timeout` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, extended timeout | 71 | 69 |
| `opencode_kimi2_real_execution` | LLM agent with HE exec | OpenCode + Kimi-K2-Thinking (OpenRouter) | 71 | 10 |
| `rl` | RL + e-graph | earlier RL-tuned model (pre-GRPO) | 71 | 20 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **Claude (tools-only, real HE exec)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_timeout |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | runtime_codegen_timeout |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `agentic_without_execution` — method: _LLM agent, no HE exec feedback_ — model: **Claude (tools-only, no execution loop)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | runtime_codegen_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | runtime_codegen_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

### variant `fhe_evolve_raw` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, default timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `fhe_evolve_raw_long_timeout` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, extended timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | **yes** | no_expression_available |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | **yes** | no_expression_available |
| `box_blur_5` | **yes** | no_expression_available |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | no_expression_available |
| `dot_product_3` | **yes** | no_expression_available |
| `dot_product_32` | **yes** | no_expression_available |
| `dot_product_4` | **yes** | no_expression_available |
| `dot_product_5` | **yes** | no_expression_available |
| `dot_product_8` | **yes** | no_expression_available |
| `gx_kernel_16` | **yes** | no_expression_available |
| `gx_kernel_3` | **yes** | no_expression_available |
| `gx_kernel_32` | **yes** | no_expression_available |
| `gx_kernel_4` | **yes** | no_expression_available |
| `gx_kernel_5` | **yes** | no_expression_available |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | **yes** | no_expression_available |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | **yes** | no_expression_available |
| `gy_kernel_5` | **yes** | no_expression_available |
| `gy_kernel_8` | **yes** | no_expression_available |
| `hamming_dist_16` | **yes** | no_expression_available |
| `hamming_dist_3` | **yes** | no_expression_available |
| `hamming_dist_32` | **yes** | no_expression_available |
| `hamming_dist_4` | **yes** | no_expression_available |
| `hamming_dist_5` | **yes** | no_expression_available |
| `hamming_dist_8` | **yes** | no_expression_available |
| `l2_distance_16` | **yes** | no_expression_available |
| `l2_distance_3` | **yes** | no_expression_available |
| `l2_distance_32` | **yes** | no_expression_available |
| `l2_distance_4` | **yes** | no_expression_available |
| `l2_distance_5` | **yes** | no_expression_available |
| `l2_distance_8` | **yes** | no_expression_available |
| `lin_reg_16` | **yes** | no_expression_available |
| `lin_reg_3` | **yes** | no_expression_available |
| `lin_reg_32` | **yes** | no_expression_available |
| `lin_reg_4` | **yes** | no_expression_available |
| `lin_reg_5` | **yes** | no_expression_available |
| `lin_reg_8` | **yes** | no_expression_available |
| `matrix_mul_16` | **yes** | no_expression_available |
| `matrix_mul_3` | **yes** | no_expression_available |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | **yes** | no_expression_available |
| `matrix_mul_5` | **yes** | no_expression_available |
| `matrix_mul_8` | **yes** | no_expression_available |
| `max_3` | **yes** | no_expression_available |
| `max_4` | **yes** | no_expression_available |
| `max_5` | **yes** | no_expression_available |
| `poly_reg_16` | **yes** | no_expression_available |
| `poly_reg_3` | **yes** | no_expression_available |
| `poly_reg_32` | **yes** | no_expression_available |
| `poly_reg_4` | **yes** | no_expression_available |
| `poly_reg_5` | **yes** | no_expression_available |
| `poly_reg_8` | **yes** | no_expression_available |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | **yes** | no_expression_available |
| `roberts_cross_32` | **yes** | no_expression_available |
| `roberts_cross_4` | **yes** | no_expression_available |
| `roberts_cross_5` | **yes** | no_expression_available |
| `roberts_cross_8` | **yes** | no_expression_available |
| `sort_3` | **yes** | no_expression_available |
| `sort_4` | **yes** | no_expression_available |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | **yes** | no_expression_available |
| `tree_100-50-10_poly` | **yes** | no_expression_available |
| `tree_100-50-5_poly` | **yes** | no_expression_available |
| `tree_50-50-10_poly` | **yes** | no_expression_available |
| `tree_50-50-5_poly` | **yes** | no_expression_available |

### variant `opencode_kimi2_real_execution` — method: _LLM agent with HE exec_ — model: **OpenCode + Kimi-K2-Thinking (OpenRouter)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | runtime_codegen_failed |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | **yes** | runtime_codegen_failed |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | runtime_codegen_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | **yes** | runtime_codegen_failed |
| `hamming_dist_32` | **yes** | runtime_codegen_failed |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | runtime_codegen_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | runtime_codegen_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `rl` — method: _RL + e-graph_ — model: **earlier RL-tuned model (pre-GRPO)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | compile_failed |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | compile_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | **yes** | compile_failed |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | **yes** | compile_failed |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | compile_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | **yes** | compile_failed |
| `gy_kernel_16` | **yes** | compile_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | compile_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | **yes** | compile_failed |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | **yes** | compile_failed |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | **yes** | compile_failed |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | compile_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | compile_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | **yes** | compile_failed |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | **yes** | compile_failed |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | **yes** | compile_failed |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | compile_failed |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | compile_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | **yes** | compile_failed |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\comparaisons\fhe_evolve-claude_agentic-opencode_kimi_thinking_agentic-rl-egraph\opencode_seed_b_vs_egraph_rl_benchmarks.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | OpenCode + Kimi-K2-Thinking, seed_b | 71 | 10 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 1 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **OpenCode + Kimi-K2-Thinking, seed_b**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | runtime_codegen_failed |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | **yes** | runtime_codegen_failed |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | runtime_codegen_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | **yes** | runtime_codegen_failed |
| `hamming_dist_32` | **yes** | runtime_codegen_failed |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | runtime_codegen_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | runtime_codegen_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\comparaisons\fhe_evolve-claude_agentic-rl-egraph\all_vs_egraph_rl_benchmarks.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | Claude (tools-only, real HE exec) | 71 | 5 |
| `agentic_without_execution` | LLM agent, no HE exec feedback | Claude (tools-only, no execution loop) | 71 | 6 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 1 |
| `fhe_evolve_raw` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, default timeout | 71 | 1 |
| `fhe_evolve_raw_long_timeout` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, extended timeout | 71 | 69 |
| `rl` | RL + e-graph | earlier RL-tuned model (pre-GRPO) | 71 | 20 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **Claude (tools-only, real HE exec)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_timeout |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `agentic_without_execution` — method: _LLM agent, no HE exec feedback_ — model: **Claude (tools-only, no execution loop)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | runtime_codegen_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | runtime_codegen_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

### variant `fhe_evolve_raw` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, default timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `fhe_evolve_raw_long_timeout` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, extended timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | **yes** | no_expression_available |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | **yes** | no_expression_available |
| `box_blur_5` | **yes** | no_expression_available |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | no_expression_available |
| `dot_product_3` | **yes** | no_expression_available |
| `dot_product_32` | **yes** | no_expression_available |
| `dot_product_4` | **yes** | no_expression_available |
| `dot_product_5` | **yes** | no_expression_available |
| `dot_product_8` | **yes** | no_expression_available |
| `gx_kernel_16` | **yes** | no_expression_available |
| `gx_kernel_3` | **yes** | no_expression_available |
| `gx_kernel_32` | **yes** | no_expression_available |
| `gx_kernel_4` | **yes** | no_expression_available |
| `gx_kernel_5` | **yes** | no_expression_available |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | **yes** | no_expression_available |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | **yes** | no_expression_available |
| `gy_kernel_5` | **yes** | no_expression_available |
| `gy_kernel_8` | **yes** | no_expression_available |
| `hamming_dist_16` | **yes** | no_expression_available |
| `hamming_dist_3` | **yes** | no_expression_available |
| `hamming_dist_32` | **yes** | no_expression_available |
| `hamming_dist_4` | **yes** | no_expression_available |
| `hamming_dist_5` | **yes** | no_expression_available |
| `hamming_dist_8` | **yes** | no_expression_available |
| `l2_distance_16` | **yes** | no_expression_available |
| `l2_distance_3` | **yes** | no_expression_available |
| `l2_distance_32` | **yes** | no_expression_available |
| `l2_distance_4` | **yes** | no_expression_available |
| `l2_distance_5` | **yes** | no_expression_available |
| `l2_distance_8` | **yes** | no_expression_available |
| `lin_reg_16` | **yes** | no_expression_available |
| `lin_reg_3` | **yes** | no_expression_available |
| `lin_reg_32` | **yes** | no_expression_available |
| `lin_reg_4` | **yes** | no_expression_available |
| `lin_reg_5` | **yes** | no_expression_available |
| `lin_reg_8` | **yes** | no_expression_available |
| `matrix_mul_16` | **yes** | no_expression_available |
| `matrix_mul_3` | **yes** | no_expression_available |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | **yes** | no_expression_available |
| `matrix_mul_5` | **yes** | no_expression_available |
| `matrix_mul_8` | **yes** | no_expression_available |
| `max_3` | **yes** | no_expression_available |
| `max_4` | **yes** | no_expression_available |
| `max_5` | **yes** | no_expression_available |
| `poly_reg_16` | **yes** | no_expression_available |
| `poly_reg_3` | **yes** | no_expression_available |
| `poly_reg_32` | **yes** | no_expression_available |
| `poly_reg_4` | **yes** | no_expression_available |
| `poly_reg_5` | **yes** | no_expression_available |
| `poly_reg_8` | **yes** | no_expression_available |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | **yes** | no_expression_available |
| `roberts_cross_32` | **yes** | no_expression_available |
| `roberts_cross_4` | **yes** | no_expression_available |
| `roberts_cross_5` | **yes** | no_expression_available |
| `roberts_cross_8` | **yes** | no_expression_available |
| `sort_3` | **yes** | no_expression_available |
| `sort_4` | **yes** | no_expression_available |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | **yes** | no_expression_available |
| `tree_100-50-10_poly` | **yes** | no_expression_available |
| `tree_100-50-5_poly` | **yes** | no_expression_available |
| `tree_50-50-10_poly` | **yes** | no_expression_available |
| `tree_50-50-5_poly` | **yes** | no_expression_available |

### variant `rl` — method: _RL + e-graph_ — model: **earlier RL-tuned model (pre-GRPO)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | compile_failed |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | compile_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | **yes** | compile_failed |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | **yes** | compile_failed |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | compile_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | **yes** | compile_failed |
| `gy_kernel_16` | **yes** | compile_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | compile_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | **yes** | compile_failed |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | **yes** | compile_failed |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | **yes** | compile_failed |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | compile_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | compile_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | **yes** | compile_failed |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | **yes** | compile_failed |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | **yes** | compile_failed |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | compile_failed |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | compile_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | **yes** | compile_failed |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\grpo\nocod_retrain_stable\grpo_all_vs_egraph.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | Claude (tools-only, real HE exec) | 71 | 10 |
| `agentic_without_execution` | LLM agent, no HE exec feedback | Claude (tools-only, no execution loop) | 71 | 9 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 1 |
| `fhe_evolve_raw` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, default timeout | 71 | 1 |
| `fhe_evolve_raw_long_timeout` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, extended timeout | 71 | 69 |
| `grpo_nocod_constrained` | RL-trained model | GRPO no-CoD constrained fine-tune | 71 | 1 |
| `rl` | RL + e-graph | earlier RL-tuned model (pre-GRPO) | 71 | 20 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **Claude (tools-only, real HE exec)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_timeout |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | runtime_codegen_timeout |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `agentic_without_execution` — method: _LLM agent, no HE exec feedback_ — model: **Claude (tools-only, no execution loop)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | runtime_codegen_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | runtime_codegen_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

### variant `fhe_evolve_raw` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, default timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `fhe_evolve_raw_long_timeout` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, extended timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | **yes** | no_expression_available |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | **yes** | no_expression_available |
| `box_blur_5` | **yes** | no_expression_available |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | no_expression_available |
| `dot_product_3` | **yes** | no_expression_available |
| `dot_product_32` | **yes** | no_expression_available |
| `dot_product_4` | **yes** | no_expression_available |
| `dot_product_5` | **yes** | no_expression_available |
| `dot_product_8` | **yes** | no_expression_available |
| `gx_kernel_16` | **yes** | no_expression_available |
| `gx_kernel_3` | **yes** | no_expression_available |
| `gx_kernel_32` | **yes** | no_expression_available |
| `gx_kernel_4` | **yes** | no_expression_available |
| `gx_kernel_5` | **yes** | no_expression_available |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | **yes** | no_expression_available |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | **yes** | no_expression_available |
| `gy_kernel_5` | **yes** | no_expression_available |
| `gy_kernel_8` | **yes** | no_expression_available |
| `hamming_dist_16` | **yes** | no_expression_available |
| `hamming_dist_3` | **yes** | no_expression_available |
| `hamming_dist_32` | **yes** | no_expression_available |
| `hamming_dist_4` | **yes** | no_expression_available |
| `hamming_dist_5` | **yes** | no_expression_available |
| `hamming_dist_8` | **yes** | no_expression_available |
| `l2_distance_16` | **yes** | no_expression_available |
| `l2_distance_3` | **yes** | no_expression_available |
| `l2_distance_32` | **yes** | no_expression_available |
| `l2_distance_4` | **yes** | no_expression_available |
| `l2_distance_5` | **yes** | no_expression_available |
| `l2_distance_8` | **yes** | no_expression_available |
| `lin_reg_16` | **yes** | no_expression_available |
| `lin_reg_3` | **yes** | no_expression_available |
| `lin_reg_32` | **yes** | no_expression_available |
| `lin_reg_4` | **yes** | no_expression_available |
| `lin_reg_5` | **yes** | no_expression_available |
| `lin_reg_8` | **yes** | no_expression_available |
| `matrix_mul_16` | **yes** | no_expression_available |
| `matrix_mul_3` | **yes** | no_expression_available |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | **yes** | no_expression_available |
| `matrix_mul_5` | **yes** | no_expression_available |
| `matrix_mul_8` | **yes** | no_expression_available |
| `max_3` | **yes** | no_expression_available |
| `max_4` | **yes** | no_expression_available |
| `max_5` | **yes** | no_expression_available |
| `poly_reg_16` | **yes** | no_expression_available |
| `poly_reg_3` | **yes** | no_expression_available |
| `poly_reg_32` | **yes** | no_expression_available |
| `poly_reg_4` | **yes** | no_expression_available |
| `poly_reg_5` | **yes** | no_expression_available |
| `poly_reg_8` | **yes** | no_expression_available |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | **yes** | no_expression_available |
| `roberts_cross_32` | **yes** | no_expression_available |
| `roberts_cross_4` | **yes** | no_expression_available |
| `roberts_cross_5` | **yes** | no_expression_available |
| `roberts_cross_8` | **yes** | no_expression_available |
| `sort_3` | **yes** | no_expression_available |
| `sort_4` | **yes** | no_expression_available |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | **yes** | no_expression_available |
| `tree_100-50-10_poly` | **yes** | no_expression_available |
| `tree_100-50-5_poly` | **yes** | no_expression_available |
| `tree_50-50-10_poly` | **yes** | no_expression_available |
| `tree_50-50-5_poly` | **yes** | no_expression_available |

### variant `grpo_nocod_constrained` — method: _RL-trained model_ — model: **GRPO no-CoD constrained fine-tune**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `rl` — method: _RL + e-graph_ — model: **earlier RL-tuned model (pre-GRPO)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | compile_failed |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | compile_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | **yes** | compile_failed |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | **yes** | compile_failed |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | compile_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | **yes** | compile_failed |
| `gy_kernel_16` | **yes** | compile_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | compile_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | **yes** | compile_failed |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | **yes** | compile_failed |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | **yes** | compile_failed |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | compile_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | compile_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | **yes** | compile_failed |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | **yes** | compile_failed |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | **yes** | compile_failed |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | compile_failed |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | compile_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | **yes** | compile_failed |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\grpo\nocod_retrain_stable\grpo_all_vs_egraph_augmented.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `agentic_real_execution` | LLM agent with HE exec | Claude (tools-only, real HE exec) | 71 | 10 |
| `agentic_without_execution` | LLM agent, no HE exec feedback | Claude (tools-only, no execution loop) | 71 | 9 |
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 1 |
| `fhe_evolve_raw` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, default timeout | 71 | 1 |
| `fhe_evolve_raw_long_timeout` | evolutionary (FHE-Evolve) | AlphaEvolve-style EA, extended timeout | 71 | 69 |
| `grpo_nocod_constrained` | RL-trained model | GRPO no-CoD constrained fine-tune | 71 | 1 |
| `rl` | RL + e-graph | earlier RL-tuned model (pre-GRPO) | 71 | 20 |

### variant `agentic_real_execution` — method: _LLM agent with HE exec_ — model: **Claude (tools-only, real HE exec)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | runtime_codegen_timeout |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | runtime_codegen_timeout |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | runtime_codegen_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `agentic_without_execution` — method: _LLM agent, no HE exec feedback_ — model: **Claude (tools-only, no execution loop)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | runtime_codegen_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | runtime_codegen_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | **yes** | runtime_codegen_failed |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

### variant `fhe_evolve_raw` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, default timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `fhe_evolve_raw_long_timeout` — method: _evolutionary (FHE-Evolve)_ — model: **AlphaEvolve-style EA, extended timeout**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | no_expression_available |
| `box_blur_3` | **yes** | no_expression_available |
| `box_blur_32` | **yes** | no_expression_available |
| `box_blur_4` | **yes** | no_expression_available |
| `box_blur_5` | **yes** | no_expression_available |
| `box_blur_8` | no |  |
| `dot_product_16` | **yes** | no_expression_available |
| `dot_product_3` | **yes** | no_expression_available |
| `dot_product_32` | **yes** | no_expression_available |
| `dot_product_4` | **yes** | no_expression_available |
| `dot_product_5` | **yes** | no_expression_available |
| `dot_product_8` | **yes** | no_expression_available |
| `gx_kernel_16` | **yes** | no_expression_available |
| `gx_kernel_3` | **yes** | no_expression_available |
| `gx_kernel_32` | **yes** | no_expression_available |
| `gx_kernel_4` | **yes** | no_expression_available |
| `gx_kernel_5` | **yes** | no_expression_available |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | **yes** | no_expression_available |
| `gy_kernel_3` | **yes** | no_expression_available |
| `gy_kernel_32` | **yes** | no_expression_available |
| `gy_kernel_4` | **yes** | no_expression_available |
| `gy_kernel_5` | **yes** | no_expression_available |
| `gy_kernel_8` | **yes** | no_expression_available |
| `hamming_dist_16` | **yes** | no_expression_available |
| `hamming_dist_3` | **yes** | no_expression_available |
| `hamming_dist_32` | **yes** | no_expression_available |
| `hamming_dist_4` | **yes** | no_expression_available |
| `hamming_dist_5` | **yes** | no_expression_available |
| `hamming_dist_8` | **yes** | no_expression_available |
| `l2_distance_16` | **yes** | no_expression_available |
| `l2_distance_3` | **yes** | no_expression_available |
| `l2_distance_32` | **yes** | no_expression_available |
| `l2_distance_4` | **yes** | no_expression_available |
| `l2_distance_5` | **yes** | no_expression_available |
| `l2_distance_8` | **yes** | no_expression_available |
| `lin_reg_16` | **yes** | no_expression_available |
| `lin_reg_3` | **yes** | no_expression_available |
| `lin_reg_32` | **yes** | no_expression_available |
| `lin_reg_4` | **yes** | no_expression_available |
| `lin_reg_5` | **yes** | no_expression_available |
| `lin_reg_8` | **yes** | no_expression_available |
| `matrix_mul_16` | **yes** | no_expression_available |
| `matrix_mul_3` | **yes** | no_expression_available |
| `matrix_mul_32` | **yes** | no_expression_available |
| `matrix_mul_4` | **yes** | no_expression_available |
| `matrix_mul_5` | **yes** | no_expression_available |
| `matrix_mul_8` | **yes** | no_expression_available |
| `max_3` | **yes** | no_expression_available |
| `max_4` | **yes** | no_expression_available |
| `max_5` | **yes** | no_expression_available |
| `poly_reg_16` | **yes** | no_expression_available |
| `poly_reg_3` | **yes** | no_expression_available |
| `poly_reg_32` | **yes** | no_expression_available |
| `poly_reg_4` | **yes** | no_expression_available |
| `poly_reg_5` | **yes** | no_expression_available |
| `poly_reg_8` | **yes** | no_expression_available |
| `roberts_cross_16` | **yes** | no_expression_available |
| `roberts_cross_3` | **yes** | no_expression_available |
| `roberts_cross_32` | **yes** | no_expression_available |
| `roberts_cross_4` | **yes** | no_expression_available |
| `roberts_cross_5` | **yes** | no_expression_available |
| `roberts_cross_8` | **yes** | no_expression_available |
| `sort_3` | **yes** | no_expression_available |
| `sort_4` | **yes** | no_expression_available |
| `tree_100-100-10_poly` | **yes** | no_expression_available |
| `tree_100-100-5_poly` | **yes** | no_expression_available |
| `tree_100-50-10_poly` | **yes** | no_expression_available |
| `tree_100-50-5_poly` | **yes** | no_expression_available |
| `tree_50-50-10_poly` | **yes** | no_expression_available |
| `tree_50-50-5_poly` | **yes** | no_expression_available |

### variant `grpo_nocod_constrained` — method: _RL-trained model_ — model: **GRPO no-CoD constrained fine-tune**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

### variant `rl` — method: _RL + e-graph_ — model: **earlier RL-tuned model (pre-GRPO)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | **yes** | compile_failed |
| `box_blur_3` | no |  |
| `box_blur_32` | **yes** | compile_failed |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | **yes** | compile_failed |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | **yes** | compile_failed |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | **yes** | compile_failed |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | **yes** | compile_failed |
| `gy_kernel_16` | **yes** | compile_failed |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | **yes** | compile_failed |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | **yes** | compile_failed |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | **yes** | compile_failed |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | **yes** | compile_failed |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | **yes** | compile_failed |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | **yes** | compile_failed |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | **yes** | compile_failed |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | **yes** | compile_failed |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | **yes** | compile_failed |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | **yes** | compile_failed |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | **yes** | compile_failed |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | **yes** | compile_failed |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

---

## `results\grpo\nocod_retrain_stable\grpo_nocod_constrained_vs_egraph.csv`

| variant | method | model | total | failed |
|---|---|---|---:|---:|
| `egraph` | e-graph rewrite | baseline (egg / FHE e-graph) | 71 | 1 |
| `grpo_nocod_constrained` | RL-trained model | GRPO no-CoD constrained fine-tune | 71 | 1 |

### variant `egraph` — method: _e-graph rewrite_ — model: **baseline (egg / FHE e-graph)**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | compile_failed |

### variant `grpo_nocod_constrained` — method: _RL-trained model_ — model: **GRPO no-CoD constrained fine-tune**
(71 benchmarks)

| benchmark | failed? | reason |
| --- | --- | --- |
| `box_blur_16` | no |  |
| `box_blur_3` | no |  |
| `box_blur_32` | no |  |
| `box_blur_4` | no |  |
| `box_blur_5` | no |  |
| `box_blur_8` | no |  |
| `dot_product_16` | no |  |
| `dot_product_3` | no |  |
| `dot_product_32` | no |  |
| `dot_product_4` | no |  |
| `dot_product_5` | no |  |
| `dot_product_8` | no |  |
| `gx_kernel_16` | no |  |
| `gx_kernel_3` | no |  |
| `gx_kernel_32` | no |  |
| `gx_kernel_4` | no |  |
| `gx_kernel_5` | no |  |
| `gx_kernel_8` | no |  |
| `gy_kernel_16` | no |  |
| `gy_kernel_3` | no |  |
| `gy_kernel_32` | no |  |
| `gy_kernel_4` | no |  |
| `gy_kernel_5` | no |  |
| `gy_kernel_8` | no |  |
| `hamming_dist_16` | no |  |
| `hamming_dist_3` | no |  |
| `hamming_dist_32` | no |  |
| `hamming_dist_4` | no |  |
| `hamming_dist_5` | no |  |
| `hamming_dist_8` | no |  |
| `l2_distance_16` | no |  |
| `l2_distance_3` | no |  |
| `l2_distance_32` | no |  |
| `l2_distance_4` | no |  |
| `l2_distance_5` | no |  |
| `l2_distance_8` | no |  |
| `lin_reg_16` | no |  |
| `lin_reg_3` | no |  |
| `lin_reg_32` | no |  |
| `lin_reg_4` | no |  |
| `lin_reg_5` | no |  |
| `lin_reg_8` | no |  |
| `matrix_mul_16` | no |  |
| `matrix_mul_3` | no |  |
| `matrix_mul_32` | no |  |
| `matrix_mul_4` | no |  |
| `matrix_mul_5` | no |  |
| `matrix_mul_8` | no |  |
| `max_3` | no |  |
| `max_4` | no |  |
| `max_5` | no |  |
| `poly_reg_16` | no |  |
| `poly_reg_3` | no |  |
| `poly_reg_32` | no |  |
| `poly_reg_4` | no |  |
| `poly_reg_5` | no |  |
| `poly_reg_8` | no |  |
| `roberts_cross_16` | no |  |
| `roberts_cross_3` | no |  |
| `roberts_cross_32` | no |  |
| `roberts_cross_4` | no |  |
| `roberts_cross_5` | no |  |
| `roberts_cross_8` | no |  |
| `sort_3` | no |  |
| `sort_4` | no |  |
| `tree_100-100-10_poly` | no |  |
| `tree_100-100-5_poly` | no |  |
| `tree_100-50-10_poly` | no |  |
| `tree_100-50-5_poly` | no |  |
| `tree_50-50-10_poly` | no |  |
| `tree_50-50-5_poly` | **yes** | missing_reference_vector_width |

---
