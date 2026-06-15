# RL Baseline (PPO over VecLang rewrite rules)

Code-level documentation for the **reinforcement-learning VecLang optimizer**
under [`RL/`](../RL/): a PPO agent that, given a VecLang expression, repeatedly
picks one CHEHAB rewrite rule and one rewrite position, applying the sequence to
drive the expression toward lower FHE cost. The action space is the same family
of *rewrite rules* (vectorize / associativity-balance / identity / factor) used
elsewhere in the project, applied here by a hand-rolled term-rewriting system
([`pytrs`](../RL/pytrs/)) rather than by an e-graph.

> **Status: pre-existing baseline / earlier-exploration work.** This subsystem
> predates the LLM-based contributions documented in
> [sft-grpo.md](sft-grpo.md), [fhe-evolve.md](fhe-evolve.md), and
> [fhe-agentic.md](fhe-agentic.md). It is documented here to map the project
> perimeter and to record where the *later* approaches inherit from it. The
> closest descendant is **SFT-GRPO**, which reuses the very same idea — make the
> action "apply one named rewrite rule" so that every action is sound by
> construction — but replaces this PPO-over-fixed-embedding setup with a trained
> language-model policy and a richer reward. The original RL work was carried out
> on the `egraph_reinforcement_learning_trs` branch (first commits July 2025);
> the present tree was later rebootstrapped under `uv` (April 2026) but the agent
> code itself is unchanged and shows signs of being **inactive/legacy** (see
> [Notes / status](#notes--status)).

This document describes the RL tree *as it exists in the repository*. Where the
code is incomplete or clearly stale, that is called out rather than smoothed
over.

---

## 1. What it does, in one paragraph

A PPO agent ([Stable-Baselines3](https://stable-baselines3.readthedocs.io/))
treats VecLang optimization as an episodic decision process. Each VecLang
expression is parsed by `pytrs` into an AST, embedded into a fixed
256-dimensional vector by a separately-pretrained Transformer autoencoder
(`TRAE`), and that embedding is the RL observation. The action is a flat index
that decodes into **(rewrite rule, match position)**: which of the rules loaded
from [`rules.txt`](../RL/rules.txt) to apply, and which of the (up to
`max_positions`) matching subexpressions to apply it at. The environment applies
the chosen rule via `pytrs`, recomputes a weighted FHE cost
(`operations + rotations + depth + multiplicative-depth`), and rewards the agent
with the *relative* cost reduction at each step plus a terminal reward equal to
the percentage cost improvement over the initial expression. A custom
hierarchical actor-critic policy first samples a rule, then samples a position
conditioned on the rule, with action masking so only currently-applicable
(rule, position) pairs are legal. Training data is a large corpus of VecLang
expressions produced two ways: a purely random generator (`veclang_generator`)
and an LLM-driven generator that asks a chat model for "realistic" benchmark-like
expressions. The agent is evaluated on a small held-out benchmark set.

---

## 2. Core concepts

### 2.1 VecLang and the `pytrs` AST

The agent operates on the same vectorised S-expression DSL used across the
project. `pytrs` defines three immutable node types in
[`pytrs/expr.py`](../RL/pytrs/expr.py):

| Node | Meaning |
|------|---------|
| `Const(value)` | integer/float literal |
| `Var(name)` | an input slot |
| `Op(op, args)` | a variadic operator node |

The operator set (from [`pytrs/serializer.py`](../RL/pytrs/serializer.py) and the
validator in `expr.py`) is: scalar `+`, `*`, unary/binary `-`; vector `Vec`,
`VecAdd`, `VecMinus`, `VecMul`, `VecNeg`; and the rotate-left operator `<<`
(first arg a vector, second arg an integer `Const` shift). `Expr.validate_expression`
enforces structural well-formedness, including the rule that every `(Vec …)`
container in the tree shares one length. `parse_sexpr` /`tokenize`
([`pytrs/parser.py`](../RL/pytrs/parser.py)) and `expr_to_str`
(serializer) are the round-trip between text and AST.

### 2.2 The RL formulation

| RL element | Concretely |
|------------|-----------|
| **State / observation** | A `Dict` space: `observation` = a 256-D `TRAE` embedding of the current expression, `action_mask` = a binary vector over all (rule × position) actions. |
| **Action** | A single `Discrete(len(rules) * max_positions)` index. It decodes as `rule_idx = action // max_positions`, `pos_idx = action % max_positions` — i.e. *which rule* and *which of its matching sites*. |
| **Transition** | Parse the current expression, find the rule's matching subexpressions, apply the rule at the `pos_idx`-th match (`pytrs` rewrite), re-serialise. |
| **Reward** | Per step: `(old_cost - new_cost) / old_cost` (relative improvement). Terminal: `(initial_cost - final_cost) / initial_cost * 100` (percent improvement). |
| **Episode end** | A special `END` action, reaching `max_steps = 75`, or an un-embeddable (too large) expression. |

This is defined in [`fhe_rl/env.py`](../RL/fhe_rl/env.py) (`fheEnv`, a
`gymnasium.Env`). The reward is purely about cost: as with SFT-GRPO, correctness
is not a reward term because every action is the application of an equational
rewrite rule, so any rewrite is semantics-preserving by construction.

### 2.3 The cost model

[`pytrs/cost.py`](../RL/pytrs/cost.py) `calculate_cost(expr)` is the optimization
objective, a weighted sum (default weights all `1.0`) of four terms:

- `operations_cost` — per-node op weights: scalar `+ - *` and scalar `Neg` cost
  `250`; `<<` (rotation) costs `50`; `VecMul` costs `100`; `VecAdd`/`VecMinus`/
  `VecNeg` cost `1`; `Vec` packaging costs `0`.
- `rotations_cost` — base `1.0 × shift-amount` for each `<<` under a vector op
  (mirrors the Rust `rotations` method it is ported from).
- `get_normal_depth` — tree depth.
- `get_multiplicative_depth` — longest `*`/`VecMul` chain (the FHE bottleneck).

The same module exposes `count_operations`, `count_nodes`, and the depth helpers
used elsewhere.

### 2.4 The rewrite rules (`rules.txt`)

[`rules.txt`](../RL/rules.txt) is the action vocabulary. Each line is a
`Rewrite { name, [type], searcher, applier }` record parsed by
[`pytrs/rule_parser.py`](../RL/pytrs/rule_parser.py) into a
[`RewriteRule`](../RL/pytrs/rewrite_rule.py). There are two flavours:

| Flavour | Form | How it matches/applies |
|---------|------|------------------------|
| **Pattern rules** (default `type:"normal"`) | `searcher`/`applier` are S-expressions with `?`-prefixed pattern variables, e.g. `(+ 0 ?a) -> ?a`, `(VecAdd (VecAdd (VecAdd ?x ?y) ?z) ?t) -> (VecAdd (VecAdd ?x ?y) (VecAdd ?z ?t))` | `Pattern.match` ([`pytrs/pattern.py`](../RL/pytrs/pattern.py)) unifies the searcher against a node, then `_build_rhs` instantiates the applier from the substitution. |
| **Vectorize rules** (`type: "vectorize"`, `"vectorize-flexible"`, `"vectorize-rotation"`, `"vectorize-rotation-flexible"`) | `searcher`/`applier` are bare operator names, e.g. `"+" -> "VecAdd"` | Special-cased in `RewriteRule._apply_vectorize` / `_apply_flexible_vectorize` / `_apply_rotation_vectorize`: fold per-lane scalar ops inside a `(Vec …)` into one vector op, optionally synthesising a rotate-and-reduce form. |

The rule families in `rules.txt` are: identity/canonicalization (`add-0`,
`mul-1`, `add-a-a+0`, …), the four vectorize/rotation-vectorize operators,
associativity-balancing chains (`assoc-balan-{add,min,mul}-N`,
`assoc-balan-add-mul-N`), distribution/factoring (`distribute-mul-over-add-1`,
`factor-out-mul`, `comm-factor-N`), and negation simplification
(`simplify-sub-negate`, …). Note `create_rules`
([`pytrs/rules.py`](../RL/pytrs/rules.py)) strips the `?` markers before parsing,
so the pattern variables are matched by name.

### 2.5 The expression embedding (`TRAE`)

The observation is *not* the token sequence — it is a learned summary vector. A
Transformer autoencoder, `TRAE` in [`fhe_rl/TRAE.py`](../RL/fhe_rl/TRAE.py)
(`d_model = 256`), is pretrained separately on millions of generated expressions
(reconstruction objective, DDP across GPUs). At RL time the encoder is frozen and
`get_expression_cls_embedding(expr, model)` returns the CLS-summary vector that
becomes the 256-D observation. Expressions whose flattened token length exceeds
the model's `max_seq_length` return `None`, which terminates the episode. There
are two tokenizer variants selected in [`fhe_rl/config.py`](../RL/fhe_rl/config.py)
(`TOKENIZER_CONFIG["use_bpe"]`): a "dynamic" per-node-ID scheme (default,
`TRAE.py`) and a BPE scheme ([`fhe_rl/TRAE_bpe.py`](../RL/fhe_rl/TRAE_bpe.py)).

---

## 3. Architecture at a glance

```
                          rules.txt  ──create_rules──►  {name: RewriteRule}   (pytrs)
                                                              │
   VecLang text ──parse_sexpr──► pytrs AST                    │  action = (rule_idx, pos_idx)
        │                          │                          ▼
        │                          │                 ┌──────────────────┐
        │             ┌────────────┴───────┐         │     fheEnv       │  env.py
        │             │  TRAE encoder       │ 256-D   │  (gymnasium.Env) │
        └────────────►│  (frozen, pretrained)├───────►│  step:           │
                      └─────────────────────┘  obs    │   apply rule     │
                                                       │   recompute cost │◄── pytrs/cost.py
                                                       │   reward = Δcost │
                                                       └────────┬─────────┘
                                                  obs+mask │     │ reward
                                                           ▼     │
                                          ┌─────────────────────────────────┐
                                          │  HierarchicalMaskablePolicy      │  policy.py
                                          │   rule_head → Categorical(rule)  │
                                          │   pos_head  → Categorical(pos|r) │
                                          │   value_net → V(s)               │
                                          └─────────────────────────────────┘
                                                           │ PPO update (SB3)
                                                           ▼
                                              train.py / run.py / test.py

   Data generation (offline, feeds training):
     veclang_generator/  ── random gen (veclang_random_gen.py)  ─┐
                         ── LLM gen (chain_builder + prompt)      ├──► datasets/*.txt
                                                                  ┘
```

---

## Package layout

The repo is a `uv` workspace ([`pyproject.toml`](../RL/pyproject.toml)) with the
`rl` project depending on the editable `pytrs` member. Three Python packages:

### `fhe_rl/` — the RL agent

| Module | Key type / fn | Responsibility |
|--------|---------------|----------------|
| [`env.py`](../RL/fhe_rl/env.py) | `fheEnv` | The Gymnasium environment: state embedding, action decode, rule application, cost-based reward, action masking, the `END` action. `max_steps = 75`. |
| [`policy.py`](../RL/fhe_rl/policy.py) | `HierarchicalMaskablePolicy`, `CustomFeaturesExtractor` | Two-level actor-critic: a `rule_head` MLP → `Categorical` over rules (masked), then a `pos_head` MLP (conditioned on the one-hot rule) → `Categorical` over positions (masked), plus a `value_net`. Exposes the SB3 hooks (`forward`, `evaluate_actions`, `predict`) with combined rule+position log-probs. |
| [`train.py`](../RL/fhe_rl/train.py) | `train_agent` | Builds a `SubprocVecEnv` of 8 envs, configures PPO (lr `1e-4`, `n_steps 2048`, `batch 256`, `γ 0.99`, GAE `0.98`, 15 epochs, clip `0.1`, ent-coef `0.1`), wires an `EvalCallback` over the benchmark set and an entropy scheduler, then `model.learn(...)`. |
| [`run.py`](../RL/fhe_rl/run.py) | `run_agent` | Inference: load a trained PPO zip, reset on an input expression, roll the deterministic policy to termination, write the final expression + per-`Vec` sizes to an output file. |
| [`test.py`](../RL/fhe_rl/test.py) | `test_agent` | Benchmark-set evaluation harness, logging per-expression initial/final cost. **(Contains undefined names — see status.)** |
| [`__main__.py`](../RL/fhe_rl/__main__.py) | `main` | CLI: `python -m fhe_rl {train,test,run} [--tokenizer_type {dynamic,bpe}]`. |
| [`config.py`](../RL/fhe_rl/config.py) | `MODEL_PATHS`, `get_*` | Paths to the trained agent + embedding checkpoints, tokenizer selection, device (`cpu`). |
| [`utils.py`](../RL/fhe_rl/utils.py) | `load_expressions`, `create_rules`, `load_embeddings`, `mlp`, `calc_vec_sizes` | Dataset loading + dedup (by token sequence, excluding validation), rule loading, embedding-model loading, MLP builder, vector-size extraction. |
| [`TRAE.py`](../RL/fhe_rl/TRAE.py) | `TRAE`, `TransformerAutoencoder`, `get_expression_cls_embedding` | The dynamic-tokenizer Transformer autoencoder + the encode→CLS-summary used as the observation. Also contains its own DDP pretraining `main`. |
| [`TRAE_bpe.py`](../RL/fhe_rl/TRAE_bpe.py) | `TRAE`, `BPETokenizer` | BPE-tokenizer variant of the same. |
| [`callbacks.py`](../RL/fhe_rl/callbacks.py) | `EntCoefScheduler`, `linear_schedule` | Linear entropy-coefficient annealing during training. |
| [`logger.py`](../RL/fhe_rl/logger.py) | `log_training_details`, `log_test_results` | Run/eval logging. |
| [`model.py`](../RL/fhe_rl/model.py) | — | (auxiliary model code) |
| [`datasets/`](../RL/fhe_rl/datasets/) | — | Training/eval corpora: `benchmarks.txt` (47 labelled benchmarks), `data50.txt`, `final_llm_dataset.txt` (~38k LLM-generated), `fully_random_dataset.txt` (~21k random), `new_benchmarks_agentic.txt`. |
| [`trained_models/`](../RL/fhe_rl/trained_models/) | — | Committed checkpoints: PPO agents (`agent_*_llm_data.zip`, `agent_dynamic_random_data.zip`), `TRAE` embeddings (`embeddings_ROT_15_32_5m_*.pth`, `model_Transformer_*`), and `bpe_tokenizer.pkl`. |

### `pytrs/` — the term-rewriting system

A standalone, hand-rolled TRS (its own [`setup.py`](../RL/pytrs/setup.py) /
[`pyproject.toml`](../RL/pytrs/pyproject.toml)). It is the trusted base layer:
parse, match, rewrite, cost.

| Module | Key type / fn | Responsibility |
|--------|---------------|----------------|
| [`expr.py`](../RL/pytrs/expr.py) | `Expr`, `Const`, `Var`, `Op` | The immutable AST + `validate_expression` (operator arities, uniform `Vec` length, `<<` shape). |
| [`parser.py`](../RL/pytrs/parser.py) | `parse_sexpr`, `tokenize` | S-expression → AST, and tokenization. |
| [`serializer.py`](../RL/pytrs/serializer.py) | `expr_to_str`, `node_to_id`, op-code/range constants | AST → text; integer-ID encoding of nodes (`OP_CODES`, `VARIABLE_RANGE`, `CONST_OFFSET`, `MAX_INT_TOKENS`) used by the embedding tokenizer. |
| [`pattern.py`](../RL/pytrs/pattern.py) | `Pattern` | Pattern unification with scalar-vs-vector–aware variable binding and `<<`-second-arg handling; `lanes_template` derives a per-lane pattern from a `(Vec …)` searcher. |
| [`rewrite_rule.py`](../RL/pytrs/rewrite_rule.py) | `RewriteRule` | The heart of the TRS: per-type `apply`, the vectorize/rotation-vectorize implementations, `find_matching_subexpressions` (returns `(path, subexpr)` matches), and `apply_rule(expr, path=…)` for site-specific rewriting. Carries built-in `rotation_rules` to avoid descending past rotate-and-reduce wrappers. |
| [`rule_parser.py`](../RL/pytrs/rule_parser.py) | `parse_rules_from_text` | Regex parse of the `Rewrite { … }` text format into `RewriteRule`s. |
| [`rules.py`](../RL/pytrs/rules.py) | `create_rules`, `group_rules_from_dict` | Load `rules.txt` into `{name: RewriteRule}` (stripping `?`); group rules by base name. |
| [`cost.py`](../RL/pytrs/cost.py) | `calculate_cost`, `operations_cost`, `rotations_cost`, `get_multiplicative_depth`, `get_normal_depth`, `count_operations`, `count_nodes` | The weighted FHE cost model + structural metrics. |
| [`engine.py`](../RL/pytrs/engine.py) | `rewrite_once`, `rewrite_to_fixpoint` | Greedy fixpoint rewriting (a plain TRS driver, **not used by the RL loop** — the agent chooses rules instead). |
| [`vectorization_analyzer.py`](../RL/pytrs/vectorization_analyzer.py) | `VectorizationAnalyzer` | Coverage statistics for vectorize patterns (used by `RewriteRule.coverage_progress`). |
| [`veclang.py`](../RL/pytrs/veclang.py) | `ALL_OPS`, `SCALAR_OPS`, `VECTOR_OPS` | Operator-class sets. |
| [`util.py`](../RL/pytrs/util.py) | `evaluate_expr`, `generate_random_assignments` | Reference interpreter + random valuations (used by `apply_rule_check` to spot-verify a rewrite preserves semantics). |
| [`main.py`](../RL/pytrs/main.py), [`trs_example.py`](../RL/pytrs/trs_example.py) | — | Stand-alone demos of the TRS. |
| [`__init__.py`](../RL/pytrs/__init__.py) | re-exports | **Imports are top-level (`from serializer import …`), not package-relative** — the package only imports cleanly with `pytrs/` on `sys.path`. See status. |

### `veclang_generator/` — synthetic expression generation

Offline data generation that produces the `datasets/*.txt` corpora. Two
independent generators.

| Module | Key fn | Responsibility |
|--------|--------|----------------|
| [`veclang_random_gen.py`](../RL/veclang_generator/veclang_random_gen.py) | `generate_expression`, `main` | **Purely random** generator: recursively build scalar / `(Vec …)` / vector-op / rotation expressions to a target vector size and depth, reject those over a token-length cap. Its `main` writes a *balanced* 5,000,000-expression pretraining corpus across depth 1–15 × vec-size 1–32 — this is the `TRAE` pretraining data. |
| [`chain_builder.py`](../RL/veclang_generator/chain_builder.py) | `build_chain` | **LLM** generator: a LangChain `prompt | ChatOpenAI | StrOutputParser` chain (default model `google/gemini-2.5-flash` via OpenRouter). |
| [`prompt.py`](../RL/veclang_generator/prompt.py) | `build_veclang_prompt`, `PROMPT` | A long "VecLang Generation Protocol" prompt that asks the model for 5 structurally-unique, realistic `(Vec …)` expressions of a given size, embedding a copy of the rewrite-rule set so the model produces expressions that *match vectorization rules*. |
| [`config.py`](../RL/veclang_generator/config.py) | `GeneratorConfig` | Vec size, iteration count, output path, model/temperature/base-URL. |
| [`post_processor.py`](../RL/veclang_generator/post_processor.py) | `remove_duplication` | Dedup generated lines by token sequence. **(References undefined `recap`/`vec_size`/`get_token_sequence` — see status.)** |
| [`__main__.py`](../RL/veclang_generator/__main__.py) | `main` | CLI: `python -m veclang_generator -v <vec_size> -n <iters> -o <out>` — runs the LLM chain `n` times, then dedups. |

---

## 4. The RL loop in detail

### 4.1 Observation, action, masking

On `reset`, `fheEnv` picks the next expression (round-robin over the dataset),
records `initial_cost = calculate_cost(parse_sexpr(expr))`, and returns the
`TRAE` embedding plus the action mask. The mask
(`fheEnv.get_action_mask`) is built by, for each rule, calling
`rule.find_matching_subexpressions(parsed)` and setting the first
`min(#matches, max_positions)` position slots legal; the `END` rule is always
legal at position 0.

`step(action)` decodes `(rule_idx, pos_idx)`. For a normal rule it parses the
current expression, finds matches, takes the `pos_idx`-th match path `k`, applies
`rule.apply_rule(parsed, path=k)`, re-serialises, and computes the intermediate
reward from the new cost. `END` (or hitting `max_steps`, or an un-embeddable
result) terminates and pays the terminal percent-improvement reward. The step
function prints a coloured before/after trace (expression, cost, reward, rule,
position) — useful for the demo, indicative of interactive/manual use.

### 4.2 The hierarchical masked policy

`HierarchicalMaskablePolicy` factorises the joint action as
`P(rule) · P(pos | rule)`:

1. Reshape the flat mask to `(batch, rule_dim, max_positions)`; a rule is legal
   iff *any* of its positions is legal (`mask.any(dim=2)`).
2. `rule_head(enc)` → masked `Categorical`, sample/argmax a rule.
3. One-hot the chosen rule, concatenate with the encoding, feed `pos_head` →
   masked `Categorical` over that rule's positions, sample/argmax a position.
4. `flat_action = rule * max_positions + pos`; `value_net(enc)` gives `V(s)`.

Log-probs and entropies are summed across the two levels so SB3's PPO sees a
single combined log-prob/entropy. The features extractor is a pass-through (the
observation is already the 256-D embedding). Default head widths in `train.py`:
`rule_hidden_dims [128, 64]`, `pos_hidden_dims [64, 64]`, `value_hidden_dims
[256, 128, 64]`, all with LayerNorm + GELU.

### 4.3 Reward shaping

- Intermediate: `(current_cost - new_cost) / current_cost` — a fractional
  per-step improvement (negative if the rule made things worse).
- Terminal: `(initial_cost - final_cost) / initial_cost * 100` — total percent
  improvement, paid on `END` / `max_steps`.

There is also a `_valid_end_action` heuristic (whether any remaining rule would
reduce cost or raise "vectorization potential") that is defined but not wired
into the reward in the committed `step`.

---

## 5. The rewrite-rule system (`pytrs`)

`pytrs` is a conventional term-rewriting system, distinct from the e-graph /
equality-saturation machinery used by the CHEHAB compiler and the SFT-GRPO
trace generator. The agent never runs `pytrs` to a fixpoint; instead the RL
policy *selects* individual rule applications, and `pytrs` is the executor:

1. `create_rules("rules.txt")` → `{name: RewriteRule}`.
2. `RewriteRule.find_matching_subexpressions(ast)` enumerates every applicable
   `(path, subexpr)` site (BFS for pattern rules, recursive `Vec`-scan for
   vectorize rules), filtering to sites where application actually succeeds.
3. `RewriteRule.apply_rule(ast, path=k)` rewrites at exactly one site, rebuilding
   the tree along the path (with special handling so that rewriting the left
   operand of a rotate-wrapper `(VecAdd vec (<< vec shift))` rebuilds the
   companion `<<` operand to reference the new vector).

Soundness rests on every rule being an equational identity; `apply_rule_check`
exists to spot-check a rewrite against random valuations via the reference
interpreter, but the RL loop trusts the rules rather than re-verifying each step.

This "actions are rule applications, so rewrites are sound by construction" stance
is exactly the principle that [SFT-GRPO](sft-grpo.md) later adopts (its
`RewriteAction` triple of rule/target-id/direction is the LLM-policy analogue of
this baseline's `(rule_idx, pos_idx)`), and the same rule families (vectorize-N,
assoc-balan, identity, distribute/factor) recur there. The difference is the
representation of state and policy: a frozen Transformer embedding + PPO here,
versus a fine-tuned language model over ID-annotated text there.

---

## 6. Expression generation (`veclang_generator`)

Two corpora feed the system:

- **Random** (`veclang_random_gen.py`): structurally valid but semantically
  arbitrary expressions, generated by depth-bounded recursion over the operator
  grammar with random vector sizes and rotation shifts. Used primarily to
  **pretrain `TRAE`** (the `main` writes the balanced 5M-line file referenced in
  `TRAE.py`), and as one RL training corpus (`fully_random_dataset.txt`).
- **LLM** (`chain_builder.py` + `prompt.py`): asks a chat model for batches of 5
  "realistic, benchmark-like" `(Vec …)` expressions that are non-trivially
  vectorizable. The prompt inlines the full rewrite-rule list so generated
  expressions are reachable by the rules. Produces `final_llm_dataset.txt`.

`utils.load_expressions` then deduplicates by token sequence and excludes
anything matching the validation/benchmark set, so train and eval do not overlap.

---

## 7. How to run / train it

The CLI is `python -m fhe_rl` from the `RL/` directory (rules and dataset paths
are resolved relative to the working directory, e.g. `rules.txt`,
`./fhe_rl/datasets/...`).

```bash
# show resolved config (paths, tokenizer, device)
python -m fhe_rl --show_config

# train PPO (8 parallel envs, 2,000,000 timesteps; dataset hard-coded in __main__.py)
python -m fhe_rl train [--tokenizer_type {dynamic,bpe}]

# evaluate on the benchmark set
python -m fhe_rl test  [--tokenizer_type {dynamic,bpe}]

# optimize a single file: read input expression, write optimized expression + vec sizes
python -m fhe_rl run <input_expr_file> <output_vector_file>
```

Generate data offline:

```bash
# LLM generator (needs an OpenRouter/OpenAI key for ChatOpenAI)
python -m veclang_generator -v 4 -n 100 -o vec_lang_expressions.txt

# random generator / TRAE pretraining corpus
python RL/veclang_generator/veclang_random_gen.py
```

Dependencies are an `gymnasium` + `stable-baselines3` + `sb3-contrib` RL stack
plus a `langchain`/`langchain-openai` data-gen stack and `torch`
([`pyproject.toml`](../RL/pyproject.toml),
[`requirements.txt`](../RL/requirements.txt)); the pinned environment in
`requirements.txt` is an Intel XPU build (`torch==2.9.1+xpu`). Training selects
CPU vs CUDA via the `cpu` / `cu121` uv extras and reads `SLURM_JOB_ID` for run
naming, consistent with HPC batch execution (see [slurm-jobs.md](slurm-jobs.md)).

---

## Notes / status

This is **baseline/legacy** code and should be read as such, not as a maintained
production path:

1. **Predates the LLM contributions.** The agent logic originated on the
   `egraph_reinforcement_learning_trs` branch in mid-2025; the later
   `uv`-bootstrap commits (April 2026) only repackaged it. The conceptual line
   of descent runs RL-baseline → [SFT-GRPO](sft-grpo.md) (which keeps "one action
   = one sound rewrite rule" but swaps PPO-over-embedding for an LLM policy and a
   constrained FHE-cost reward).
2. **`README.md` is empty** — there is no first-party narrative for this tree.
3. **Several files contain undefined references / will not run as committed.**
   `fhe_rl/test.py` uses `test_env`, `dones`, and `final_expr` that are never
   defined; `veclang_generator/post_processor.remove_duplication` references
   `recap`, `vec_size`, and `get_token_sequence` that do not exist in scope.
   These look like mid-refactor leftovers.
4. **`pytrs` uses top-level (non-relative) imports** (`from serializer import …`
   inside the package), so it only imports with `pytrs/` on `sys.path`
   (`veclang_random_gen.py` does `sys.path.append("./pytrs")`); as a normal
   installed package its internal imports would need fixing.
5. **The reward is the cost model, and the cost model is a static proxy.**
   `calculate_cost` is a weighted op/rotation/depth sum, not measured HE runtime.
   The project's later note that *cost-model ≠ HE time* (and that multiplicative
   depth and rotations should be weighted more heavily) is precisely the critique
   that motivated SFT-GRPO's v2 structural reward; this baseline optimizes the
   plain scalar cost.
6. **`_valid_end_action` is dead** in the committed `step` (defined, never
   called), and `run.py` has a large commented-out "stop after N bad steps"
   block — both hints of in-progress experimentation rather than a frozen
   release.

What *is* solid and reusable here is `pytrs` itself — a clean, self-contained
VecLang parser + pattern-matcher + rewrite engine + cost model — and the
framing of FHE optimization as a sequence of sound rewrite-rule applications,
which the rest of the project builds on.

---

## Related material

- [sft-grpo.md](sft-grpo.md) — the direct LLM-policy descendant of this idea;
  reuses the same rewrite-rule grammar and the same soundness-by-construction
  argument, with a trained model instead of PPO-over-embeddings.
- [fhe-evolve.md](fhe-evolve.md) — evolutionary optimizer over the same VecLang
  target (different search; full-expression rewrites with an equivalence proof).
- [fhe-agentic.md](fhe-agentic.md) — frozen agent + external verifier over the
  same target.
- [slurm-jobs.md](slurm-jobs.md) — the HPC harness used to run training jobs.
