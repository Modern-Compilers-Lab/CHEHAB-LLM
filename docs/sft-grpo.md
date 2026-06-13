# SFT-GRPO

Code-level documentation for the **SFT-GRPO pipeline**
([chehab-llm/sft-grpo/](../chehab-llm/sft-grpo/)): a two-stage training pipeline
that fine-tunes a small language model into a specialised *policy* for rewriting
CHEHAB **VecLang** expressions into cheaper homomorphic-encryption equivalents.
Stage I is supervised fine-tuning (SFT) on a synthesised reasoning corpus; Stage
II is reinforcement learning with **GRPO** (Group Relative Policy Optimization)
against an FHE-cost reward under a constrained Lagrangian.

This is a different optimization strategy from the others documented here. Where
the [agentic optimizer](fhe-agentic.md) uses a *frozen, general-purpose* coding
agent guided by an external verifier, SFT-GRPO **trains a dedicated model** whose
every output is a rewrite-rule application. The two approaches share the same
target language (VecLang) and the same goal (reduce FHE cost while preserving
semantics) but differ fundamentally in where the intelligence lives — in the
prompt-time tool loop, or in the model weights.

> **The soundness argument is structural, not a verifier.**
>
> Every action the policy can emit is a rule application drawn from the existing
> CHEHAB compiler's rule grammar, and every rule in that grammar is a *proven
> equational identity*. So the rewritten expression is equivalent to the original
> by construction — there is no separate equivalence checker in the loop. The
> reward only has to score *cost*, not *correctness*.

## Contents

1. [Architecture and the soundness argument](#1-architecture-and-the-soundness-argument)
2. [The action representation](#2-the-action-representation)
3. [Stage 0 — data generation (the thinking corpus)](#3-stage-0--data-generation-the-thinking-corpus)
4. [Stage I — supervised fine-tuning](#4-stage-i--supervised-fine-tuning)
5. [Stage II — GRPO reinforcement learning](#5-stage-ii--grpo-reinforcement-learning)
6. [Cost model and structural metrics](#6-cost-model-and-structural-metrics)
7. [The reward and the constrained Lagrangian](#7-the-reward-and-the-constrained-lagrangian)
8. [The 2×2 variant matrix](#8-the-22-variant-matrix)
9. [Shared code and the action parser](#9-shared-code-and-the-action-parser)
10. [Dependencies and setup](#10-dependencies-and-setup)
11. [Running, evaluating, and reproducing](#11-running-evaluating-and-reproducing)

### At a glance

- **Goal.** Train a 7B policy that, given a VecLang expression, proposes one
  rewrite-rule application at a time; applied iteratively, the sequence drives
  the expression toward lower FHE cost.
- **Base model.** `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (4-bit QLoRA throughout).
- **Three components.** `data_generation/` builds the corpus; `training/sft/`
  fine-tunes; `training/grpo/` reinforces. `training/common/` holds the shared
  action format and prompt templates.
- **Soundness by construction.** Actions are rule applications from the compiler's
  rule grammar (each a proven identity), so no separate verifier is needed.
- **Two reasoning channels × two reward shapes.** `cot` (emit `<think>…</think>`
  then the action) vs `nocot` (action only); `v1` (signed cost delta) vs
  `v2_structural` (a 4-axis FHE-specific reward). Three of the four cells trained
  stably; `nocot-v2` collapsed.

The end-to-end flow:

```
egraph traces  ->  data_generation/  ->  thinking corpus (jsonl)
                                               |
                                               v
                                        training/sft/   ->  SFT model (cot / nocot)
                                               |
                                               v
                                        training/grpo/  ->  trained policy
                                               |
                                               v
                                  test_grpo_opt_loop.py  ->  iterative rewrite at inference
```

---

## 1. Architecture and the soundness argument

### 1.1 Why train a model instead of prompting one

An expression optimizer can be built in two ways: take a powerful general model
and constrain it at inference time with tools and a verifier (the
[agentic approach](fhe-agentic.md)), or train a small model so that the
optimization behaviour lives in its weights. SFT-GRPO is the second. The payoff is
a cheap, fast, specialised policy; the cost is a training pipeline.

The pipeline is organised so the model is only ever asked to make *one kind of
decision*: **which rewrite rule to apply, to which node, in which direction.**
Everything else — parsing, applying the rule, scoring the result — is done by
deterministic Python.

### 1.2 The soundness argument

The crucial design decision is that the policy's action space *is* the CHEHAB
compiler's rewrite-rule grammar. Each rule (e.g. `mul-vectorize-2`,
`assoc-balan-add-3`, `add-a-a+0`) is an equational identity the compiler already
proves sound. Because the policy can only ever *apply such a rule*, any sequence
of actions transforms the expression into a *provably equivalent* one. There is
therefore no equivalence verifier in the training or inference loop — a sharp
contrast with the agentic optimizer, whose freedom to emit arbitrary VecLang
*requires* a random→symbolic→SMT verification gate.

This is what lets the reward be purely about cost: correctness is not something
the reward has to defend, because invalid rewrites are simply not expressible.
(An action that does not *apply* at the chosen node is a no-op, not a wrong
answer; it is penalised for being unproductive, not for being unsound.)

### 1.3 The three components

```
sft-grpo/
|- data_generation/   # Stage 0: synthesise a reasoning corpus from egraph traces
|- training/
|  |- common/         # shared action-format parser + prompt templates
|  |- sft/            # Stage I: supervised fine-tuning (LoRA)
|  `- grpo/           # Stage II: GRPO with a constrained reward
`- training_logs/     # training-curve extraction + plots
```

---

## 2. The action representation

### 2.1 ID-annotated VecLang

So the policy can name *which* node to rewrite, expressions are rendered with
explicit node-ID tokens of the form `<ID:N>` immediately after each operator.
[`training/grpo/expr_utils.py`](../chehab-llm/sft-grpo/training/grpo/expr_utils.py)
parses and renders this form (`ID_TOKEN_RE = re.compile(r"^<ID:(\d+)>$")`):

```
(Vec <ID:0> (+ <ID:1> a b) (* <ID:2> c d))
```

The AST node is a frozen dataclass `ExprNode(op, node_id, children)`. Parsing
(`_parse_expression_with_ids`) returns both the root and an `id_to_path` map from
each node ID to its position in the tree, so an action that names a node ID can be
applied at the right path.

### 2.2 The action triple

The policy's output decodes to a **`RewriteAction`** — the *action triple*:

```python
@dataclass(frozen=True)
class RewriteAction:
    rule: str          # e.g. "mul-vectorize-2"
    target_id: int     # the <ID:N> to apply it at
    direction: str     # "forward" or "backward"
```

`direction` matters because equational rules are bidirectional: `forward` applies
the identity left-to-right (usually the cost-reducing direction, e.g. vectorize),
`backward` applies it right-to-left (sometimes needed to set up a later rewrite).

### 2.3 The rule grammar

The allowed rule names are a fixed vocabulary shared between the data-generation
system prompt
([`data_generation/prompts/common.py`](../chehab-llm/sft-grpo/data_generation/prompts/common.py))
and the rule-application code in `expr_utils.py`. The main families:

| Family | Examples | Effect |
|--------|----------|--------|
| Vectorization | `add-vectorize-N`, `mul-vectorize-N`, `sub-vectorize-N`, `neg-vectorize-N` | fold N scalar ops into one `VecAdd`/`VecMul`/… over packed `Vec`s |
| Rotation vectorization | `rot-add-vectorize-N`, `rot-mul-vectorize-N`, `rot-min-vectorize-N` | fuse rotate-and-reduce patterns into `VecAddRot`/`VecMulRot`/… |
| Identity / canonicalization | `add-a-a+0`, `mul-a-a*1`, `add-a-b-0+a-b`, `mul-a-b-1-a-b` | introduce/eliminate identity elements |
| Associativity / balancing | `assoc-balan-{add,mul,min}-{1..6}` | rebalance an operator chain to reduce depth |
| Distribution / splitting | `distribute-mul-over-add-1`, `exp-split-{add,mul}-N` | restructure for a downstream rewrite |
| Constant folding | `constant-fold` | evaluate a constant subtree |

`expr_utils.py` implements the application of each family —
`_apply_vectorize`, `_apply_rotation_vectorize`, `_apply_identity_rule`,
`_apply_constant_fold` — plus the forward/backward dispatch
(`_apply_rule_at_path`, `_apply_rule_at_path_backward`) and the enumeration of
*which* rules are applicable at the current state
(`list_applicable_actions_for_state`, and a capped variant
`list_applicable_actions_for_state_limited`).

---

## 3. Stage 0 — data generation (the thinking corpus)

Before any training, the pipeline builds a **thinking corpus**: a JSONL dataset
that pairs each step of an equality-saturation (e-graph) optimization trace with a
synthesised *reasoning chain* explaining why that rewrite was the right move. The
supervised target therefore carries both a decision (the action triple) and the
*why* behind it. The entry point is
[`data_generation/main.py`](../chehab-llm/sft-grpo/data_generation/main.py).

### 3.1 What it consumes and produces

Input is a JSON file of `OptimizationTrace` records (the schema lives in
[`schemas.py`](../chehab-llm/sft-grpo/data_generation/schemas.py)): each trace has
the original expression, the vector width, and a list of `TraceStep`s, where each
step records the applied `rule`, the `type` (forward/backward), the AST `path`,
the `target_id`, and the local/whole expression before and after.

Output is a JSONL of `TrainingExample` records:

```python
TrainingExample(
    input = "<VecLang expression>",
    output = TrainingExampleOutput(
        reasoning = "<LLM-generated justification>",
        prediction = {"target_id": 42, "rule": "mul-vectorize-2", "direction": "forward"},
    ),
    metadata = TrainingExampleMetadata(vector_width, path, provider, model, rule_type),
    quality  = QualityMetrics(...),   # non-blocking validation scores
)
```

### 3.2 The two generation methods

The reasoning chains are produced by one of two strategies (selected with
`--generation-method`), both subclasses of `BaseCoTGenerator`
([`cot_generator_base.py`](../chehab-llm/sft-grpo/data_generation/cot_generator_base.py)):

- **Rationalization**
  ([`cot_generator_rationalization.py`](../chehab-llm/sft-grpo/data_generation/cot_generator_rationalization.py)).
  The generator is *given the ground-truth action* and asked to justify why that
  rule applies. This is cheap and high-coverage, so it produces the bulk of the
  corpus. Temperature defaults low (~0.3) for consistent, on-topic justifications.
- **Rejection sampling**
  ([`cot_generator_rejection.py`](../chehab-llm/sft-grpo/data_generation/cot_generator_rejection.py)).
  The generator sees *only the expression and the rule list* — not the answer —
  draws up to `--max-samples-per-step` candidate chains, extracts the decision
  from each, and **keeps only those whose extracted action matches the ground
  truth**. This yields a smaller, higher-confidence subset where the model
  genuinely *derived* the right action. A `RejectionSamplingStats` object tracks
  match rates and rule/target/direction mismatches.

Both share `extract_decision` (regex-parses `Target=`, `Rule=`, `Direction=` out
of the reasoning), `validate_reasoning_format`, and `clean_reasoning`.

### 3.3 The system prompt and reasoning template

`prompts/common.py` holds a detailed `SYSTEM_CONTEXT` that teaches the model the
FHE domain: the scalar/vector node types, the ciphertext-vs-plaintext distinction
(`Composed Expression (Ct)`, `Symbol (Ct)`, `Num (Pt)`), the exact allowed rule
names and their patterns/conditions, and a **four-step reasoning template**:

1. **Structural analysis** — scan for optimization targets, characterize operands.
2. **Condition evaluation** — state the rule's precondition and check it
   explicitly (PASS/FAIL).
3. **Transformation & benefit** — describe the rewrite operationally and explain
   the FHE benefit (optimization vs. canonicalization).
4. **Decision** — emit `Target=<id>`, `Rule=<name>`, `Direction=<forward|backward>`.

`prompts/rationalization.py` and `prompts/rejection_sampling.py` are the
corresponding user templates (the former substitutes the ground-truth action; the
latter withholds it).

### 3.4 Orchestration, providers, and observability

`main.py` drives a `DatasetBuilder`
([`dataset_builder.py`](../chehab-llm/sft-grpo/data_generation/dataset_builder.py))
that runs generation asynchronously with concurrency controls
(`--concurrency`, `--step-concurrency`, `--step-batch-size`), rate-limit jitter,
checkpoint/resume (`--checkpoint`, `--no-resume`), and optional Langfuse tracing.

The LLM backend is pluggable via
[`llm_providers.py`](../chehab-llm/sft-grpo/data_generation/llm_providers.py)
(`LLMProviderFactory`), built on **LangChain** chat models —
`openai`, `anthropic`, `groq`, `openrouter`, and `vllm`. Output quality is scored
(but not gated) by [`validators.py`](../chehab-llm/sft-grpo/data_generation/validators.py)
into a `QualityMetrics` record (structural checks, decision-extraction match,
reference validity, an `overall_score`), and generation spend is estimated by
[`cost_calculator.py`](../chehab-llm/sft-grpo/data_generation/cost_calculator.py)
(via `tiktoken` + `litellm` pricing). The full parameter reference is
[`data_generation/USAGE_GUIDE.md`](../chehab-llm/sft-grpo/data_generation/USAGE_GUIDE.md).

---

## 4. Stage I — supervised fine-tuning

Stage I fine-tunes the base model on the thinking corpus until the policy reliably
emits parseable, applicable actions in the expected chat format. Entry point:
[`training/sft/train.py`](../chehab-llm/sft-grpo/training/sft/train.py).

### 4.1 Two SFT variants from one corpus

Two SFT models are trained from the same corpus, one per downstream GRPO reasoning
channel:

| Variant | Assistant target | Used by |
|---------|------------------|---------|
| **cot-SFT** | `<think>…</think>` reasoning + the action | cot-GRPO (v1, v2) |
| **nocot-SFT** | the action only | nocot-GRPO (v1) |

The reasoning span is toggled in data preparation
([`prepare_data.py`](../chehab-llm/sft-grpo/training/sft/prepare_data.py)) with
`--include_cot` / `--no_include_cot`. The same `prepare_data.py` also selects the
*action format* (`--action_mode`): `json` (emit the action triple as a JSON block)
or `indexed` (emit `Action: N`, selecting from a numbered candidate list). It
renders the assistant turn via the shared `render_json_assistant` /
`render_index_assistant` helpers and produces a Hugging Face `DatasetDict` with
train/validation splits and a `messages` column.

### 4.2 Training configuration

`train.py` uses **Unsloth** (`FastLanguageModel.from_pretrained`, 4-bit) with the
TRL `SFTTrainer`:

- Base model: `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (`--model_name`).
- LoRA adapter: **`r=16`, `α=16`, `dropout=0`**, on the q/k/v/o/gate/up/down
  projections.
- Single epoch (`--epochs 1`), `--learning_rate 5e-5`, AdamW 8-bit, linear
  schedule, `--max_seq_length 8192`, `--batch_size 4`, `--grad_accum 4`,
  `--seed 3407`.
- Conversations are formatted with the tokenizer's chat template
  (`apply_chat_template(add_generation_prompt=False)`).

Supporting files: [`callbacks.py`](../chehab-llm/sft-grpo/training/sft/callbacks.py)
(custom evaluation callback), [`merge_adapter.py`](../chehab-llm/sft-grpo/training/sft/merge_adapter.py)
(merge the LoRA adapter into the base weights so GRPO can load a single
checkpoint), [`test_sft_model.py`](../chehab-llm/sft-grpo/training/sft/test_sft_model.py)
(checkpoint smoke test), and
[`pipeline/reformat_for_index_selection.py`](../chehab-llm/sft-grpo/training/sft/pipeline/reformat_for_index_selection.py)
(reshape a corpus into the indexed-action form).

---

## 5. Stage II — GRPO reinforcement learning

Stage II sharpens the SFT-trained policy against an FHE-cost reward, using TRL's
`GRPOTrainer` with a co-resident vLLM server for rollout generation. Entry point:
[`training/grpo/train.py`](../chehab-llm/sft-grpo/training/grpo/train.py).

### 5.1 GRPO in one paragraph

GRPO (Group Relative Policy Optimization) is a critic-free policy-gradient method:
for each prompt it samples a *group* of N completions, scores each with the reward
function, and uses the group's mean/spread to compute a relative advantage per
completion (no separate value network). Here each completion is one proposed
action; the reward is how much that action improves FHE cost (subject to the
validity/format constraints in section 7).

### 5.2 Training configuration

- Policy: the merged SFT checkpoint (`--policy_model`), loaded via Unsloth in
  4-bit (`--load_in_4bit`).
- LoRA adapter: **`r=32`, `α=64`, `dropout=0.05`** — deliberately higher capacity
  than SFT, because GRPO must move the policy further than format-following.
- **N = 16 rollouts per prompt** (`--num_rollouts`), `--learning_rate 2e-5`, one
  epoch, `--per_device_train_batch_size 2`, `--gradient_accumulation_steps 4`,
  `--max_seq_length 8192`.
- Rollouts are generated by a **co-resident vLLM** server
  (`--vllm_base_url`, default `http://localhost:8000/v1`,
  `--vllm_gpu_memory_utilization 0.7`).
- `--reward_version` selects the reward shape: **`v1`** or **`v2_structural`**
  (the cot/nocot reasoning channel is the separate prompt-format axis from
  Stage I).

### 5.3 The optimization environment

[`environment.py`](../chehab-llm/sft-grpo/training/grpo/environment.py) provides a
stateful RL environment, `GRPOEnvironment`, over which the reward is computed:

- `reset(expression) -> RewriteState` — parse the expression into a
  `RewriteState(expression, root, id_to_path)`.
- `available_actions()` — enumerate the applicable rule applications at the
  current state.
- `step(action: RewriteAction) -> StepResult` — apply the rule, compute the cost
  delta and reward, and return `(state, expression, reward, done, info)`. The
  episode terminates on an invalid/no-op action (`stop_on_invalid`,
  `stop_on_noop`) or at `max_steps`.

### 5.4 Data preparation

[`prepare_data.py`](../chehab-llm/sft-grpo/training/grpo/prepare_data.py) converts
the corpus into GRPO prompts. In `indexed` mode it applies prompt-construction
restrictions: a **candidate cap** (`max_actions`), an **identity-rule filter**
(`include_unconditional_identities`), and an optional **shallow target preview**
(`include_target_preview`, showing each candidate's resulting subtree up to depth
2 / 64 nodes) so the policy can see the consequence of each action without the
full rewritten expression. The action mode and CoT flags are resolved by
[`prompting_config.py`](../chehab-llm/sft-grpo/training/grpo/prompting_config.py)
from CLI args or `GRPO_PROMPT_ACTION_MODE` / CoT environment variables.
[`build_oracle_action_candidates.py`](../chehab-llm/sft-grpo/training/grpo/build_oracle_action_candidates.py)
precomputes candidate lists.

---

## 6. Cost model and structural metrics

The reward needs a scalar notion of "cheaper." Two cost views are used.

### 6.1 The weighted cost (`CostWeights`)

`expr_utils.compute_cost(node, weights)` sums per-node costs with the FHE-flavoured
weights in `CostWeights` (defaults shown):

```python
@dataclass(frozen=True)
class CostWeights:
    op_scalar: float = 1.0    # scalar +, *, - are full price
    op_vector: float = 0.25   # vector ops amortise across lanes
    op_other: float = 1.0
    rotation: float = 1.0     # rotations are charged
    depth: float = 0.1        # tree depth penalty
    mul_depth: float = 0.2    # multiplicative-depth penalty (the FHE bottleneck)
```

Supporting structural functions in `expr_utils.py`: `_operation_cost`,
`_rotation_count`, `_tree_depth`, and `_mul_depth` (the longest multiply chain —
the dominant FHE objective, mirrored from the agentic optimizer's metric).

### 6.2 Structural metrics for the v2 reward

[`pipeline/expr_metrics.py`](../chehab-llm/sft-grpo/training/grpo/pipeline/expr_metrics.py)
exposes the four FHE-specific signals the structural reward decomposes into:
weighted **cost**, **multiplicative depth**, **rotation count**, and
**vectorization ratio** (the fraction of operations that are vector ops). These
are the bottleneck-relevant quantities that a single cost scalar can blur
together.

---

## 7. The reward and the constrained Lagrangian

The reward
([`rewards.py`](../chehab-llm/sft-grpo/training/grpo/rewards.py)) combines a cost
signal with validity and format terms, and is *scalarised under a constrained
Lagrangian* so that format and validity act as constraints rather than freely
tradable bonuses.

### 7.1 The reward components

A completion is scored on three axes
([`pipeline/reward_model.py`](../chehab-llm/sft-grpo/training/grpo/pipeline/reward_model.py)):

- **cost improvement** — how much the applied action reduced cost,
- **validity violation** — whether the action was actually applicable,
- **format violation** — whether the completion parsed into a well-formed action
  (and, in cot mode, carried a `<think>` block).

### 7.2 v1 — signed cost delta

[`pipeline/constrained_advantage.py`](../chehab-llm/sft-grpo/training/grpo/pipeline/constrained_advantage.py)
defines the v1 reward: a clipped, normalised signed cost delta,

```python
improvement = clip(-1, 1, (before_cost - after_cost) / max(1, before_cost))
```

A productive rewrite earns positive reward; a no-op or cost-increasing one is
penalised, with validity/format violations adding Lagrangian penalties.

### 7.3 v2 — structural 4-axis reward

[`pipeline/constrained_advantage_v2.py`](../chehab-llm/sft-grpo/training/grpo/pipeline/constrained_advantage_v2.py)
replaces the single cost delta with a weighted combination of the four structural
signals (default weights, summing to 1.0 so the magnitude stays comparable to v1
and the same Lagrangian tuning applies):

```python
improvement = ( w_cost      * norm(delta_cost)        # 0.3
              + w_mul_depth  * norm(delta_mul_depth)   # 0.4  (the FHE bottleneck)
              + w_rotations  * norm(delta_rotations)   # 0.2
              + w_vec_ratio  * (delta_vec_ratio) )     # 0.1
```

The motivation: on several benchmarks the v1 cost scalar turned out to be
anti-correlated with measured HE runtime, so v2 rewards the *structural* changes
(especially reducing multiplicative depth) that actually move runtime.

### 7.4 The Lagrangian dual ascent

[`pipeline/lagrangian.py`](../chehab-llm/sft-grpo/training/grpo/pipeline/lagrangian.py)
keeps the violation rates near target thresholds by dual ascent. The state holds
multipliers (defaults `lambda_r=0.7`, `lambda_validity=0.2`, `lambda_format=0.1`);
the config sets a dual step size (`lr=0.01`), target rates
(`validity_threshold=0.05`, `format_threshold=0.01`), and a cap
(`lambda_max=0.5`). After each batch, `update_lagrangian` raises a penalty weight
when its observed violation rate exceeds the target and relaxes it otherwise — so
the policy is pushed to keep invalid/malformed outputs rare, while the cost reward
drives the actual optimization.

---

## 8. The 2×2 variant matrix

The design space is reasoning channel (cot / nocot) × reward shape
(v1 / v2_structural). Three of the four cells trained stably; one collapsed:

| Variant | Reasoning | Reward | Outcome |
|---------|-----------|--------|---------|
| **nocot-v1** | action only | v1 cost delta | stable; cheapest to serve |
| **cot-v1** | `<think>…</think>` + action | v1 cost delta | stable; longer rollouts |
| **cot-v2** | `<think>…</think>` + action | v2 structural | stable; structural reward usable |
| **nocot-v2** | action only | v2 structural | **training collapse** (degenerate group variance) |

The `nocot-v2` collapse is a GRPO failure mode: with no reasoning channel and a
multi-axis reward, groups of rollouts too often produced identical
zero-variance scores, leaving no relative advantage signal to learn from — visible
as a spike in the *fraction of zero-reward-std batches* in the training curves.

---

## 9. Shared code and the action parser

[`training/common/`](../chehab-llm/sft-grpo/training/common/) holds the code shared
by both stages so SFT targets and GRPO completions are parsed identically.

### 9.1 `action_formats.py` — robust action parsing

[`action_formats.py`](../chehab-llm/sft-grpo/training/common/action_formats.py)
turns model text into an action index, tolerant of three output styles (tried in
order):

1. **bare integer** — `"3"`,
2. **keyword form** — `"Action: 3"` / `"Action 3"` (case-insensitive, anywhere),
3. **trailing-integer fallback** — the final integer in a longer chain-of-thought.

`find_action_index(actions, prediction)` matches an action triple against a
numbered candidate list to recover its 1-indexed position. `render_json_assistant`
and `render_index_assistant` produce the SFT assistant targets in the two action
formats, optionally wrapping reasoning in `<think>…</think>`.

### 9.2 `prompting.py` — the prompt templates

[`prompting.py`](../chehab-llm/sft-grpo/training/common/prompting.py) holds the
compact `SYSTEM_PROMPT` (node types, allowed rule names, hard constraints on exact
rule names / numeric IDs / direction values) and the user-prompt templates:
`SFT_JSON_USER_PROMPT_TEMPLATE`, `GRPO_JSON_USER_PROMPT_TEMPLATE` (which injects a
pre-filtered `{available_actions_block}`), and the indexed-mode `INDEX_*`
templates with and without a thinking span.
[`grpo/prompts/templates.py`](../chehab-llm/sft-grpo/training/grpo/prompts/templates.py)
re-exports these so the GRPO code has a stable import path.

---

## 10. Dependencies and setup

Each stage pins its own `requirements.txt`. The versions are deliberately pinned
to a mutually compatible Unsloth / vLLM / TRL stack — newer TRL/Transformers/Torch
can break Unsloth patching or GRPO imports.

### 10.1 Data generation

[`data_generation/requirements.txt`](../chehab-llm/sft-grpo/data_generation/requirements.txt) —
an LLM-orchestration stack, no GPU training deps:

```
langchain, langchain-core, langchain-openai, langchain-anthropic, langchain-groq
litellm, tiktoken          # provider routing + token/cost accounting
pydantic                   # the trace / example schemas
aiofiles, backoff, tqdm    # async IO, retry, progress
langfuse, python-dotenv    # tracing + config
```

### 10.2 SFT

[`training/sft/requirements.txt`](../chehab-llm/sft-grpo/training/sft/requirements.txt) —
the training stack (pinned):

```
torch==2.9.0           transformers==4.57.2   trl==0.23.0
datasets==4.8.3        accelerate==1.13.0     peft==0.18.1
bitsandbytes==0.49.2   unsloth==2025.11.1     unsloth-zoo==2025.11.2
numpy==2.2.6           wandb==0.25.1          sentencepiece==0.2.1
```

### 10.3 GRPO

[`training/grpo/requirements.txt`](../chehab-llm/sft-grpo/training/grpo/requirements.txt) —
the SFT stack **plus vLLM and xformers** for rollout generation:

```
(all of the SFT stack, same pins) + vllm==0.11.2 + xformers==0.0.33.post1
+ torchvision==0.24.0 + torchaudio==2.9.0
```

### 10.4 Hardware

The 7B base model is trained as 4-bit QLoRA throughout, so a single modern GPU is
sufficient for SFT. GRPO additionally co-locates a vLLM rollout server on the same
GPU (`--vllm_gpu_memory_utilization 0.7`), so it is the more memory-intensive
stage. In practice these stages run as SLURM batch jobs on the HPC cluster (see
[slurm-jobs.md](slurm-jobs.md)).

---

## 11. Running, evaluating, and reproducing

### 11.1 Reading order

1. **README** — [`chehab-llm/sft-grpo/README.md`](../chehab-llm/sft-grpo/README.md)
   (the project's own summary and the canonical reading order).
2. **Data-generation reference** —
   [`data_generation/USAGE_GUIDE.md`](../chehab-llm/sft-grpo/data_generation/USAGE_GUIDE.md).
3. **SFT entry** — `training/sft/train.py`.
4. **GRPO entry** — `training/grpo/train.py`.
5. **Inference loop** — `training/grpo/test_grpo_opt_loop.py`.

### 11.2 The three stages, end to end

```bash
# Stage 0 — synthesise the thinking corpus from egraph traces
cd chehab-llm/sft-grpo/data_generation
python main.py --input traces.json --output cot_dataset.jsonl \
    --provider openrouter --generation-method rationalization

# Stage I — supervised fine-tuning (produce cot-SFT and/or nocot-SFT)
cd ../training/sft
python prepare_data.py --include_cot   ...   # or --no_include_cot for nocot
python train.py --dataset_path <hf_dataset> --output_dir outputs/ \
    --model_name unsloth/Qwen2.5-7B-Instruct-bnb-4bit
python merge_adapter.py ...                  # merge LoRA for GRPO loading

# Stage II — GRPO against the FHE-cost reward
cd ../grpo
python prepare_data.py ...                   # json or indexed action mode
python train.py --policy_model <merged_sft> --dataset_path <grpo_dataset> \
    --reward_version v2_structural --num_rollouts 16
```

### 11.3 Evaluation and the inference loop

The trained policy is used in a **closed loop** by
[`test_grpo_opt_loop.py`](../chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py):
reset the environment to an initial expression, then repeatedly format the prompt
(with the available actions), generate a completion via vLLM, parse the action,
apply it, and record the cost delta — until convergence (max steps, a no-op, or an
invalid action). It reports the final expression, the total cost delta, the step
count, and the KL from the reference model.
[`evaluation/final_eval.py`](../chehab-llm/sft-grpo/training/grpo/evaluation/final_eval.py)
runs this over a benchmark suite and aggregates the metrics;
[`test_grpo_model.py`](../chehab-llm/sft-grpo/training/grpo/test_grpo_model.py) is
a single-step smoke test.

### 11.4 Diagnostics and tests

- [`diagnostics/action_sanity.py`](../chehab-llm/sft-grpo/training/grpo/diagnostics/action_sanity.py) —
  validate action enumeration (duplicates, malformed actions).
- [`diagnostics/cot_ablation.py`](../chehab-llm/sft-grpo/training/grpo/diagnostics/cot_ablation.py) —
  compare cot vs nocot policies on the same benchmarks.
- [`token_stats.py`](../chehab-llm/sft-grpo/training/grpo/token_stats.py) — prompt
  token accounting.
- `training/grpo/tests/` — `test_environment_traces.py` (environment step
  semantics + cost), `test_rewards_traces.py` (reward scalarisation + Lagrangian
  updates), `test_pipeline_imports.py` (import/circularity guard).

### 11.5 Training curves

[`training_logs/plot_training_curves.py`](../chehab-llm/sft-grpo/training_logs/plot_training_curves.py)
parses the GRPO run logs (`grpo_cot_v1.log`, `grpo_cot_v2.log`,
`grpo_nocot_v1.log`), strips ANSI codes, extracts logged metrics
(`rewards/reward_fn/mean`, `reward_std`, `completions/mean_length`, `kl`,
`frac_reward_zero_std`), and renders a 3-panel figure (completion length, KL
divergence, zero-variance-batch fraction) with a 40-step moving average. The
zero-variance panel is what makes the `nocot-v2` collapse visible. Outputs
`grpo_training_curves.{pdf,png}`.

---

## Related material

- [fhe-agentic.md](fhe-agentic.md) — the agentic FHE optimizer: the *other* way to
  optimize VecLang (a frozen agent + external verifier instead of a trained
  policy). Useful contrast for the soundness argument.
- [fhe-evolve.md](fhe-evolve.md) — the evolutionary optimizer, another strategy
  over the same VecLang target.
- [mcp-server.md](mcp-server.md) / [fhe-assistant.md](fhe-assistant.md) — the MCP
  tool surface and the PydanticAI agent that consume the same compiler.
- [slurm-jobs.md](slurm-jobs.md) — the HPC harness that runs these training jobs.
- [`chehab-llm/sft-grpo/README.md`](../chehab-llm/sft-grpo/README.md) — the
  project's own README.
