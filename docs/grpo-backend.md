# GRPO Backend

Code-level documentation for the **GRPO backend**
([grpo-backend/](../grpo-backend)): a small FastAPI service that puts the
GRPO-trained FHE-rewriter *policy* behind an HTTP API so the web app — and any
other client — can ask it to optimize a VecLang expression. It is the *serving*
counterpart to the [SFT-GRPO training pipeline](sft-grpo.md): training produces a
checkpoint, this service loads that checkpoint into VRAM, keeps it resident, and
answers two kinds of request — a single rewrite-rule **prediction** and the full
multi-iteration **optimization loop**.

The defining design choice is that the backend does **not** reimplement any
inference logic. It imports the training repo's own inference module
([`training/grpo/test_grpo_opt_loop.py`](../chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py))
and reuses its prompt builders, tokenizer setup, 4-bit loading, action parsing,
the rewrite environment, and the cost model. The service layer adds only three
things on top: a process-long model handle (so weights are loaded once, not per
request), HTTP/SSE plumbing, and a GPU **keepalive** loop that stops the SLURM
idle-killer from terminating the job between requests. Inference parity with
training is therefore structural, not best-effort — the same code that scored a
rollout during GRPO scores a production request.

## Contents

1. [What it does, in one paragraph](#1-what-it-does-in-one-paragraph)
2. [Core concepts](#2-core-concepts)
3. [Architecture at a glance](#3-architecture-at-a-glance)
4. [Package layout](#package-layout)
5. [The API routes and schemas](#4-the-api-routes-and-schemas)
6. [The inference engine](#5-the-inference-engine)
7. [Configuration and environment variables](#6-configuration-and-environment-variables)
8. [The GPU keepalive loop](#7-the-gpu-keepalive-loop)
9. [Dependencies and FastAPI plumbing](#8-dependencies-and-fastapi-plumbing)
10. [How to run it](#9-how-to-run-it)
11. [Design invariants](#design-invariants)

## 1. What it does, in one paragraph

The GRPO backend serves the policy produced by [SFT-GRPO](sft-grpo.md): a
Qwen2.5-7B model fine-tuned and then GRPO-reinforced to propose one
rewrite-rule application at a time over an ID-annotated VecLang expression. A
single `GRPOEngine` holds up to **three** checkpoints resident in VRAM at once —
`cot` (chain-of-thought v1), `cot_v2` (a second-generation CoT checkpoint), and
`no_cot` (terminal-answer only) — each loaded into its own slot and selectable
per request via a `variant` field. Two endpoints answer the optimization
question at two granularities: `POST /v1/predict` runs **one** step (build the
prompt, generate, parse the action, optionally apply it and report the cost
delta), and `POST /v1/optimize` runs the **closed loop** — exactly the loop in
[`test_grpo_opt_loop.py`](../chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py)
— driving an expression through repeated rewrites until convergence, a no-op, an
invalid action, or `max_iters`. Both have SSE streaming variants. Because the
service imports the training inference code instead of copying it, the prompt
format, tokenizer config, and 4-bit quantization are guaranteed to match what
the checkpoint was trained against; the variant the caller picks *forces* the
prompt format (a `no_cot` request can never receive a CoT prompt). The whole
process is meant to run as a long-lived SLURM job on the Jubail HPC cluster,
where a small heartbeat matmul keeps the GPU above the idle-kill threshold
between web requests.

## 2. Core concepts

### 2.1 The policy it serves

The served model is the artifact of the [SFT-GRPO pipeline](sft-grpo.md): a
small LM (`unsloth/Qwen2.5-7B-Instruct`, 4-bit QLoRA) whose every output decodes
to a **`RewriteAction`** — the *action triple* `(rule, target_id, direction)`
drawn from the CHEHAB compiler's rewrite-rule grammar. As described in the
[training doc](sft-grpo.md#12-the-soundness-argument), each rule is a proven
equational identity, so any action the policy emits transforms the expression
into a provably equivalent one. **There is no equivalence verifier in this
service** — soundness is structural, inherited directly from the training-time
action space. The backend's only job is to run the policy and apply its actions;
correctness is not something the service has to defend.

### 2.2 The three variants

The training pipeline produced several checkpoints across its
[2×2 variant matrix](sft-grpo.md#8-the-22-variant-matrix) (reasoning channel ×
reward shape). This backend exposes three of them simultaneously, mapped to
three engine slots
([`Variant = Literal["cot", "no_cot", "cot_v2"]`](../grpo-backend/grpo_backend/schemas.py#L19)):

| Variant | Reasoning channel | Maps to training cell |
| --- | --- | --- |
| `cot` | `<think>…</think>` + action | cot-v1 |
| `cot_v2` | `<think>…</think>` + action | cot-v2 (structural reward) |
| `no_cot` | action only | nocot-v1 |

`cot` and `cot_v2` are both CoT-trained, so both use the chain-of-thought prompt
format; `no_cot` uses the terminal-answer format
([`_variant_include_cot`](../grpo-backend/grpo_backend/engine.py#L298)). The
training matrix's collapsed cell (`nocot-v2`) is simply not served. Each variant
can be independently **enabled/disabled** and **loaded/unloaded**; a disabled
variant is invisible to `/readiness`, `/v1/models`, and returns 503 on a
targeted predict/optimize.

### 2.3 The inference engine

A single process-long [`GRPOEngine`](../grpo-backend/grpo_backend/engine.py#L319)
holds the loaded models. It is the only stateful component: it owns the
`dict[Variant, _LoadedModel]` slot map, a single **GPU RLock** that serializes
all `generate()` calls (and the heartbeat matmul) across variants on one physical
device, and a per-variant **lifecycle lock** so loading one variant does not
block reads of another. Loading, swapping, predicting, and the optimize loop are
all methods on this one object, reached from routes through a FastAPI dependency.

### 2.4 The optimization request it answers

Two grains of the same question — "how do I make this VecLang expression cheaper
under the FHE cost model?":

- **Predict (single step)** — given an expression, return the policy's next
  proposed action (and, with `apply_action: true`, the resulting expression plus
  the before/after cost).
- **Optimize (multi-iteration)** — run the closed loop: build the prompt with
  the currently applicable actions, generate, parse, apply, recompute cost,
  repeat. This mirrors
  [`test_grpo_opt_loop.py`](../chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py)
  step-for-step, including the stopping conditions (`stop_on_invalid`,
  `stop_on_noop`, `max_iters`).

The cost scalar is the same `compute_cost(root, CostWeights())` used in training
(see [Cost model](sft-grpo.md#6-cost-model-and-structural-metrics)), imported
from `training.grpo.environment`.

### 2.5 Relation to the rest of the system

```text
SFT-GRPO training  ──►  checkpoint (final_model/)  ──►  GRPO backend (this)  ──►  web app
   sft-grpo.md            on /scratch                     grpo-backend/             web-app.md
```

The [training pipeline](sft-grpo.md) writes a `final_model/` checkpoint to
`chehab-llm/sft-grpo/training/grpo/{artifacts,outputs}/...`; this backend's
config points `GRPO_MODEL_DIR_COT` / `GRPO_MODEL_DIR_COT_V2` /
`GRPO_MODEL_DIR_NO_COT` at those checkpoints. On the consuming side, the
[web app](../docs/web-app.md) registers a proxy at `/api/grpo/*` that forwards
to this service; the `/solutions/2-grpo` page renders a variant toggle, a
live-streaming rule-step trace, and a readiness badge driven by `/readiness`.

## 3. Architecture at a glance

```text
   Web app  (web/, see web-app.md)               other clients (curl, scripts)
     /api/grpo/*  proxy  ──────────────┐           ────────────────┐
                                       v                            v
   ┌───────────────────────────────────────────────────────────────────────┐
   │  FastAPI app  (main.py :: create_app / lifespan)                        │
   │    CORS · optional bearer auth (deps.require_auth) · /metrics           │
   │                                                                         │
   │   routes/health.py     GET  /health         GET  /readiness            │
   │   routes/models.py     GET  /v1/models      POST /v1/models/load       │
   │   routes/predict.py    POST /v1/predict     POST /v1/predict/stream    │
   │   routes/optimize.py   POST /v1/optimize    POST /v1/optimize/stream   │
   └───────────────────────────────────────────────────────────────────────┘
                 │  run_in_executor (1 worker per endpoint)
                 v
   ┌───────────────────────────────────────────────────────────────────────┐
   │  GRPOEngine  (engine.py)                                                │
   │    slots: { cot, cot_v2, no_cot } → _LoadedModel(model, tokenizer)      │
   │    one GPU RLock (serializes generate + heartbeat)                      │
   │    per-variant lifecycle lock (load / unload)                          │
   │    predict() · optimize() · load() · unload() · heartbeat_matmul()      │
   └───────────────────────────────────────────────────────────────────────┘
                 │  imports, does NOT reimplement
                 v
   ┌───────────────────────────────────────────────────────────────────────┐
   │  training.grpo.*  (chehab-llm/sft-grpo, on sys.path via _sys_path.py)   │
   │    test_grpo_opt_loop  _build_prompt / _load_model_and_tokenizer /      │
   │                        _extract_json / _parse_action / _action_from_... │
   │    environment         GRPOEnvironment · compute_cost · CostWeights     │
   │    expr_utils          parse_state · list_applicable_actions_for_state  │
   │    prompts             SYSTEM_PROMPT · *_USER_PROMPT_TEMPLATE           │
   └───────────────────────────────────────────────────────────────────────┘
                 │  HF transformers + PEFT + bitsandbytes (4-bit) on the GPU
                 v
            ┌──────────────────────────────────────────────────────┐
            │  model backend: AutoModelForCausalLM.generate()       │
            │  (merged checkpoint, or PEFT adapter over a base)     │
            └──────────────────────────────────────────────────────┘

   keepalive.py  (daemon threads, started in lifespan):
     _HeartbeatThread   ── every 20s ──►  engine.heartbeat_matmul(1024)  (under GPU lock)
     _NvidiaSmiLogThread── every 30s ──►  nvidia-smi → KeepaliveState → /readiness
```

> Note on the **model backend**: inference is plain Hugging Face
> `transformers` (`AutoModelForCausalLM.generate`), **not** a vLLM server.
> Unsloth is imported first to patch the loader and, when available, is applied
> via `FastLanguageModel.for_inference`; the start script sets
> `UNSLOTH_VLLM_STANDBY=1` but the request path itself uses `model.generate`.
> This differs from GRPO *training*, which co-located a vLLM rollout server.

## Package layout

The Python package is [`grpo_backend/`](../grpo-backend/grpo_backend) under
[`grpo-backend/`](../grpo-backend).

| Module | Key type | Responsibility |
| --- | --- | --- |
| [`main.py`](../grpo-backend/grpo_backend/main.py) | `create_app` / `lifespan` | FastAPI app factory; imports unsloth first; loads `.env`; on startup builds the engine, preloads configured variants, starts keepalive; mounts routers; adds CORS, `/metrics`, a JSON catch-all error handler. |
| [`engine.py`](../grpo-backend/grpo_backend/engine.py) | `GRPOEngine` | The inference engine: per-variant model slots, GPU + lifecycle locks, `load`/`unload`, `predict`, `optimize`, `heartbeat_matmul`, and the transformers-5.x-compatible loader. |
| [`schemas.py`](../grpo-backend/grpo_backend/schemas.py) | Pydantic models | Request/response models: `PredictRequest/Response`, `OptimizeRequest/Response`, `OptimizeStep`, `ModelInfo`, `LoadRequest`, `HealthResponse`, `ReadinessResponse`, `GenerationParams`, `PromptParams`, `ParsedAction`. |
| [`config.py`](../grpo-backend/grpo_backend/config.py) | `Settings` | `pydantic-settings` config (`GRPO_` prefix); variant gating + path resolution helpers; cached `get_settings()`; `cors_origin_list`. |
| [`deps.py`](../grpo-backend/grpo_backend/deps.py) | dependency fns | Module-level engine + keepalive singletons set by `lifespan`; `get_engine`, `get_keepalive_state`, `require_auth` (optional bearer token). |
| [`keepalive.py`](../grpo-backend/grpo_backend/keepalive.py) | `KeepaliveState`, threads | GPU heartbeat matmul thread + `nvidia-smi` logger thread; `start_keepalive` / `stop_keepalive`. |
| [`_sys_path.py`](../grpo-backend/grpo_backend/_sys_path.py) | `REPO_ROOT` consts | Resolves the repo root (`CHEHAB_ROOT` or walk-up) and inserts `chehab-llm/sft-grpo` onto `sys.path` so `from training.grpo import …` resolves. Side-effecting; imported once at the top of the engine. |
| [`__init__.py`](../grpo-backend/grpo_backend/__init__.py) | `__version__` | Package version (`0.1.0`) and the module docstring explaining the reuse contract. |
| [`routes/health.py`](../grpo-backend/grpo_backend/routes/health.py) | `router` | `GET /health`, `GET /readiness`. |
| [`routes/models.py`](../grpo-backend/grpo_backend/routes/models.py) | `router` | `GET /v1/models`, `POST /v1/models/load`. |
| [`routes/predict.py`](../grpo-backend/grpo_backend/routes/predict.py) | `router` | `POST /v1/predict`, `POST /v1/predict/stream` (SSE). |
| [`routes/optimize.py`](../grpo-backend/grpo_backend/routes/optimize.py) | `router` | `POST /v1/optimize`, `POST /v1/optimize/stream` (SSE). |
| [`scripts/start_server.sh`](../grpo-backend/scripts/start_server.sh) | shell | Activates `unsloth_env`, sets `PYTHONPATH`, launches uvicorn. |
| [`scripts/grpo_backend_server.sbatch`](../grpo-backend/scripts/grpo_backend_server.sbatch) | SLURM | Long-lived A100 job; writes `.server_info`; traps signals for graceful shutdown. |
| [`pyproject.toml`](../grpo-backend/pyproject.toml) / [`requirements.txt`](../grpo-backend/requirements.txt) | metadata | Serving-layer deps only; the GPU stack is supplied by `unsloth_env` and deliberately *not* re-pinned. |
| [`.env.example`](../grpo-backend/.env.example) | env template | The full `GRPO_*` env-var reference. |
| [`README.md`](../grpo-backend/README.md) | docs | User-facing operational guide. |

## 4. The API routes and schemas

Routers are mounted in [`create_app`](../grpo-backend/grpo_backend/main.py#L117):
`health` at the **root** (so liveness probes survive a prefix change) and
`models` / `predict` / `optimize` under the configured `api_prefix` (default
`/v1`). The `models`, `predict`, and `optimize` routers all carry
`dependencies=[Depends(require_auth)]`, so they honor the optional bearer token;
`health` does not.

### 4.1 Health and readiness ([health.py](../grpo-backend/grpo_backend/routes/health.py))

| Route | Returns |
| --- | --- |
| `GET /health` | `HealthResponse` — `{status:"ok", version, cuda_available, cuda_device_count, repo_root}`. Pure liveness; never inspects the engine. |
| `GET /readiness` | `ReadinessResponse` — readiness + per-variant load state + keepalive observability. |

`readiness` ([health.py:35](../grpo-backend/grpo_backend/routes/health.py#L35))
reports **only enabled variants** (so the UI picker never offers something the
server will refuse). `ready` is true if *any* enabled variant is loaded. It also
surfaces the last keepalive reading — `gpu_utilization_percent`, `gpu_memory_mib`,
`last_heartbeat_unix` — read straight off the shared `KeepaliveState`.

### 4.2 Models ([models.py](../grpo-backend/grpo_backend/routes/models.py))

| Route | Body | Returns |
| --- | --- | --- |
| `GET /v1/models` | — | `list[ModelInfo]` — one entry per *loaded and enabled* variant (0–3 entries). |
| `POST /v1/models/load` | `LoadRequest` | `ModelInfo` — loads or swaps a slot. |

`load_model` maps engine exceptions to HTTP: `FileNotFoundError → 404`,
`ValueError → 400` (e.g. disabled variant, or the `"xx"` placeholder path).
`LoadRequest` lets a caller override `model_dir` (or pass `"auto"`), `base_model`,
`tokenizer_path`, `load_in_4bit`, `torch_dtype`, `device_map`, and `force` (force
a reload even if the same path is already loaded).

`ModelInfo` records what was actually loaded:
`{variant, model_dir, base_model, tokenizer_path, is_adapter, load_in_4bit,
torch_dtype, device_map, device, dtype, loaded, load_seconds,
chat_template_source}`. `chat_template_source` is `"tokenizer"` if the saved
tokenizer carried a chat template, else `"fallback_qwen"` (see
[§5.4](#54-the-transformers-5x-compatible-loader)).

### 4.3 Predict ([predict.py](../grpo-backend/grpo_backend/routes/predict.py))

`POST /v1/predict` takes a `PredictRequest` and returns a `PredictResponse`. The
route resolves the variant (`engine.resolve_variant`), then runs the
**blocking** `engine.predict` in a dedicated single-worker `ThreadPoolExecutor`
via `run_in_executor` so the event loop is not blocked; the engine's GPU lock
handles cross-endpoint serialization. `ValueError → 400`, `RuntimeError → 503`
(variant not loaded / disabled).

`PredictRequest`:

```python
class PredictRequest(BaseModel):
    expression: str                       # input s-expression; IDs auto-assigned if absent
    variant: Optional[Variant] = None     # omit → server default
    generation: Optional[GenerationParams] = None
    prompt: Optional[PromptParams] = None
    apply_action: bool = False            # apply the parsed action once + report cost delta
```

`PredictResponse` carries `variant`, the normalized `expression`, the resolved
`prompt_action_mode` and `prompt_include_cot`, the `raw_output`, the
`parsed_action` (a `ParsedAction{rule, target_id, direction}`) and/or
`parsed_action_index`, timing (`generate_seconds`, `tokens_generated`), and —
when `apply_action` is set — `applied`, `new_expression`, `cost_before`,
`cost_after`.

`POST /v1/predict/stream` runs the same call but returns an
`text/event-stream` emitting `start → result → done` (with `error` on failure).

### 4.4 Optimize ([optimize.py](../grpo-backend/grpo_backend/routes/optimize.py))

`POST /v1/optimize` takes an `OptimizeRequest` and returns an `OptimizeResponse`;
the streaming variant `POST /v1/optimize/stream` emits
`start → step × N → result → done`. Same executor/lock/error-mapping pattern as
predict.

`OptimizeRequest` adds `max_iters` (1–200), `include_prompts`, and
`include_raw_output` (the latter two attach the per-step prompt / raw model
output to each `OptimizeStep`, off by default to keep responses small).

`OptimizeResponse` reports `initial_expression`, `final_expression`,
`initial_cost`, `final_cost`, `cost_delta`, `steps_taken`, a `stopped_reason`
string, the `total_seconds`, and a list of `OptimizeStep`. Each `OptimizeStep`
records `step`, the action `(rule, target_id, direction)`, `expr_before` /
`expr_after`, `cost_before` / `cost_after`, `parsed_action_index`,
`generate_seconds`, and optionally `prompt` / `raw_output`.

The `stopped_reason` vocabulary (set in
[`engine.optimize`](../grpo-backend/grpo_backend/engine.py#L739)) is the precise
termination signal: `max_iters`, `done` (environment reported `done`),
`apply_failed` (action did not apply — `stop_on_invalid`/`stop_on_noop`),
`no_actions`, `no_state`, `invalid_index`, `no_json`, `bad_payload`,
`generation_error`.

### 4.5 Shared knob models ([schemas.py](../grpo-backend/grpo_backend/schemas.py))

`GenerationParams` — `max_new_tokens` (1–8192), `temperature` (0–2), `top_p`
(0–1); all optional, falling back to `Settings`.

`PromptParams` — prompt-assembly overrides, all optional and defaulting to
`Settings`: `prompt_action_mode` (`indexed`/`json`/`auto`), `prompt_include_cot`
(`yes`/`no`/`auto`, **advisory** — overridden to match the variant),
`max_actions`, `actions_seed`, `shuffle_actions`,
`no_unconditional_identity_rules`, `include_target_preview`,
`target_preview_depth`, `target_preview_max_nodes`, `omit_expression`. These map
directly onto the indexed-mode prompt construction described in the
[training data-prep section](sft-grpo.md#54-data-preparation).

## 5. The inference engine

[`GRPOEngine`](../grpo-backend/grpo_backend/engine.py#L319) is the heart of the
service. It is constructed once in `lifespan` and shared via `deps.set_engine`.

### 5.1 Slots, locks, and variant resolution

The engine holds `_loaded: dict[Variant, _LoadedModel]`, where
`_LoadedModel = (model, tokenizer, info)`. Concurrency uses two lock kinds:

- **One GPU `RLock`** (`_gpu_lock`) across *all* variants and the heartbeat.
  `generate()` is not re-entrant on a shared GPU even across distinct model
  instances. It is an `RLock` specifically so `optimize()` can call into
  generation repeatedly without self-deadlock.
- **Per-variant lifecycle locks** so loading/unloading one variant does not
  block reads of another (the actual weight swap still takes the GPU lock).

`resolve_variant` ([engine.py:378](../grpo-backend/grpo_backend/engine.py#L378))
honors an explicit request `variant` (even if not loaded — the 503 comes later in
`_require_loaded`); otherwise `default_variant()` picks the configured default if
enabled+loaded, else any enabled+loaded variant, else the configured default
(yielding a 503). `_require_loaded`
([engine.py:519](../grpo-backend/grpo_backend/engine.py#L519)) raises a
`RuntimeError` with a remediation message for an unknown / disabled / not-loaded
variant — these surface as HTTP 503/400 at the route.

### 5.2 predict() — one step

[`predict`](../grpo-backend/grpo_backend/engine.py#L606) is the single-step path:

1. Resolve `action_mode` from request → settings; **force** `include_cot` to the
   variant's format (`_variant_include_cot`), logging a warning if the request's
   advisory `prompt_include_cot` disagrees.
2. Pick the system + user prompt templates (`_select_prompts`) — indexed vs
   non-indexed, CoT vs no-CoT.
3. Normalize the expression by round-tripping through `parse_state` /
   `expression_from_root` (so IDs are assigned/canonicalized), then `parse_state`
   again for the working state; an unparseable expression raises `ValueError`.
4. **Indexed mode**: enumerate applicable actions via
   `list_applicable_actions_for_state_limited` (with a *stable* seed derived from
   an MD5 of the expression XOR `actions_seed`, so the candidate ordering is
   deterministic per expression), build the actions block (optionally with target
   previews), and optionally omit the literal expression from the prompt.
   **JSON mode**: enumerate the full action list and format the block directly.
5. Build the prompt with `_loop._build_prompt`, generate once
   (`_generate_once`), then parse: indexed → `_extract_action_index` +
   `_action_from_index`; JSON → `_extract_json` + `_parse_action`.
6. If `apply_action`, spin up a one-step `GRPOEnvironment`, `reset` it, apply the
   action, and fill `applied` / `new_expression` / `cost_before` / `cost_after`.

### 5.3 optimize() — the closed loop

[`optimize`](../grpo-backend/grpo_backend/engine.py#L739) is a faithful port of
the training-time loop. It builds a `GRPOEnvironment(cost_weights=CostWeights(),
max_steps=max_iters, stop_on_invalid=True, stop_on_noop=True)`, `reset`s it to
the normalized input, records the initial cost, and then loops up to `max_iters`
times: rebuild the actions block for the *current* state, build the prompt,
generate, parse the action (breaking with the appropriate `stopped_reason` on any
parse failure), `env.step(action)`, and break with `apply_failed` if the action
did not apply. Each successful step appends an `OptimizeStep` and advances
`current_expr` / `current_cost_before`; `sr.done` breaks with `done`. A
generation exception is caught, the CUDA cache is cleared, and the loop stops with
`generation_error`. Because it reuses the exact same environment, cost model, and
prompt builders as training, the trajectory it produces is the production
analogue of `test_grpo_opt_loop.py`.

### 5.4 The transformers 5.x-compatible loader

[`_load_model_and_tokenizer_compat`](../grpo-backend/grpo_backend/engine.py#L179)
is a deliberate byte-for-byte copy of the training helper
`test_grpo_opt_loop._load_model_and_tokenizer`, with **one** surgical change. The
training helper passes `load_in_4bit=True` as a top-level kwarg to
`from_pretrained`; transformers 5.3 removed the shim that translated that into a
`BitsAndBytesConfig`, so the bare kwarg now raises
`TypeError: …got an unexpected keyword argument 'load_in_4bit'`. The compat
loader constructs the `BitsAndBytesConfig(load_in_4bit=True,
bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
bnb_4bit_compute_dtype=float16)` explicitly — mirroring the quantization training
used. Everything else (adapter discovery via `_loop._is_adapter_dir`, base-model
resolution from `adapter_config.json`, left padding/truncation, `pad_token`
fallback, the Qwen ChatML chat-template fallback, PEFT wrapping, `eval()`) is
copied verbatim to guarantee inference parity. The loader handles both a **merged
checkpoint** (`AutoModelForCausalLM.from_pretrained(model_dir)`) and a **PEFT
adapter** (`PeftModel.from_pretrained(base, model_dir)`).

> Critical import order: both [`main.py`](../grpo-backend/grpo_backend/main.py#L24)
> and [`engine.py`](../grpo-backend/grpo_backend/engine.py#L37) import `unsloth`
> **before** any transformers/peft import, in a `try/except` that is safe on a
> GPU-less dev machine. Unsloth patches transformers at import time, and the
> patch only applies if unsloth is imported first.

### 5.5 load / unload / heartbeat

[`load`](../grpo-backend/grpo_backend/engine.py#L392) resolves the target dir
(`_resolve_model_dir` — supports an explicit path, `"auto"` which scans for the
latest `final_model/` via `_loop._find_latest_model_dir`, or the `"xx"`
placeholder which raises a clear "edit the SLURM config" error), short-circuits
if the same path is already loaded (unless `force`), and performs the entire
unload-then-load **under the global GPU lock** so a swap never races a concurrent
`generate()` on another variant. When available it applies
`FastLanguageModel.for_inference(model)` (non-fatal if it fails).
[`unload`](../grpo-backend/grpo_backend/engine.py#L507) drops the slot and frees
the cache. [`heartbeat_matmul`](../grpo-backend/grpo_backend/engine.py#L539) does
a tiny fp16 matmul on a loaded model's device, under the GPU lock, with an
`.item()` sync so `nvidia-smi` registers utilization.

## 6. Configuration and environment variables

All configuration is `pydantic-settings`
([`Settings`](../grpo-backend/grpo_backend/config.py#L32)) with env prefix
`GRPO_`, read from the process environment and an optional `.env` file (loaded
early in `main.py`). `get_settings()` caches a singleton; the full reference is
[`.env.example`](../grpo-backend/.env.example). Key groups:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GRPO_HOST` / `GRPO_PORT` | `0.0.0.0` / `8100` | Bind address. |
| `GRPO_API_PREFIX` | `/v1` | Prefix for models/predict/optimize routes. |
| `GRPO_CORS_ORIGINS` | `localhost:3000,127.0.0.1:3000` | Comma-list of allowed CORS origins. |
| `GRPO_API_TOKEN` | unset | If set, requires `Authorization: Bearer <token>` on guarded routes. |
| `GRPO_ENABLE_COT` / `GRPO_ENABLE_NO_COT` / `GRPO_ENABLE_COT_V2` | all `true` | Per-variant on/off. A disabled variant is hidden everywhere and 503s on targeted requests. |
| `GRPO_MODEL_DIR_COT` / `GRPO_MODEL_DIR_NO_COT` / `GRPO_MODEL_DIR_COT_V2` | unset | Checkpoint paths. `"xx"`/blank = skip preload, load later. |
| `GRPO_MODEL_DIR` | unset | **Legacy** single-model env; used as the CoT default if `GRPO_MODEL_DIR_COT` is empty. |
| `GRPO_DEFAULT_VARIANT` | `cot` | Variant used when a request omits `variant`. |
| `GRPO_BASE_MODEL` / `GRPO_TOKENIZER_PATH` | unset | Base model / tokenizer overrides (used for adapter checkpoints). |
| `GRPO_LOAD_IN_4BIT` | `true` | 4-bit QLoRA load. |
| `GRPO_TORCH_DTYPE` / `GRPO_DEVICE_MAP` | unset / `auto` | Compute dtype and device placement. |
| `GRPO_PRELOAD_ON_STARTUP` | `true` | Preload all configured variants in `lifespan`. |
| `GRPO_PROMPT_ACTION_MODE` | `indexed` | Default action mode (`indexed`/`json`/`auto`). |
| `GRPO_PROMPT_INCLUDE_COT` | `auto` | Advisory only — forced per request to match the variant. |
| `GRPO_MAX_ITERS` | `5` | Default optimize loop length. |
| `GRPO_MAX_NEW_TOKENS` / `GRPO_TEMPERATURE` / `GRPO_TOP_P` | `2048` / `0.2` / `0.9` | Generation defaults. |
| `GRPO_MAX_ACTIONS`, `GRPO_INCLUDE_TARGET_PREVIEW`, `GRPO_TARGET_PREVIEW_DEPTH`, `GRPO_TARGET_PREVIEW_MAX_NODES`, `GRPO_OMIT_EXPRESSION`, `GRPO_NO_UNCONDITIONAL_IDENTITY_RULES`, `GRPO_SHUFFLE_ACTIONS`, `GRPO_ACTIONS_SEED` | `0`/`false`/`2`/`64`/`false`/`false`/`false`/`0` | Indexed-mode prompt construction (mirrors the training data-prep knobs). |
| `GRPO_KEEPALIVE_ENABLED`, `GRPO_KEEPALIVE_INTERVAL_SECONDS`, `GRPO_KEEPALIVE_MATMUL_SIZE` | `true` / `20` / `1024` | Heartbeat thread. |
| `GRPO_NVIDIA_SMI_LOG_ENABLED`, `GRPO_NVIDIA_SMI_LOG_INTERVAL_SECONDS` | `true` / `30` | `nvidia-smi` logger thread. |
| `GRPO_LOG_LEVEL` | `INFO` | Log level. |
| `GRPO_REPO_ROOT` / `CHEHAB_ROOT` | auto-discovered | Repo root (drives the `sys.path` insertion in `_sys_path.py`). |

Variant gating is enforced by three `Settings` helpers:
`enabled_variants()` (toggle-on variants), `configured_variants()` (enabled
**and** with a non-placeholder path — these are what the startup preloader
loads), and `is_enabled(variant)`. A `model_validator` canonicalizes the legacy
`GRPO_MODEL_DIR` and turns `"xx"`/blank placeholders into `None`.

## 7. The GPU keepalive loop

The keepalive ([`keepalive.py`](../grpo-backend/grpo_backend/keepalive.py))
exists because Jubail's `nvidia` partition terminates jobs whose GPU utilization
sits at 0% for too long, and a FastAPI inference server is idle nearly all the
time between requests. VRAM residency alone is not enough — the killer watches
*utilization*. Two independent daemon threads, started in `lifespan` via
`start_keepalive` and stopped via `stop_keepalive`:

1. **`_HeartbeatThread`** — every `keepalive_interval_seconds` (default 20s)
   calls `engine.heartbeat_matmul(keepalive_matmul_size)`, a ~1024×1024 fp16
   matmul on the model's device (~2 ms on an A100). It runs **under the engine's
   GPU lock**, so it never collides with a user `generate()` — including during a
   model swap. On each tick it updates `last_heartbeat_unix`; failures are caught
   and stored in `last_heartbeat_error`.

2. **`_NvidiaSmiLogThread`** — every `nvidia_smi_log_interval_seconds`
   (default 30s) shells out to
   `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits`,
   parses per-GPU rows, stores the **max** utilization and **summed** memory into
   the shared `KeepaliveState`, and logs them. This is purely observational — it
   proves the heartbeat is working and is the source of the
   `gpu_utilization_percent` / `gpu_memory_mib` fields in `/readiness`. If
   `nvidia-smi` is absent from `PATH` the logger disables itself.

The shared [`KeepaliveState`](../grpo-backend/grpo_backend/keepalive.py#L42)
dataclass (running flags, last heartbeat time + error, last GPU util/mem) is set
into `deps` so `/readiness` can read it. Both threads honor a shared stop
`Event`; `stop_keepalive` sets it and joins with a timeout.

## 8. Dependencies and FastAPI plumbing

[`deps.py`](../grpo-backend/grpo_backend/deps.py) holds the two module-level
singletons — the engine and the keepalive state — populated by `lifespan` via
`set_engine` / `set_keepalive_state`, and exposed through FastAPI dependencies
(`get_engine`, `get_keepalive_state`) so routes never import the singletons
directly (easing mock-based testing). `get_engine` raises a 503 if the engine is
not yet initialized.

`require_auth` is an **optional** bearer-token gate: a no-op when `GRPO_API_TOKEN`
is unset, otherwise it requires `Authorization: Bearer <token>` and 401s
otherwise. It is wired as a router-level dependency on `models`, `predict`, and
`optimize` (but not `health`).

[`main.create_app`](../grpo-backend/grpo_backend/main.py#L117) also adds the
`CORSMiddleware` (origins from `cors_origin_list`), tries to mount a Prometheus
`/metrics` endpoint (best-effort; skipped if the instrumentator is absent), and
installs a catch-all exception handler so clients always get JSON
(`{"error":"internal","detail":...}`, HTTP 500) rather than an HTML error page.

The `lifespan` async context manager
([main.py:58](../grpo-backend/grpo_backend/main.py#L58)) is the startup/shutdown
spine: configure logging, build the engine, preload `configured_variants()` (each
in a `try/except` so one bad checkpoint does not abort startup — it just logs
"POST /v1/models/load to retry"), start keepalive, then on shutdown stop
keepalive cleanly (VRAM frees when the process exits).

## 9. How to run it

### 9.1 Local / dev

```bash
cd grpo-backend
cp .env.example .env          # set GRPO_MODEL_DIR_COT etc. (or "xx" to load later)
uvicorn grpo_backend.main:app --host 0.0.0.0 --port 8100
# or:  python -m grpo_backend.main   (honors GRPO_DEV_RELOAD for autoreload)
```

Interactive OpenAPI docs are at `http://<host>:<port>/docs`. On a GPU-less dev
machine the unsloth/torch imports fail soft, the engine starts with no loaded
variants, and predict/optimize return 503 until a model is loaded — useful for
exercising the HTTP surface without a GPU.

### 9.2 On Jubail (SLURM)

The package ships its own SLURM files
([`scripts/grpo_backend_server.sbatch`](../grpo-backend/scripts/grpo_backend_server.sbatch),
[`scripts/start_server.sh`](../grpo-backend/scripts/start_server.sh)), but the
**canonical** job that follows the [slurm_jobs](slurm-jobs.md) architecture lives
under `slurm_jobs/` (`jobs/grpo_backend_server.sbatch`,
`configs/grpo_backend_server.conf` — where the model paths are set —, and
`scripts/job_specific/grpo_backend_server.sh`). The job:

```bash
cd /scratch/$USER/chehab/slurm_jobs
vi configs/grpo_backend_server.conf       # set GRPO_MODEL_DIR_COT / _NO_COT / _COT_V2
sbatch jobs/grpo_backend_server.sbatch
squeue -u $USER -n grpo_backend_server    # wait for STATE=R
cat ../grpo-backend/.server_info          # → node=cnXXX port=8100
curl -s http://cnXXX:8100/readiness | jq
```

`start_server.sh` activates the pre-built `unsloth_env` (a uv-style venv on
`/scratch`), sets `PYTHONPATH` to `chehab-llm/sft-grpo`, exports
`UNSLOTH_VLLM_STANDBY=1`, and `exec`s uvicorn. The `.sbatch` allocates one A100
(`--gres=gpu:a100:1`, `--constraint=80g`) for up to 7 days, loads the cuda module,
writes `.server_info` (job id, node, port) for downstream discovery, and traps
signals to kill the server and remove `.server_info` on exit. The serving deps
are intentionally **not** re-pinned in `pyproject.toml`/`requirements.txt`; the
GPU stack (torch/transformers/peft/bitsandbytes/unsloth/accelerate) is supplied
by `unsloth_env` to avoid pulling incompatible CUDA wheels.

### 9.3 Web app discovery

The [web app](../docs/web-app.md) proxy at `/api/grpo/*` discovers this backend
in order: `CHEHAB_GRPO_URL` env → `grpo-backend/.server_info` (written by the
sbatch job) → `http://127.0.0.1:8100`. The `/solutions/2-grpo` page consumes
`/readiness` for its status badge and the SSE `/v1/optimize/stream` route for the
live rule-step trace.

## Design invariants

- **No duplicated inference logic.** Prompt building, tokenizer setup, 4-bit
  loading, action parsing, the rewrite environment, and the cost model are all
  imported from `training.grpo` (via `_sys_path.py`), never reimplemented. The
  one exception — the transformers-5.x loader — is a byte-for-byte copy with a
  single documented change, precisely to *preserve* parity.

- **Variant dictates prompt format, always.** `include_cot` is forced to the
  variant's format (`cot`/`cot_v2` → CoT, `no_cot` → no-CoT); a request's
  advisory `prompt_include_cot` can only trigger a warning, never a mismatch.
  Sending a CoT prompt to the no-CoT model would silently produce garbage, so it
  is made unrepresentable.

- **No equivalence verifier in the loop.** Soundness is inherited structurally
  from training: every action is a proven rewrite-rule identity, so applying it
  yields a provably equivalent expression. The service only proposes and applies;
  it never has to check correctness.

- **One GPU, one lock.** A single re-entrant GPU lock serializes every
  `generate()` and the heartbeat across all variants. `optimize()` re-enters it
  per step; model swaps take it for the whole unload-then-load.

- **A disabled variant is invisible.** It is absent from `/readiness`,
  `/v1/models`, and the model list; targeted predict/optimize requests get a 503
  with remediation text. The UI renders only what the server reports.

- **Startup is resilient.** A configured checkpoint that fails to preload logs an
  error and is left unloaded (recoverable via `POST /v1/models/load`); it does
  not abort the server. Both variants disabled is logged loudly but still starts.

- **The model backend is plain `transformers.generate`, not vLLM.** Unlike GRPO
  training (co-resident vLLM rollouts), serving uses `AutoModelForCausalLM`
  directly. Unsloth is imported first only to patch the loader and apply
  `for_inference`.

- **Keepalive must never starve inference.** The heartbeat runs under the same
  GPU lock as user generation, so it cannot collide with a request; it is sized
  to be negligible (~2 ms) yet enough to keep `nvidia-smi` above the idle-kill
  threshold.

## Related material

- [sft-grpo.md](sft-grpo.md) — the training pipeline that produces the
  checkpoint this service serves (the policy, the action space, the cost model,
  the variant matrix).
- [../docs/web-app.md](../docs/web-app.md) — the web app whose `/api/grpo/*`
  proxy and `/solutions/2-grpo` page consume this backend.
- [slurm-jobs.md](slurm-jobs.md) — the HPC harness that runs the long-lived
  serving job.
- [`grpo-backend/README.md`](../grpo-backend/README.md) — the service's own
  operational guide.
