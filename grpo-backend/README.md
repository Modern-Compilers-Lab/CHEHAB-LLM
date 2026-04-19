# grpo-backend

FastAPI serving layer for the GRPO-trained FHE expression-rewriter. Reuses
the **exact** inference stack as
[`test_grpo_opt_loop.py`](../chehab-llm/sft-grpo/training/grpo/test_grpo_opt_loop.py)
so prompt templates, tokenizer setup, and 4-bit quantization match training.

**Both CoT and no-CoT models are loaded simultaneously and exposed at the
same time.** Clients pick one per request via a `variant` field. Variant
choice deterministically selects the prompt format — a CoT request always
gets the CoT prompt template, never a mismatched one, regardless of what
the caller's `prompt_include_cot` says.

- **Inference code**: imported from `training.grpo.test_grpo_opt_loop` — no
  duplication.
- **Per-variant slots**: `engine._loaded: dict["cot"|"no_cot", LoadedModel]`.
- **GPU keepalive**: heartbeat matmul + `nvidia-smi` logger, both
  designed for Jubail SLURM's idle-killer.
- **Env**: runs inside the existing `unsloth_env` on Jubail. No new deps.

---

## Layout

```text
grpo-backend/
├── grpo_backend/
│   ├── main.py            # FastAPI app + lifespan (preloads both variants)
│   ├── engine.py          # GRPOEngine: per-variant load/predict/optimize
│   ├── keepalive.py       # heartbeat matmul + nvidia-smi logger
│   ├── config.py          # pydantic-settings (env-driven)
│   ├── schemas.py         # pydantic request/response models
│   ├── deps.py            # FastAPI deps (engine handle, auth)
│   ├── _sys_path.py       # adds chehab-llm/sft-grpo to sys.path
│   └── routes/
│       ├── health.py      # /health, /readiness
│       ├── models.py      # /v1/models, /v1/models/load
│       ├── predict.py     # /v1/predict (+ /stream)
│       └── optimize.py    # /v1/optimize (+ /stream)
├── scripts/
│   ├── start_server.sh              # local / ssh-tunnel launcher
│   └── grpo_backend_server.sbatch   # local SLURM launcher (see below)
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```

The "canonical" SLURM files that follow the `slurm_jobs/` architecture are:

- [slurm_jobs/jobs/grpo_backend_server.sbatch](../slurm_jobs/jobs/grpo_backend_server.sbatch)
- [slurm_jobs/configs/grpo_backend_server.conf](../slurm_jobs/configs/grpo_backend_server.conf) ← **set `GRPO_MODEL_DIR_COT` / `GRPO_MODEL_DIR_NO_COT` here**
- [slurm_jobs/scripts/job_specific/grpo_backend_server.sh](../slurm_jobs/scripts/job_specific/grpo_backend_server.sh)

## Enabling / disabling variants

Two independent toggles in the SLURM config:

```bash
GRPO_ENABLE_COT=true      # or false
GRPO_ENABLE_NO_COT=true   # or false
```

A disabled variant is **completely hidden**: absent from
`/readiness.variants`, absent from `/v1/models`, and any `predict` /
`optimize` request targeting it returns `503` with a clear message. The
Next.js picker only renders the variants the server reports, so turning
one off makes the UI show just the other option. Defaults: both enabled.

Typical configurations:

| Scenario               | `GRPO_ENABLE_COT` | `GRPO_ENABLE_NO_COT` | `GRPO_MODEL_DIR_*`                              |
| ---------------------- | ----------------- | -------------------- | ----------------------------------------------- |
| Serve both variants    | `true`            | `true`               | both set to real paths                          |
| Only no-CoT trained    | `false`           | `true`               | no-CoT path set; CoT ignored                    |
| Only CoT trained       | `true`            | `false`              | CoT path set; no-CoT ignored                    |
| Enabled but load later | `true`            | `true`               | `"xx"` for deferred; use `POST /v1/models/load` |

## Quick start on Jubail

```bash
# 1. Edit the config with your two checkpoint paths
vi slurm_jobs/configs/grpo_backend_server.conf
#   GRPO_ENABLE_COT="true"
#   GRPO_ENABLE_NO_COT="true"
#   GRPO_MODEL_DIR_COT="/scratch/$USER/chehab/chehab-llm/sft-grpo/training/grpo/artifacts_.../final_model"
#   GRPO_MODEL_DIR_NO_COT="/scratch/$USER/chehab/chehab-llm/sft-grpo/training/grpo/artifacts_nocod_.../final_model"

# 2. Submit
cd /scratch/$USER/chehab/slurm_jobs
sbatch jobs/grpo_backend_server.sbatch
squeue -u $USER -n grpo_backend_server     # wait until STATE=R

# 3. Smoke test (from login node)
cat ../grpo-backend/.server_info            # → node=cnXXX port=8100
curl -s http://cnXXX:8100/readiness | jq
# Expected:
# {
#   "ready": true,
#   "default_variant": "cot",
#   "variants": [
#     {"variant":"cot","loaded":true,"model_dir":"/scratch/.../final_model"},
#     {"variant":"no_cot","loaded":true,"model_dir":"/scratch/.../final_model"}
#   ],
#   "keepalive_running": true,
#   "gpu_utilization_percent": 0 or low,
#   ...
# }
```

## API surface

Interactive OpenAPI docs at `http://<host>:<port>/docs`.

### Variant routing

Every `/v1/predict` and `/v1/optimize` request supports:

```json
{
  "expression": "...",
  "variant": "cot"        // or "no_cot". Omit → use server default.
}
```

If the requested variant is not loaded, the server returns **HTTP 503** with
a message telling the caller how to fix it. `prompt_include_cot` in the
request is advisory — the engine forces it to match the variant.

### Predict (single step)

```bash
curl -X POST http://localhost:8100/v1/predict \
  -H 'content-type: application/json' \
  -d '{
        "expression": "(Vec <ID:0> (+ <ID:1> (c1 <ID:2>) (c2 <ID:3>)))",
        "variant": "cot",
        "apply_action": true
      }'
```

### Optimize (multi-iteration, matches `test_grpo_opt_loop.py`)

```bash
curl -X POST http://localhost:8100/v1/optimize \
  -H 'content-type: application/json' \
  -d '{
        "expression": "(Vec <ID:0> (+ <ID:1> (c1 <ID:2>) (c2 <ID:3>)))",
        "variant": "no_cot",
        "max_iters": 10
      }'
```

SSE variants (`/v1/predict/stream`, `/v1/optimize/stream`) emit
`start → step × N → result → done`.

### Models

```bash
curl http://localhost:8100/v1/models
# Returns up to 2 entries, one per loaded variant.

# Load / swap a specific slot:
curl -X POST http://localhost:8100/v1/models/load \
  -H 'content-type: application/json' \
  -d '{"variant":"no_cot","model_dir":"/scratch/.../final_model"}'
```

## GPU keepalive (why + how)

Jubail's `nvidia` partition terminates jobs whose GPU utilization stays at
0% for too long. A FastAPI inference server is idle ~99% of the time between
requests, so we need active util, not just VRAM residency.

Two independent threads, both configurable via env:

1. **Heartbeat matmul** — every `GRPO_KEEPALIVE_INTERVAL_SECONDS` (default
   20s) runs a 1024×1024 fp16 matmul on the model's device. ~2ms on A100.
   Synchronized with the engine's GPU lock so it never collides with user
   `generate()` calls, including during model swaps.

2. **`nvidia-smi` util logger** — every `GRPO_NVIDIA_SMI_LOG_INTERVAL_SECONDS`
   (default 30s) queries util + memory. Exposed via `/readiness`.

## Frontend integration

The existing [`web/server`](../web/server) registers a proxy at
[`/api/grpo/*`](../web/server/routes/grpo.py) that forwards to this backend.
Discovery order:

1. `CHEHAB_GRPO_URL` env (`http://cn047:8100`).
2. `grpo-backend/.server_info` (written by the sbatch job).
3. `http://127.0.0.1:8100` (local dev).

The Next.js UI at [`/solutions/2-grpo`](../web/app/solutions/2-grpo/page.tsx)
has a variant toggle, a live-streaming rule-step trace, and a readiness
badge driven by `/api/grpo/status`.

## Config reference

Full env-var list in [`.env.example`](.env.example). All start with `GRPO_`.
`config.py::Settings` is the source of truth.

## Containers / Singularity

Not containerized for v1 — the SLURM launcher reuses `unsloth_env`. Add
Singularity later if reproducibility becomes a pain point.
