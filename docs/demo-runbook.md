# CHEHAB Web Demo Runbook

Self-contained steps to bring up and present the CHEHAB web stack during the
defense. Everything except Solution 2 *live* runs offline from cached results,
so the demo is robust even with no HPC and no network to the cluster.

> TL;DR: start Docker Desktop, run `docker compose up -d` from `d:\chehab`,
> open http://localhost:3000. That is the whole demo. The GRPO HPC tunnel is
> optional (Solution 2 falls back to Theater/cached mode without it).

---

## 0. One-time pre-flight (check the night before)

- [ ] Docker Desktop installed and starts cleanly.
- [ ] Images already built (no rebuild needed):
      `docker images` shows `chehab-backend:latest` and `chehab-frontend:latest`.
- [ ] `web\.env` exists and contains `OPENROUTER_API_KEY` (powers Solution 1
      live chat and Solution 4 live evolve). Do not commit or show this file.
- [ ] Quick dry run: do Section 1 + 2 once, click through all pages, then
      `docker compose down`.

You do NOT need to open WSL for the Docker demo. Docker Desktop already uses
WSL2 internally. WSL is only relevant if you run the backend natively instead
of through Docker.

---

## 1. Start the website (the only required step)

1. Start **Docker Desktop**. Wait until the whale icon says "running".
2. Open **PowerShell** in the repo root:
   ```powershell
   cd d:\chehab
   docker compose up -d
   ```
3. Wait ~15 seconds, then verify all three containers are `Up`:
   ```powershell
   docker compose ps
   ```
   You want `chehab-backend-1`, `chehab-frontend-1`, `chehab-mcp-1` all Up.

### Verify it is serving

```powershell
curl http://localhost:8000/api/health      # -> {"status":"ok", ...}
curl http://localhost:8000/api/benchmarks  # -> JSON with real benchmark data
```
Then open the UI:

| Service          | URL                     |
|------------------|-------------------------|
| Frontend (demo)  | http://localhost:3000   |
| Backend API      | http://localhost:8000   |
| MCP server       | http://localhost:8765   |

If the home page loads with four solution cards, you are ready. Stop here for
a fully offline demo.

---

## 2. (Optional) Connect Solution 2 to the live GRPO backend on HPC

Skip this if the cluster is unavailable. Solution 2 runs in **Theater mode**
(cached replay) without it, which is enough to present the GRPO loop.

> TIMING — READ THIS. A cold start takes ~20-25 minutes (≈5 min to import
> torch/unsloth/vLLM, then ~15-18 min to load three 7B adapters from /scratch,
> plus a ~1 min warmup on the first predict). The server does NOT answer on
> port 8100 until all three models are loaded. So: **start this job at least 30
> minutes before you present, and never `scancel` it** once it is up. While the
> job stays running (it has a 7-day limit and a GPU keepalive) every request is
> fast (sub-second).

### 2a. On the HPC login node (Jubail)

The three real, stable checkpoint dirs (verified on disk; these match the
cached UI variants v1-cod-stable / v1-nocod / v2-cod-structural):

```
cot     -> /scratch/$USER/chehab/chehab-llm/sft-grpo/training/grpo/artifacts_constrained_cod_v1_stable/final_model
no_cot  -> /scratch/$USER/chehab/chehab-llm/sft-grpo/training/grpo/artifacts_constrained_nocod_v1_stable/final_model
cot_v2  -> /scratch/$USER/chehab/chehab-llm/sft-grpo/training/grpo/artifacts_constrained_cod_v2_structural/final_model
```
One-time setup: the example paths shipped in
`slurm_jobs/configs/grpo_backend_server.conf` are WRONG (`artifacts_constrained_cod/final_model`,
no `_v1_stable` suffix). Fix the three `GRPO_MODEL_DIR_*` lines to the paths
above once; after that the launcher auto-loads them on every submit. (This was
already fixed on ylm5958's scratch; only needed again on a fresh checkout.)

```bash
# submit the server job (must run from the slurm_jobs directory so jobs/... resolves):
cd /scratch/$USER/chehab/slurm_jobs
sbatch jobs/grpo_backend_server.sbatch
squeue -u $USER -n grpo_backend_server        # wait until ST = R

# the node is in .server_info once the job starts:
cat /scratch/$USER/chehab/grpo-backend/.server_info     # -> node=cnXXX url=http://cnXXX:8100

# WATCH it finish loading (the slow part). Wait for "Uvicorn running on
# http://0.0.0.0:8100" and three model-load lines:
tail -f /scratch/$USER/chehab/slurm_jobs/slurm-<jobid>.out

# CONFIRM it is serving (jq is NOT installed on the login node, use plain curl):
curl -s http://cnXXX:8100/readiness          # must show "ready":true, 3x "loaded":true
```

Do not start the tunnel until that `/readiness` returns `ready: true` from the
login node. `ST = R` alone does not mean the server is up; it is still importing
and loading models into VRAM (empty reply / "connection refused" until done).

Fallback - if a job is already running but loaded no models (e.g. started with
the standalone `grpo-backend/scripts/...sbatch`, which ignores the conf), load
them at runtime without restarting (faster: ~9s each). Use the NODE hostname,
not `localhost` (localhost:8100 only exists on the tunnelled Windows host):

```bash
for v in "cot:artifacts_constrained_cod_v1_stable" \
         "no_cot:artifacts_constrained_nocod_v1_stable" \
         "cot_v2:artifacts_constrained_cod_v2_structural"; do
  name=${v%%:*}; dir=${v##*:}
  curl -X POST http://cnXXX:8100/v1/models/load -H 'content-type: application/json' \
    -d "{\"variant\":\"$name\",\"model_dir\":\"/scratch/$USER/chehab/chehab-llm/sft-grpo/training/grpo/$dir/final_model\"}"
done
curl -s http://cnXXX:8100/readiness          # ready: true
```

### 2b. On your Windows machine (dedicated window, leave it open)

Open a **separate** PowerShell window only for the tunnel. Use `0.0.0.0` so the
Docker container can reach it via `host.docker.internal` (a `127.0.0.1`-only
forward will not be reachable from inside Docker). Substitute the real `cnXXX`:

```powershell
ssh -N -L 0.0.0.0:8100:cnXXX:8100 ylm5958@jubail.abudhabi.nyu.edu
```

This window must **hang with no prompt coming back**. That means the tunnel is
live. If you get a prompt back, it died; read the printed error and retry
(usually: server not up yet, or wrong node name).

### 2c. Verify the full chain, then warm it up (in another window)

```powershell
curl http://localhost:8100/readiness           # local end of tunnel -> "ready":true
curl http://localhost:8000/api/grpo/status      # -> "reachable":true, "ready":true

# WARMUP: fire one throwaway predict so the first-call compile (~1 min) is paid
# BEFORE the jury sees it. Subsequent predicts are sub-second.
curl -s -X POST http://localhost:8100/v1/predict -H "content-type: application/json" -d "{\"expression\":\"(Vec <ID:0> (+ <ID:1> (c1 <ID:2>) (c2 <ID:3>)))\",\"variant\":\"cot\",\"apply_action\":true}"
```
Now `/solutions/2-grpo` will offer **Live** mode in its header toggle.

> Note on the tunnel bind address: `0.0.0.0:8100:...` is the safe default, but
> on Docker Desktop for Windows a plain `ssh -N -L 8100:cnXXX:8100 ...`
> (127.0.0.1-only) also reaches the container via `host.docker.internal` - both
> were verified to work here.

---

## 3. What to show (suggested walkthrough)

Open http://localhost:3000 and present in this order:

1. **Home (`/`)** - hero plus four solution cards. One line each on what the
   four approaches are (FHE-Assistant, SFT-GRPO, FHE-Agentic, FHE-Evolve) and
   that all optimize VecLang for the CHEHAB FHE compiler.
2. **Solution 1 - FHE-Assistant (`/solutions/1-mcp`)** - live chat. Ask it to
   explain or optimize an expression. This is genuinely live (MCP in Docker +
   OpenRouter). Example: paste `(+ (* a b) (* a c))` and ask to optimize.
3. **Solution 2 - GRPO (`/solutions/2-grpo`)** - the rule-selection loop. Each
   step applies one proven rewrite rule.
   - **Default to Theater mode** for the walkthrough: instant, identical
     visuals, immune to preemption. Use the speed control to play a cached run.
   - **Live mode** (only if Section 2's tunnel is up): it is genuinely live -
     "Loading cached expression and submitting to GRPO" means the *input*
     expression is loaded from the benchmark (fixed data) and sent to the
     **live model** to optimize. The optimisation is real.
   - **Live is slow and variable** (4-bit inference). For a live proof pick
     **`no_cot`** (≈1-3 min) over **CoT** (≈3-12 min for dot_product_4, which
     is a single step). If a live run spins a long time it is generating, not
     stuck - either wait, or say "it's doing real inference on the GPU cluster"
     and flip to **Theater**. The backend now waits up to 1 hour, so live will
     finish rather than error; it just may be slow.
   - Recommended live demo: `no_cot`, a small benchmark, let one run finish.
     Do one throwaway run beforehand so the first-call warmup is already paid.
4. **Solution 3 - FHE-Agentic (`/solutions/3-agentic`)** - tool-trace replay
   with verification and metrics. Show the **Explorer** sub-page
   (`/solutions/3-agentic/explorer`) - searchable table of all benchmarks.
5. **Solution 4 - FHE-Evolve (`/solutions/4-evolve`)** - evolution tree,
   convergence chart, MAP-Elites grid, islands. Open the **Dashboard**
   (`/solutions/4-evolve/dashboard`).
6. **Compare (`/compare`)** - six-way side-by-side across all approaches plus
   the egraph and RL baselines.

Tip: Theater replays have a speed control (1x / 10x / 50x / 200x / infinity).
Use a high speed so a cached run finishes quickly on screen.

### FHE-Evolve terminal proof (optional, like the agentic run)

A full evolutionary run is an hour-plus, so the walkthrough uses Theater. To
*prove the pipeline is real* in a terminal, launch one live run and do not wait
for it - switch to the web app and replay the finished run. Run in **WSL** (the
evaluator needs the `chehabEnv` conda env; `.venv-wsl` does not have the
`fhe_evolve` package):

```bash
cd /mnt/d/chehab/chehab-llm/fhe-evolve-v2
source ~/.fhe_env && conda activate chehabEnv
bash scripts/ablation/run_ablation.sh \
  --configs c3 \
  --benchmarks dot_product_4 \
  --benchmarks-file /mnt/d/chehab/RL/fhe_rl/datasets/benchmarks_run_benchmarks_full.txt \
  --evaluator /mnt/d/chehab/chehab-llm/fhe-evolve-v2/evaluate_veclang.py
```

`--configs c3` is the basic method (bare evolve + reflection); use `c7` for the
full method. Results land in `results/ablation/c3/dot_product_4/`. `source
~/.fhe_env` supplies the OpenRouter key the LLM mutations need, and the script
exits early without it. The standalone `scripts/run_fhe_evolve_benchmarks.py` is
**not** used here - it targets the old frozen `fhe-evolve` v1 tree and fails with
`No module named fhe_evolve.cli`.

---

## 4. Shutdown

```powershell
docker compose down            # stop the website
```
Close the tunnel window with `Ctrl+C` (if you opened one).

---

## 5. Troubleshooting (fast)

| Symptom | Fix |
|---------|-----|
| Port 8000 or 3000 "already in use" | A stray process is bound. `docker compose down`, and if it persists kill any native uvicorn: in WSL `pkill -f 'uvicorn server.main'`. Then `docker compose up -d`. |
| Home page loads but data is empty | Backend not up. `docker compose ps`; `docker compose logs backend --tail 50`. |
| Solution 1 chat errors | OpenRouter key missing/expired in `web\.env`, or MCP container down. `docker compose logs mcp --tail 50`. |
| Solution 2 no Live option | GRPO tunnel not connected. Expected without HPC. Use **Theater**. Debug: `curl http://localhost:8000/api/grpo/status`. |
| Solution 2 Live spins a long time | It's generating, not stuck (slow 4-bit inference). CoT can take 3-12 min, no_cot 1-3 min. Wait, or hit **Stop** and use **Theater**. Confirm it's alive: `curl http://localhost:8000/api/grpo/status` should show `gpu_utilization_percent` > 0. |
| Solution 2 Live `proxy_error` | Backend gave up waiting (was a 10-min cap; now 1 hour, so this should not recur). If it does: hit Reset and rerun, or use Theater. |
| GRPO `reachable: false` | Tunnel down or server not loaded. Re-do Section 2; confirm `/readiness` from the login node first, then restart the `ssh -N -L 8100:cnXXX:8100 ...` window with the **current** node. |
| GRPO job `CANCELLED` in squeue | Preempted (condo QOS). Resubmit (`sbatch jobs/grpo_backend_server.sbatch`), wait the ~20-25 min cold load, re-tunnel to the **new** node. Meanwhile use Theater. |
| Containers won't start | Docker Desktop not fully running, or low disk. Restart Docker Desktop. |
| Need to rebuild after code change | `docker compose up -d --build` (slower; only if you edited backend/frontend source). Backend Python and `results/` are volume-mounted, so most edits do not need a rebuild. |

---

## 6. The one-liner to remember

```powershell
cd d:\chehab ; docker compose up -d ; start http://localhost:3000
```
Everything else is optional polish.
