# CHEHAB Web — Testing Guide

Automated tests for the web application, in four layers. The first three run
green offline against the Docker stack; the fourth needs live upstreams.

| Layer | Tool | Location | What it covers | Needs |
|-------|------|----------|----------------|-------|
| Backend API | pytest + httpx | [server/tests/](server/tests/) | All ~49 FastAPI endpoints: reads, SSE replay, errors, validation | backend running |
| Frontend unit | Vitest | [lib/](lib/), [components/ui/](components/ui/) | Pure helpers (`format`, `veclang`, `api` URL builders) + a component render | none |
| E2E | Playwright | [e2e/](e2e/) | Browser loads home + all 7 routes + 404 | frontend running |
| Live integration | pytest (`live` mark) | [server/tests/test_live_integration.py](server/tests/test_live_integration.py) | Real LLM / MCP / GRPO calls | upstreams + `RUN_LIVE=1` |

## 0. Prerequisite for layers 1 and 3

Bring up the stack (see [../docs/demo-runbook.md](../docs/demo-runbook.md)):

```powershell
cd d:\chehab
docker compose up -d            # frontend :3000, backend :8000, mcp :8765
```

## 1. Backend API tests (pytest)

Run from WSL with the repo venv (it has pytest):

```bash
cd /mnt/d/chehab/web
source ../.venv-wsl/bin/activate
python -m pytest server/tests
```

- Target a different backend with `CHEHAB_TEST_BASE_URL=http://host:port`.
- Every run writes a self-documenting **[server/tests/TEST_REPORT.md](server/tests/TEST_REPORT.md)**
  (one row per test: name, what it checks, pass/fail, duration) and
  `server/tests/test_report.json`. This is the human-readable test record.
- If the backend is down, the suite skips cleanly with a message instead of
  erroring.

Expected: ~40 passed, 3 skipped (the skipped ones are `live`).

## 2. Frontend unit tests (Vitest)

```powershell
cd d:\chehab\web
npm test                # vitest run  (one-shot)
npm run test:watch      # watch mode
```

- Pure, no server needed. Writes `vitest-report.json`.
- Covers `lib/format.ts`, `lib/veclang.ts` (tokenize/parse/highlight/
  prettyPrint/summarize/countOperations), `lib/api.ts` URL builders, and a
  `Badge` component render.

Expected: 36 passed.

> Toolchain note: pinned to `@vitejs/plugin-react@4` + `jsdom@25` for
> compatibility with the local Node 20.10. Newer majors pull Vite 8 / rolldown
> which require Node ≥ 20.12.

## 3. E2E tests (Playwright)

```powershell
cd d:\chehab\web
npm run e2e             # playwright test
npx playwright show-report playwright-html   # open the HTML report
```

- Drives a real Chromium against `http://localhost:3000` (override with
  `PLAYWRIGHT_BASE_URL`). Writes `playwright-report.json` + an HTML report.
- Smoke-loads the home page (title, hero, all five nav links) and every route
  (`/solutions/1-mcp` … `/4-evolve/dashboard`, `/compare`) asserting real
  content renders and no Next.js error/404 page appears.

Expected: 10 passed.

## 4. Live integration tests

Off by default so the suite stays deterministic. Enable with `RUN_LIVE=1` once
the LLM key, MCP, and (for GRPO) the HPC tunnel are up:

```bash
cd /mnt/d/chehab/web && source ../.venv-wsl/bin/activate
RUN_LIVE=1 python -m pytest server/tests/test_live_integration.py
```

The GRPO predict test self-skips if `/api/grpo/status` reports the backend
unreachable, so it is safe to run even when the cluster is down.

## Run everything

```bash
# backend + live-gated (from WSL)
cd /mnt/d/chehab/web && source ../.venv-wsl/bin/activate && python -m pytest server/tests
# frontend + e2e (from PowerShell)
cd d:\chehab\web ; npm test ; npm run e2e
```
